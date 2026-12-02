"""Stage 1: RGB 공간 특징 사전학습. Heatmap/조건 입력이 구조적으로 존재하지 않습니다.

목적은 실제 정상·불량 RGB에서 제품 구조·표면·경계·질감·불량 위치·시점별 특징을 배우는 것입니다.
Heatmap prior, heatmap encoder, canonical position, morphology, defect type, category embedding,
shared latent는 이 단계의 forward에 존재하지 않습니다(가중치 0이 아니라 모듈 자체가 없음).
View embedding과 cross-view fusion은 비교 실험(P1/P2)에서만 추가합니다.
Stage 2(conditional.py)·Stage 3(팀 GAN)과 공통 계약은 변경하지 않습니다.
"""

import json
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn
from torch.nn import functional as F

from hcgan.common import digest, doctor, dump, guard, output, setup

from .data import SpatialDataset
from .losses import mask_pixel_loss, region_overlap_loss
from .model import CrossViewSpatialFusion, ImageSpatialEncoder, SpatialConditionDecoder
from .training import MemoryMonitor, disk_precheck

STAGE1_TASK = "RGB_SPATIAL_PRETRAINING_NO_CONDITIONS"


class Stage1MVSCN(nn.Module):
    """RGB(와 선택적 ROI 입력)만 보는 5시점 공간 특징 모델입니다.

    P0: encoder+decoder. P1: +view embedding. P2: +cross-view fusion. P3: +highres skip.
    P4: ROI 예측 head(ROI 입력 제거). P5: masked RGB 복원 head. P6: 제품 대비 head.
    """

    def __init__(
        self,
        base=8,
        max_channels=128,
        view_embedding=False,
        fusion="none",
        highres_skip=False,
        roi_input=True,
        coordinate_input=True,
        roi_head=False,
        recon_head=False,
        contrastive=False,
        gradient_checkpointing=False,
        residual_fusion=False,
        dropout=0.0,
        token_mode="gap",
    ):
        super().__init__()
        if roi_head and roi_input:
            raise ValueError(
                "ROI 예측 head는 ROI 입력 복사를 막기 위해 roi_input=False가 필요합니다."
            )
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1)")
        # GAP 병목을 없애기 위한 시점 토큰 방식입니다. gap은 기존 동작을 그대로 유지합니다.
        # grid2/grid4: 2×2/4×4 격자 평균 토큰을 칸별로 시점 융합합니다(E1/E2).
        # alt_attn: 4×4 토큰에 시점 내부(frame)와 전체(global) attention을 번갈아 적용합니다(E3, VGGT 축소).
        # alt_attn8: 같은 구조를 8×8 토큰으로 키운 비교 실험용입니다(P10).
        if token_mode not in ("gap", "grid2", "grid4", "alt_attn", "alt_attn8"):
            raise ValueError("token_mode는 gap/grid2/grid4/alt_attn/alt_attn8입니다.")
        # 학습 때만 일부 공간 특징을 가려 암기를 줄입니다. 평가 때는 자동 해제됩니다.
        self.dropout = nn.Dropout2d(dropout)
        self.gradient_checkpointing = gradient_checkpointing
        self.image_encoder = ImageSpatialEncoder(
            base, max_channels, roi_input=roi_input, coordinate_input=coordinate_input
        )
        c = self.image_encoder.widths[-1]
        self.view_embedding = nn.Embedding(5, c) if view_embedding else None
        self.token_mode = token_mode
        self.grid = {"grid2": 2, "grid4": 4, "alt_attn": 4, "alt_attn8": 8}.get(token_mode)
        if token_mode in ("alt_attn", "alt_attn8"):
            # VGGT Aggregator의 frame/global 교대 attention을 1회씩만 쓰는 경량판입니다.
            self.fusion = None
            self.frame_attention = nn.MultiheadAttention(c, 4, batch_first=True)
            self.global_attention = nn.MultiheadAttention(c, 4, batch_first=True)
        else:
            self.fusion = CrossViewSpatialFusion(c, fusion) if fusion != "none" else None
            self.frame_attention = None
            self.global_attention = None
        self.join = (
            nn.Sequential(nn.Conv2d(c * 2, c, 1), nn.GroupNorm(8, c), nn.SiLU())
            if (self.fusion is not None or token_mode in ("alt_attn", "alt_attn8"))
            else None
        )
        self.decoder = SpatialConditionDecoder(
            self.image_encoder.widths, base, highres_skip=highres_skip
        )
        self.roi_head = nn.Conv2d(base, 1, 1) if roi_head else None
        self.recon_head = nn.Conv2d(base, 3, 1) if recon_head else None
        self.contrastive = nn.Linear(c, c // 2) if contrastive else None
        self.residual_fusion = residual_fusion
        if residual_fusion and self.fusion is None:
            raise ValueError("Residual fusion에는 시점 융합 모듈이 필요합니다.")
        self.residual_projection = nn.Conv2d(c, c, 1) if residual_fusion else None
        self.residual_gate = nn.Parameter(torch.zeros(())) if residual_fusion else None
        self.feature_channels = c
        self.config = {
            "base": base,
            "max_channels": max_channels,
            "view_embedding": view_embedding,
            "fusion": fusion,
            "highres_skip": highres_skip,
            "roi_input": roi_input,
            "coordinate_input": coordinate_input,
            "roi_head": roi_head,
            "recon_head": recon_head,
            "contrastive": contrastive,
            "gradient_checkpointing": gradient_checkpointing,
            "residual_fusion": residual_fusion,
            "dropout": dropout,
            "token_mode": token_mode,
        }

    def forward(self, views, execution="sequential", single_view_id=None):
        """views는 image/roi만 가진 5시점 iterator입니다. heat/조건은 받지 않습니다."""
        cached = []
        for view in views:
            if set(view) - {"image", "roi"}:
                raise ValueError("Stage 1 forward에는 image/roi만 허용합니다.")
            if self.gradient_checkpointing and self.training:
                from torch.utils.checkpoint import checkpoint

                features = checkpoint(
                    self.image_encoder, view["image"], view.get("roi"), use_reentrant=False
                )
            else:
                features = self.image_encoder(view["image"], view.get("roi"))
            cached.append(features)
        if single_view_id is None and len(cached) != 5:
            raise ValueError("정해진5시점 입력을 끝까지 읽어야 합니다.")
        if single_view_id is not None and (
            len(cached) != 1 or self.fusion is not None or self.token_mode != "gap"
        ):
            raise ValueError("단일 이미지 진단은1시점/융합 비활성/gap 상태에서만 가능합니다.")
        tops = []
        for j, features in enumerate(cached):
            x = self.dropout(features[-1])
            if self.view_embedding is not None:
                x = (
                    x
                    + self.view_embedding.weight[j if single_view_id is None else single_view_id][
                        None, :, None, None
                    ]
                )
            tops.append(x)
        if self.token_mode == "gap":
            tokens = [x.mean((2, 3)) for x in tops]
            common = self.fusion(torch.stack(tokens, 1)) if self.fusion is not None else None
            common_maps = [common[:, :, None, None].expand_as(x) if common is not None else None
                           for x in tops]
        else:
            # 4×4(또는 2×2) 격자 토큰: GAP 대신 칸별 특징을 유지해 시점 간에 결합합니다.
            g = self.grid
            cells = [F.adaptive_avg_pool2d(x, g).flatten(2).transpose(1, 2) for x in tops]
            tokens = [c_.mean(1) for c_ in cells]  # 제품 벡터 계약 유지용(칸 평균)
            stacked = torch.stack(cells, 1)  # [B,5,g*g,c]
            bsz, _, ncell, ch = stacked.shape
            if self.token_mode in ("alt_attn", "alt_attn8"):
                # frame: 시점 내부 토큰끼리, global: 5시점 전체 토큰끼리 attention (VGGT 순서)
                fr = stacked.reshape(bsz * 5, ncell, ch)
                fr = fr + self.frame_attention(fr, fr, fr, need_weights=False)[0]
                gl = fr.reshape(bsz, 5 * ncell, ch)
                gl = gl + self.global_attention(gl, gl, gl, need_weights=False)[0]
                per_view = gl.reshape(bsz, 5, ncell, ch)
                common_maps = [
                    F.interpolate(per_view[:, j].transpose(1, 2).reshape(bsz, ch, g, g),
                                  size=tops[j].shape[-2:], mode="nearest")
                    for j in range(5)
                ]
            else:
                fused = self.fusion(stacked.permute(0, 2, 1, 3).reshape(bsz * ncell, 5, ch))
                common_map = F.interpolate(
                    fused.reshape(bsz, ncell, ch).transpose(1, 2).reshape(bsz, ch, g, g),
                    size=tops[0].shape[-2:], mode="nearest")
                common_maps = [common_map] * 5
        results = []
        for j, (x, features) in enumerate(zip(tops, cached)):
            common_map = common_maps[j]
            if common_map is not None:
                if self.residual_fusion:
                    # gate=0에서 개별 시점 경로를 그대로 보존하고, 학습하며 공통 특징을 더합니다.
                    x = x + torch.tanh(self.residual_gate) * self.residual_projection(common_map)
                else:
                    x = self.join(torch.cat([x, common_map], 1))
            if self.gradient_checkpointing and self.training:
                from torch.utils.checkpoint import checkpoint

                mask, _spatial, _aux, feat = checkpoint(
                    self.decoder, x, features, True, use_reentrant=False
                )
            else:
                mask, _spatial, _aux, feat = self.decoder(x, features, return_features=True)
            out = {"mask_logits": mask, "feature": feat}
            if self.roi_head is not None:
                out["roi_logits"] = self.roi_head(feat)
            if self.recon_head is not None:
                out["recon"] = self.recon_head(feat)
            results.append(out)
        product = torch.stack(tokens, 1).mean(1)
        return {
            "views": results,
            "product_vector": product,
            "view_projections": (
                [self.contrastive(t).squeeze(0) for t in tokens]
                if self.contrastive is not None
                else None
            ),
        }


def stage1_losses(
    result, labels, loss_weights, loss_options=None, recon_target=None, recon_mask=None
):
    """마스크 손실과 선택 보조 head 손실만 계산합니다. Heatmap/visibility/coordinate 항은 없습니다."""
    loss_options = loss_options or {}
    terms = {}
    mask_terms = []
    for prediction, label in zip(result["views"], labels):
        valid = float(label["mask_valid"])
        target = label["mask"].to(prediction["mask_logits"].device)
        if loss_options.get("preset"):
            from .debug_losses import segmentation_loss

            valid_pixels = label.get("valid_learning_mask")
            pixel = segmentation_loss(
                prediction["mask_logits"],
                target,
                valid_pixels.to(target.device) if valid_pixels is not None else None,
                kind=loss_options["preset"],
                pos_weight=loss_options.get("pos_weight"),
            )
            region = pixel * 0
        else:
            pixel = mask_pixel_loss(prediction["mask_logits"], target, loss_options.get("mask"))
            region = region_overlap_loss(
                torch.sigmoid(prediction["mask_logits"]), target, loss_options.get("region")
            ).mean()
        mask_terms.append((pixel + region) * valid)
    known = max(1, sum(bool(v["mask_valid"]) for v in labels))
    terms["mask"] = sum(mask_terms) / known
    total = loss_weights.get("mask", 1.0) * terms["mask"]
    if result["views"][0].get("roi_logits") is not None:
        roi_terms = []
        for prediction, label in zip(result["views"], labels):
            roi = label["roi"].to(prediction["roi_logits"].device).float()
            roi_terms.append(
                F.binary_cross_entropy_with_logits(prediction["roi_logits"], roi)
                * float(label["roi_known"])
            )
        terms["roi"] = sum(roi_terms) / max(1, sum(bool(v["roi_known"]) for v in labels))
        total = total + loss_weights.get("roi", 0.0) * terms["roi"]
    if result["views"][0].get("recon") is not None:
        if recon_target is None or recon_mask is None:
            raise ValueError("masked reconstruction에는 가려진 영역과 원본이 필요합니다.")
        recon_terms = []
        for prediction, target_image, mask in zip(result["views"], recon_target, recon_mask):
            diff = (prediction["recon"] - target_image.to(prediction["recon"].device)) ** 2
            expanded_mask = mask.to(
                device=diff.device, dtype=diff.dtype
            ).expand_as(diff)
            masked = (
                (diff * expanded_mask).sum()
                / expanded_mask.sum().clamp_min(1)
            )
            recon_terms.append(masked)
        terms["recon"] = sum(recon_terms) / len(recon_terms)
        total = total + loss_weights.get("recon", 0.0) * terms["recon"]
    return total, terms


class ContrastiveQueue:
    """과거 제품 벡터를 negative로 쓰는 작은 FIFO입니다. 같은 제품 ID의 시점만 positive입니다."""

    def __init__(self, size=64):
        self.size = size
        self.bank = []

    def push(self, vector, product_id=None):
        self.bank.append(
            (product_id, vector.detach().cpu().clone())
        )
        if len(self.bank) > self.size:
            self.bank.pop(0)

    def negatives(self, device, product_id=None):
        vectors = [
            vector
            for pid, vector in self.bank
            if product_id is None or pid != product_id
        ]
        if not vectors:
            return None
        return torch.stack(vectors).to(device)


def contrastive_loss(
    view_projections, queue, temperature=0.2, product_id=None
):
    """같은 제품의 시점 벡터를 positive, 과거 제품 벡터를 negative로 InfoNCE를 계산합니다.

    시점 간 픽셀 대응이나 동일 불량 인스턴스의 물리 대응을 주장하지 않고, 제품 ID만 사용합니다.
    leave-one-out으로 한 시점을 positive, 나머지 평균을 anchor로 씁니다.
    """
    anchors = []
    positives = []
    for held in range(len(view_projections)):
        rest = torch.stack(view_projections[:held] + view_projections[held + 1 :]).mean(0)
        anchors.append(rest)
        positives.append(view_projections[held])
    anchor = F.normalize(torch.stack(anchors), dim=-1)
    positive = F.normalize(torch.stack(positives), dim=-1)
    negatives = queue.negatives(anchor.device, product_id=product_id)
    if negatives is None:
        return anchor.sum() * 0
    negatives = F.normalize(negatives, dim=-1)
    pos_logit = (anchor * positive).sum(-1, keepdim=True) / temperature
    neg_logits = anchor @ negatives.T / temperature
    logits = torch.cat([pos_logit, neg_logits], 1)
    target = torch.zeros(anchor.shape[0], dtype=torch.long, device=anchor.device)
    return F.cross_entropy(logits, target)


def masked_patches(image, patch=32, ratio=0.25, generator=None):
    """입력 RGB의 일부 patch를 0으로 가립니다. 복원 정답은 원본이고 손실은 가려진 영역만입니다."""
    b, _, h, w = image.shape
    grid = torch.ones(b, 1, h // patch, w // patch)
    count = max(1, int(grid[0].numel() * ratio))
    for i in range(b):
        index = torch.randperm(grid[0].numel(), generator=generator)[:count]
        grid[i].view(-1)[index] = 0
    mask = F.interpolate(grid, size=(h, w), mode="nearest")
    return image * mask, (1 - mask)


def forward_stage1(
    model, dataset, index, device, mask_input=False, generator=None, selected_view=None
):
    """RGB/ROI만 모델에 볼 냅니다. 정답 마스크·ROI는 labels에만 둡니다."""
    labels = []
    originals = []
    masks = []

    def stream():
        for frame in dataset.iter_views(
            index, with_prior=False, view_ids=[selected_view] if selected_view else None
        ):
            labels.append(
                {
                    "mask": frame["mask"],
                    "mask_valid": frame["mask_valid"],
                    "roi": frame["roi"],
                    "roi_known": frame.get("roi_review_status") == "APPROVED",
                    "valid_learning_mask": frame.get("valid_learning_mask"),
                    "row": frame["row"],
                    "transform": frame["transform"],
                }
            )
            image = frame["image"]
            if mask_input:
                masked, hidden = masked_patches(image, generator=generator)
                originals.append(image)
                masks.append(hidden)
                image = masked
            yield (
                {"image": image.to(device), "roi": frame["roi"].to(device)}
                if model.image_encoder.roi_input
                else {"image": image.to(device)}
            )

    result = model(stream(), single_view_id=int(selected_view[1:]) - 1 if selected_view else None)
    return result, labels, originals, masks


def evaluate_stage1(
    model, dataset, device="cpu", max_products=None, product_ids=None, selected_view=None
):
    """독립 제품의 mask IoU/Precision/Recall과 AUPRC를 측정합니다."""
    from .diagnose import average_precision

    was_training = model.training
    model.eval()
    tp = fp = fn = 0
    scores = []
    targets = []
    # 큰 고정Validation은 픽셀 배열을 전부 모으지 않습니다. 작은6제품 평가는 기존 exact AP를 보존합니다.
    from .rgb_metrics import PixelMetrics

    count_hint = len(product_ids) if product_ids is not None else len(dataset.products)
    if max_products is not None:
        count_hint = min(count_hint, max_products)
    streaming = PixelMetrics() if count_hint > 10 else None
    products = 0
    with torch.no_grad():
        for i, product in enumerate(dataset.products):
            if product_ids is not None and product["product_id"] not in product_ids:
                continue
            if max_products is not None and products >= max_products:
                break
            guard()
            result, labels, _, _ = forward_stage1(
                model, dataset, i, device, selected_view=selected_view
            )
            products += 1
            for pred, label in zip(result["views"], labels):
                if not label["mask_valid"]:
                    continue
                prob = torch.sigmoid(pred["mask_logits"])[0, 0].cpu().numpy()
                target = label["mask"][0, 0].numpy().astype(bool)
                pred_bin = prob > 0.5
                tp += int((pred_bin & target).sum())
                fp += int((pred_bin & ~target).sum())
                fn += int((~pred_bin & target).sum())
                if streaming is not None:
                    streaming.update(prob, target)
                else:
                    scores.append(prob.astype(np.float32).ravel())
                    targets.append(target.ravel())
    model.train(was_training)
    return {
        "products": products,
        "mask_iou": tp / max(1, tp + fp + fn),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "auprc": streaming.result()["auprc"]
        if streaming is not None
        else (
            average_precision(np.concatenate(scores), np.concatenate(targets)) if scores else None
        ),
        "auprc_method": "HISTOGRAM_65536_BINS"
        if streaming is not None
        else "EXACT_FLOAT32_TIE_GROUPED",
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def stage1_fingerprints(c, prepared):
    """Stage 1은 prior가 없으므로 prior/crop 해시를 요구하지 않습니다."""
    from hcgan.common import sha

    state = json.loads((Path(prepared) / "state.json").read_text())
    compatibility = {
        k: v
        for k, v in c.items()
        if k
        not in [
            "max_steps",
            "max_seconds",
            "max_epochs",
            "run",
            "device",
            "threads",
            "checkpoint_interval",
            "checkpoint_keep_last",
            "checkpoint_best",
            "checkpoint_min_free_mb",
            "eval_interval",
            "_early_stopping_state",
            "validation_products",
        ]
    }
    return {
        "manifest_hash": state["manifest_hash"],
        "database_hash": sha(Path(prepared) / "data.sqlite"),
        "taxonomy_hash": state["taxonomy_sha256"],
        "resume_compat_hash": digest(compatibility),
        "data_scope": state["scope"],
        "experiment_scope": c.get("experiment_scope", state["scope"]),
        "stage": 1,
        "git_commit": doctor()["git_commit"],
        "crop_hash": state["crop_sha256"],
        "train_subset_sha256": sha(c["train_subset"]) if c.get("train_subset") else None,
        "eval_subset_sha256": sha(c["eval_subset"]) if c.get("eval_subset") else None,
        "source_code_hash": digest({p.name: sha(p) for p in Path(__file__).parent.glob("*.py")}),
    }


def stage1_checkpoint_save(
    path, model, optimizer, scheduler, c, prepared, step, metrics, reason, partial=False
):
    """Stage 1 재개 지점을 원자적으로 저장합니다. 다른 실험은 건드리지 않습니다."""
    data = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": step // max(1, c.get("effective_train_products", len(SpatialDataset(prepared)))),
        "global_step": step,
        "config": c,
        "provenance": stage1_fingerprints(c, prepared),
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch": torch.get_rng_state(),
        "losses": metrics,
        "stop_reason": reason,
        "partial_step": partial,
        "task": STAGE1_TASK,
        "stage": 1,
        "early_stopping": c.get("_early_stopping_state", {}),
    }
    p = output(path)
    tmp = p.with_suffix(".tmp.pt")
    torch.save(data, tmp)
    tmp.replace(p)


def stage1_restore(path, model, optimizer=None, scheduler=None, c=None, prepared=None):
    """Stage 1 checkpoint만 복구합니다. MVSCN(Stage 2/관측) checkpoint와 섞이지 않게 차단합니다."""
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("stage") != 1:
        raise ValueError("Stage 1 checkpoint가 아닙니다. 관측 MVSCN checkpoint와 구분하세요.")
    if ck.get("partial_step"):
        raise ValueError("중간 optimizer 상태의 오류 checkpoint는 안전한 재개 지점이 아닙니다.")
    if c is not None:
        current = stage1_fingerprints(c, prepared)
        for key in ["manifest_hash", "database_hash", "taxonomy_hash", "resume_compat_hash"]:
            if ck["provenance"][key] != current[key]:
                raise ValueError(f"Checkpoint {key} 변경으로 재개를 차단합니다.")
    if c is not None:
        for key in ("train_subset_sha256", "eval_subset_sha256", "crop_hash"):
            if key in ck["provenance"] and ck["provenance"][key] != current.get(key):
                raise ValueError(f"Checkpoint {key} 변경으로 재개를 차단합니다.")
    model.load_state_dict(ck["model"])
    for obj, key in [(optimizer, "optimizer"), (scheduler, "scheduler")]:
        if obj is not None:
            obj.load_state_dict(ck[key])
    random.setstate(ck["rng_python"])
    np.random.set_state(ck["rng_numpy"])
    torch.set_rng_state(ck["rng_torch"])
    return ck


def train_stage1(config_path, prepared, run=None, resume=None, max_steps=None, max_seconds=None):
    """Stage 1 제한 학습입니다. prior를 요구하지 않고 heatmap을 읽지 않습니다."""
    from .training import effective_weights, prune_interval_checkpoints, schedule_index

    with Path(config_path).open() as f:
        c = yaml.safe_load(f)
    if c.get("blocked_by_fixed_holdout"):
        raise ValueError(
            "4200제품 학습과 고정 내부Validation이 충돌합니다. 독립 평가 정책 승인 전에는 실행하지 않습니다."
        )
    for key, val in [("max_steps", max_steps), ("max_seconds", max_seconds)]:
        if val is not None:
            c[key] = val
    if c.get("require_approved_manifest"):
        from .rgb_scaling import require_approval

        state = json.loads((Path(prepared) / "state.json").read_text())
        require_approval(state["source_manifest"], c.get("approval_file"))
    if c.get("image_size") != 448:
        raise ValueError("최종 제품 해상도는448로 고정합니다.")
    setup(c["seed"], c.get("threads", 2))
    device = c.get("device", "cpu")
    data = SpatialDataset(prepared, "train", roi_policy=c.get("roi_policy", "legacy"))
    if c.get("train_subset"):
        subset = set(json.loads(Path(c["train_subset"]).read_text())["product_ids"])
        data.products = [p for p in data.products if p["product_id"] in subset]
        if not data.products:
            raise ValueError("train_subset이 Train split과 겹치지 않습니다.")
    valid = SpatialDataset(
        prepared, "internal_validation", roi_policy=c.get("roi_policy", "legacy")
    )
    eval_ids = None
    if c.get("eval_subset"):
        eval_ids = set(json.loads(Path(c["eval_subset"]).read_text())["product_ids"])
        if not eval_ids <= {p["product_id"] for p in valid.products}:
            raise ValueError("고정 Validation 제품이 내부 Validation에 없습니다.")
        if eval_ids & {p["product_id"] for p in data.products}:
            raise ValueError("학습/Validation 제품이 중복됩니다.")
    if c.get("train_product_count") and len(data.products) != c["train_product_count"]:
        raise ValueError("요청한 학습 제품 수와 실제 subset이 다릅니다.")
    overfit = c.get("overfit_product_id")
    if overfit:
        chosen = [p for p in data.products if p["product_id"] == overfit]
        if not chosen:
            raise ValueError(f"overfit 대상 제품이 Train split에 없습니다: {overfit}")
        data.products = chosen
        valid = data
        eval_ids = None
    if c.get("strict_rgb_only"):
        c["effective_train_products"] = len(data.products)
    if c.get("auto_pos_weight"):
        from .rgb_data import pixel_distribution

        distribution = pixel_distribution(data, c.get("overfit_view"))
        if distribution["pos_weight"] is None:
            raise ValueError("실제 Train 유효 양성 픽셀이 없어 가중치 학습을 시작하지 않습니다.")
        c["train_pixel_distribution"] = distribution
        c.setdefault("loss_options", {})["pos_weight"] = distribution["pos_weight"]
    if c.get("strict_rgb_only") and (
        c["model"].get("roi_input", True) or c["model"].get("coordinate_input", True)
    ):
        raise ValueError("strict_rgb_only는 roi_input=False/coordinate_input=False가 필요합니다.")
    path = output(Path(run or c["run"]) / "config.yaml").parent
    if (path / "checkpoint.pt").exists() and not resume:
        raise ValueError("기존 실험을 덮지 않습니다. 새 --run 또는 명시적 --resume을 사용하세요.")
    (path / "config.yaml").write_text(yaml.safe_dump(c))
    if not (path / "source_snapshot").exists():
        from .rootcause import freeze_sources

        freeze_sources(path)
    guard(c.get("rss_limit_mb", 3072), c.get("min_available_mb", 1536))
    model = Stage1MVSCN(**c["model"]).to(device)
    if c.get("matched_common_initialization"):
        # 구조별 추가모듈이RNG를소모해도 공통Encoder/Decoder 시작 가중치는 맞춥니다.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(c["seed"])
            reference = Stage1MVSCN(
                base=c["model"].get("base", 8),
                max_channels=c["model"].get("max_channels", 128),
                roi_input=False,
                coordinate_input=False,
            ).to(device)
        model.image_encoder.load_state_dict(reference.image_encoder.state_dict())
        decoder = model.decoder.state_dict()
        for key, value in reference.decoder.state_dict().items():
            if key in decoder and decoder[key].shape == value.shape:
                decoder[key] = value
        model.decoder.load_state_dict(decoder)
        del reference
    opt = torch.optim.AdamW(
        model.parameters(), lr=c["lr"], weight_decay=c.get("weight_decay", 0.01)
    )
    scheduler_kind = c.get("lr_scheduler", "constant")
    clip_norm = c.get("grad_clip_norm")

    if clip_norm is not None:
        clip_norm = float(clip_norm)
        if not 0 < clip_norm < float("inf"):
            raise ValueError("Invalid grad_clip_norm")

    if scheduler_kind == "cosine":
        scheduler_steps = int(c["scheduler_steps"])
        min_lr = float(c.get("min_lr", 0.00005))

        if scheduler_steps <= 0:
            raise ValueError("Invalid scheduler_steps")

        if not 0 <= min_lr <= c["lr"]:
            raise ValueError("Invalid min_lr")

        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt,
            T_max=scheduler_steps,
            eta_min=min_lr,
        )
    elif scheduler_kind == "constant":
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda _: 1.0
        )
    else:
        raise ValueError(f"Unknown scheduler: {scheduler_kind}")
    step = 0
    if resume:
        ck = stage1_restore(resume, model, opt, scheduler, c, prepared)
        step = ck["global_step"]
    initial = {k: p.detach().clone() for k, p in model.named_parameters()}
    queue = ContrastiveQueue(c.get("contrastive_queue", 64))
    generator = torch.Generator().manual_seed(c["seed"])
    completed = step
    early = dict(ck.get("early_stopping", {})) if resume else {}
    best_ap = early.get("best_ap", -1.0)
    bad_checks = early.get("bad_checks", 0)
    patience = int(c.get("early_stopping_patience", 0))
    interval = int(c.get("validation_interval", c.get("eval_interval", 500)))
    if interval <= 0 or patience < 0:
        raise ValueError("validation interval must be positive; patience must be nonnegative")
    logs = []
    stop = [False]
    reason = "STEP_LIMIT"
    partial = False
    started = time.monotonic()
    old = {
        s: signal.signal(s, lambda *_: stop.__setitem__(0, True))
        for s in [signal.SIGINT, signal.SIGTERM]
    }
    budget = min(c["max_steps"], c.get("max_epochs", 50) * max(1, len(data)))
    profile = c.get("profile_steps", False)
    with MemoryMonitor() as monitor:
        try:
            for step in range(completed, budget):
                if stop[0] or time.monotonic() - started >= c["max_seconds"]:
                    reason = "SIGNAL" if stop[0] else "TIME_LIMIT"
                    break
                guard(c.get("rss_limit_mb", 3072), c.get("min_available_mb", 1536))
                tick = time.monotonic()
                opt.zero_grad(set_to_none=True)
                partial = True
                timing = {}
                t0 = time.monotonic()
                if c.get("sampling_policy") == "product_epoch":
                    epoch = step // len(data)
                    order = sorted(
                        range(len(data)),
                        key=lambda i: digest(
                            f"{c['seed']}:{epoch}:{data.products[i]['product_id']}"
                        ),
                    )
                    index = order[step % len(data)]
                else:
                    index = schedule_index(data, step)
                result, labels, originals, masks = forward_stage1(
                    model,
                    data,
                    index,
                    device,
                    mask_input=model.recon_head is not None,
                    generator=generator,
                    selected_view=c.get("overfit_view"),
                )
                if c.get("overfit_view"):
                    # 단일 불량 이미지 과적합 게이트: 지정 시점만 지도하고 나머지는 UNKNOWN 처리합니다.
                    for label in labels:
                        if label["row"]["view"] != c["overfit_view"]:
                            label["mask_valid"] = False
                timing["data_forward"] = time.monotonic() - t0
                t0 = time.monotonic()
                weights_now = effective_weights(c["loss_weights"], c.get("weight_schedule"), step)
                total, terms = stage1_losses(
                    result, labels, weights_now, c.get("loss_options"), originals, masks
                )
                if model.contrastive is not None:
                    product_id = data.products[index]["product_id"]
                    contrast = contrastive_loss(
                        result["view_projections"],
                        queue,
                        product_id=product_id,
                    )
                    total = total + weights_now.get("contrastive", 0.0) * contrast
                    terms["contrastive"] = contrast
                    queue.push(
                        torch.stack(result["view_projections"]).mean(0),
                        product_id=product_id,
                    )
                timing["loss"] = time.monotonic() - t0
                if not torch.isfinite(total):
                    raise FloatingPointError("Nonfinite loss")
                t0 = time.monotonic()
                total.backward()
                timing["backward"] = time.monotonic() - t0
                t0 = time.monotonic()
                grad = {}
                for name, p in model.named_parameters():
                    if p.grad is not None:
                        if not torch.isfinite(p.grad).all():
                            raise FloatingPointError("NaN/Inf gradient: " + name)
                        group = name.split(".")[0]
                        grad[group] = grad.get(group, 0.0) + float(p.grad.detach().abs().sum())
                timing["grad_audit"] = time.monotonic() - t0
                t0 = time.monotonic()
                lr_used = float(opt.param_groups[0]["lr"])

                grad_norm = None
                clipped = False

                if clip_norm is not None:
                    grad_norm = float(
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(),
                            max_norm=clip_norm,
                            error_if_nonfinite=True,
                        )
                    )
                    clipped = grad_norm > clip_norm

                opt.step()
                scheduler.step()
                timing["optimizer"] = time.monotonic() - t0
                partial = False
                completed = step + 1
                elapsed = time.monotonic() - tick
                row = dict(
                    product_id=data.products[index]["product_id"],
                    view_ids=[label["row"]["view"] for label in labels],
                    known_mask_views=sum(bool(label["mask_valid"]) for label in labels),
                    step=completed,
                    loss=float(total.detach()),
                    terms={k: float(v.detach()) for k, v in terms.items()},
                    gradient_l1=grad,
                    gradient_l2_before_clip=grad_norm,
                    gradient_clipped=clipped,
                    gradient_clip_limit=clip_norm,
                    learning_rate=lr_used,
                    next_learning_rate=float(opt.param_groups[0]["lr"]),
                    step_seconds=elapsed,
                    **({"timing": timing} if profile else {}),
                )
                logs.append(row)
                with (path / "metrics.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
                if c.get("overfit_goal") and completed % 10 == 0:
                    current = evaluate_stage1(
                        model, data, device, 1, selected_view=c.get("overfit_view")
                    )
                    if current["mask_iou"] >= 0.8 and current["recall"] >= 0.9:
                        reason = "DEBUG_TARGET_REACHED"
                        break
                if completed % c.get("checkpoint_interval", 100) == 0:
                    t0 = time.monotonic()
                    disk_precheck(path, c.get("checkpoint_min_free_mb", 256))
                    stage1_checkpoint_save(
                        path / f"checkpoint_{completed:06}.pt",
                        model,
                        opt,
                        scheduler,
                        c,
                        prepared,
                        completed,
                        row,
                        "INTERVAL",
                    )
                    stage1_checkpoint_save(
                        path / "checkpoint.pt",
                        model,
                        opt,
                        scheduler,
                        c,
                        prepared,
                        completed,
                        row,
                        "LATEST",
                    )
                    if c.get("checkpoint_keep_last"):
                        prune_interval_checkpoints(path, int(c["checkpoint_keep_last"]))
                    timing["checkpoint"] = time.monotonic() - t0
                if (c.get("checkpoint_best") or patience or "validation_interval" in c) and completed % interval == 0:
                    from .stage1_review import live_validation

                    current = live_validation(model, valid, device, c.get("validation_products", 2), eval_ids)
                    score = current["auprc"]
                    improved = score is not None and score > best_ap + float(c.get("early_stopping_min_delta", 0.0))
                    bad_checks = 0 if improved else bad_checks + 1
                    if improved:
                        best_ap = score
                    early = {"best_ap": best_ap, "bad_checks": bad_checks, "validation_step": completed}
                    c["_early_stopping_state"] = early
                    record = {"step": completed, "validation": current, "early_stopping": early}
                    with (path / "validation.jsonl").open("a") as f:
                        f.write(json.dumps(record) + "\n")
                    print(json.dumps(record), flush=True)
                    if improved:
                        stage1_checkpoint_save(path / "checkpoint_best.pt", model, opt, scheduler, c, prepared, completed, record, "BEST_AUPRC")
                    if patience and bad_checks >= patience:
                        reason = "EARLY_STOP"
                        break
        except (MemoryError, FloatingPointError) as exc:
            reason = type(exc).__name__ + ": " + str(exc)
        finally:
            for s, handler in old.items():
                signal.signal(s, handler)
            stage1_checkpoint_save(
                path / "checkpoint.pt",
                model,
                opt,
                scheduler,
                c,
                prepared,
                completed,
                logs[-1] if logs else {},
                reason,
                partial,
            )
    if partial:
        raise ValueError("학습 step 중 오류입니다. " + reason)
    # 학습이 끝난 뒤 검증 RSS를 따로 기록합니다. cached allocator를 포함한 실제 프로세스 값입니다.
    with MemoryMonitor() as validation_monitor:
        validation = evaluate_stage1(
            model,
            valid,
            device,
            c.get("validation_products", 2),
            eval_ids,
            c.get("overfit_view") if overfit else None,
        )
    summary = {
        "status": "STAGE1_CPU_VERIFIED" if device == "cpu" else "GPU_RUN_MEASURED",
        "task": STAGE1_TASK,
        "scope": c.get("experiment_scope", data.state["scope"]),
        "global_step": completed,
        "stop_reason": reason,
        "seconds": time.monotonic() - started,
        "mean_step_seconds": float(np.mean([r["step_seconds"] for r in logs])) if logs else None,
        "peak_sampled_rss_mb": monitor.peak(),
        "peak_training_phase_rss_mb": monitor.peak(),
        "peak_validation_phase_rss_mb": validation_monitor.peak(),
        "parameters": sum(p.numel() for p in model.parameters()),
        "weight_delta_l1": sum(
            float((p.detach() - initial[k]).abs().sum()) for k, p in model.named_parameters()
        ),
        "validation": validation,
        "model_config": c["model"],
        "heatmap_modules_present": False,
        "prior_loaded": False,
        "overfit_product_id": overfit,
        "actual_visited_products_this_invocation": sorted({r["product_id"] for r in logs}),
        "unique_products_visited_this_invocation": len({r["product_id"] for r in logs}),
        "unique_supervised_products_this_invocation": len(
            {r["product_id"] for r in logs if r["known_mask_views"] > 0}
        ),
        "sampling_policy": c.get("sampling_policy", "legacy_balanced"),
        "evaluation_meaning": (
            "SINGLE_PRODUCT_LEARNABILITY_NOT_GENERALIZATION" if overfit else "INTERNAL_VALIDATION"
        ),
    }
    dump(path / f"summary_step_{completed:06}.json", summary)
    return summary
