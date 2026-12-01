"""RGB 표현 붕괴 진단과 별도 개선 실험. 기존 P6의 가중치와 실행 경로는 바꾸지 않습니다."""

import argparse
import json
import math
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch import nn

from hcgan.common import guard, setup, sha

from .stage1 import Stage1MVSCN, forward_stage1, stage1_fingerprints, stage1_losses
from .stage1_review import evaluation_data, live_validation, load
from .training import MemoryMonitor


def feature_metrics(raw, ids, categories, views):
    """입력 raw[N,D]와 제품/품목/시점 ID로 실제 특징 통계를 반환합니다.

    이미지 전체가 아닌 축소 벡터만 저장합니다. 검색은 자기 자신과 같은 시점을 빼고,
    무작위 정답률도 실제 후보 개수에서 계산하므로 품목별 제품 수가 달라도 비교할 수 있습니다.
    """
    x = torch.as_tensor(raw, dtype=torch.float64)
    f = F.normalize(x, dim=1)
    sim = f @ f.T
    same = torch.tensor([[a == b for b in ids] for a in ids])
    cat = torch.tensor([[a == b for b in categories] for a in categories])
    view = torch.tensor([[a == b for b in views] for a in views])
    eye = torch.eye(len(ids), dtype=torch.bool)
    pos = same & ~view & ~eye
    neg = ~same & ~view

    def mean(mask):
        return float(sim[mask].mean()) if mask.any() else None

    retrieval = {}
    for name, allowed in [("all", ~view & ~eye), ("same_category", cat & ~view & ~eye)]:
        values = sim.masked_fill(~allowed, -torch.inf)
        top = values.argsort(1, descending=True)
        for k in (1, 5):
            scores, random = [], []
            for i in range(len(ids)):
                n = int(allowed[i].sum())
                p = int((allowed[i] & same[i]).sum())
                take = min(k, n)
                if n == 0 or p == 0:
                    continue
                scores.append(float(same[i, top[i, :take]].any()))
                random.append(
                    1 - (math.comb(n - p, take) / math.comb(n, take) if n - p >= take else 0)
                )
            retrieval[f"{name}_top{k}"] = float(np.mean(scores)) if scores else None
            retrieval[f"{name}_random_top{k}"] = float(np.mean(random)) if random else None
    singular = torch.linalg.svdvals(x - x.mean(0))
    distribution = singular / singular.sum().clamp_min(1e-30)
    rank = (
        float(torch.exp(-(distribution * distribution.clamp_min(1e-30).log()).sum()))
        if singular.sum() > 0
        else 0
    )
    p, n, hard = mean(pos), mean(neg), mean(neg & cat)
    return dict(
        same_product_cosine=p,
        different_product_cosine=n,
        same_category_cosine=hard,
        cross_category_cosine=mean(neg & ~cat),
        gap=p - n if p is not None and n is not None else None,
        same_category_gap=p - hard if p is not None and hard is not None else None,
        raw_std=float(x.std(0, unbiased=False).mean()),
        normalized_std=float(f.std(0, unbiased=False).mean()),
        norm_min=float(x.norm(dim=1).min()),
        norm_mean=float(x.norm(dim=1).mean()),
        norm_max=float(x.norm(dim=1).max()),
        effective_rank=rank,
        singular_values=singular.tolist(),
        zero_norm=int((x.norm(dim=1) < 1e-8).sum()),
        **retrieval,
    )


def pair_loss(z, ids, views, temperature=0.2):
    """다른 제품만 negative, 같은 제품의 다른 시점만 positive인 pairwise InfoNCE입니다."""
    z = F.normalize(z, dim=-1)
    sim = z @ z.T / temperature
    losses, positives, negatives, counts = [], [], [], []
    for i in range(len(ids)):
        pos = [j for j in range(len(ids)) if ids[j] == ids[i] and views[j] != views[i]]
        neg = [j for j in range(len(ids)) if ids[j] != ids[i]]
        if not pos or not neg:
            continue
        for j in pos:
            logits = torch.cat((sim[i, j : j + 1], sim[i, neg]))
            losses.append(
                F.cross_entropy(logits[None], torch.zeros(1, dtype=torch.long, device=z.device))
            )
            positives.append(float(sim[i, j].detach()))
            negatives.append(float(sim[i, neg].mean().detach()))
            counts.append(len(neg))
    loss = torch.stack(losses).mean() if losses else z.sum() * 0
    baseline = float(np.mean([math.log1p(n) for n in counts])) if counts else 0
    return loss, {
        "negative_count": counts[0] if counts else 0,
        "positive_logit": float(np.mean(positives)) if positives else None,
        "negative_logit": float(np.mean(negatives)) if negatives else None,
        "baseline": baseline,
        "difference": float(loss.detach()) - baseline,
    }


def variance_loss(z, ids):
    """서로 다른 제품의 평균 벡터로 분산 손실을 반환합니다.

    5시점은 같은 제품 하나로 묶습니다. 제품이 하나뿐이면 손실0입니다. L2 정규화를
    먼저 하므로 벡터 길이만 키워 손실을 줄일 수 없습니다. 입력에 detached bank가
    있으면 현재 제품에만 gradient가 흐르며, 과거 제품을 다시 학습하는 것은 아닙니다.
    """
    unique = sorted(set(ids))
    if len(unique) < 2:
        return z.sum() * 0
    means = torch.stack([z[[i for i, p in enumerate(ids) if p == pid]].mean(0) for pid in unique])
    means = F.normalize(means, dim=-1)
    return F.relu(
        0.5 / math.sqrt(z.shape[-1]) - torch.sqrt(means.var(0, unbiased=False) + 1e-6)
    ).mean()


class Improved(Stage1MVSCN):
    """공간 생성 경로는 그대로 두고 대조 경로의 projection/입력/pooling만 선택합니다."""

    def __init__(self, model_config, variant="a1", pooling="avg"):
        super().__init__(**model_config)
        self.variant, self.pooling = variant, pooling
        c = self.feature_channels
        dimension = c * (2 if pooling == "avgmax" else 4 if pooling == "grid" else 1)
        self.contrastive = nn.Sequential(
            nn.Linear(dimension, c), nn.LayerNorm(c), nn.GELU(), nn.Linear(c, c // 2)
        )
        self._encoded = []
        self.image_encoder.register_forward_hook(lambda m, a, o: self._encoded.append(o[-1]))

    def forward(self, views, **kwargs):
        self._encoded = []
        # 부모의128차원 head 경로는 건너뜁니다. grid/avgmax는 입력 차원이 다릅니다.
        head = self.contrastive
        self.contrastive = None
        try:
            result = super().forward(views, **kwargs)
        finally:
            self.contrastive = head
        vectors = []
        for i, f in enumerate(self._encoded):
            if self.pooling == "avgmax":
                t = torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1)
            elif self.pooling == "grid":
                t = F.adaptive_avg_pool2d(f, 2).flatten(1)
            else:
                t = f.mean((2, 3))
            if self.variant == "a1" and self.view_embedding is not None and self.pooling == "avg":
                t = t + self.view_embedding.weight[i][None]
            vectors.append(self.contrastive(t).squeeze(0))
        result["view_projections"] = vectors
        self._encoded = []
        return result


def audit(checkpoint, output, limit=None, initialize=False):
    """제품 단위로 feature map 통계만 축소합니다. full map은 다음 제품 전에 해제됩니다."""
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "variant" in ck["config"]:
        c = ck["config"]
        model = Improved(c["model"], c["variant"], c.get("pooling", "avg"))
        model.load_state_dict(ck["model"], strict=True)
        model.eval()
    else:
        model, ck = load(Path(checkpoint))
    if initialize:
        model = Stage1MVSCN(**ck["config"]["model"]).eval()
    data, _ = evaluation_data(ck)
    if limit:
        data.products = data.products[:limit]
    banks = {}
    spatial = []
    handles = []
    current = {}

    def encoder(m, a, o):
        f = o[-1].detach()
        current.setdefault("pooled", []).append(f.mean((2, 3)).squeeze(0))
        current.setdefault("grid", []).append(F.adaptive_avg_pool2d(f, 2).flatten())
        current.setdefault("avgmax", []).append(
            torch.cat([f.mean((2, 3)), f.amax((2, 3))], 1).flatten()
        )
        spatial.append(
            {
                "channel_variance": float(f.var(1, unbiased=False).mean()),
                "spatial_variance": float(f.var((2, 3), unbiased=False).mean()),
            }
        )

    handles.append(model.image_encoder.register_forward_hook(encoder))
    handles.append(
        model.decoder.register_forward_pre_hook(
            lambda m, a: current.setdefault("decoder", []).append(
                a[0].detach().mean((2, 3)).squeeze(0)
            )
        )
    )
    if model.join is not None:
        handles.append(
            model.join.register_forward_hook(
                lambda m, a, o: current.setdefault("fusion", []).append(
                    o.detach().mean((2, 3)).squeeze(0)
                )
            )
        )
    ids = []
    categories = []
    views = []
    with torch.no_grad():
        for i, p in enumerate(data.products):
            guard(4096, 1536)
            current.clear()
            result, _, _, _ = forward_stage1(model, data, i, "cpu")
            current["token"] = [
                v + model.view_embedding.weight[j].detach()
                if model.view_embedding is not None
                else v
                for j, v in enumerate(current["pooled"])
            ]
            if result["view_projections"] is not None:
                current["projection"] = [v.detach() for v in result["view_projections"]]
            for key, values in current.items():
                banks.setdefault(key, []).extend([v.cpu() for v in values])
            ids.extend([p["product_id"]] * 5)
            categories.extend([p["product_id"].split("/")[0]] * 5)
            views.extend(range(5))
    for h in handles:
        h.remove()
    metrics = {k: feature_metrics(torch.stack(v), ids, categories, views) for k, v in banks.items()}
    record = {
        "checkpoint": str(checkpoint),
        "sha256": sha(checkpoint),
        "step": ck["global_step"],
        "initialized": initialize,
        "products": len(data),
        "metrics": metrics,
        "spatial": spatial,
        "provenance": ck["provenance"],
    }
    (output / "metrics.json").write_text(json.dumps(record, indent=2))
    np.savez_compressed(
        output / "pooled_features.npz",
        **{k: torch.stack(v).numpy() for k, v in banks.items()},
        ids=np.array(ids),
        categories=np.array(categories),
        views=np.array(views),
    )
    return record


def validation_with_representation(model, valid, val_ids):
    """같은 검증 forward에서 작은 projection만 수집해 중복 이미지 처리를 피합니다."""
    vectors = []

    def capture(module, args, result):
        vectors.extend([v.detach().cpu() for v in result["view_projections"]])

    handle = model.register_forward_hook(capture)
    try:
        metrics = live_validation(model, valid, "cpu", 60, val_ids)
    finally:
        handle.remove()
    products = [p for p in valid.products if p["product_id"] in val_ids][:60]
    ids = [p["product_id"] for p in products for _ in range(5)]
    metrics["representation"] = feature_metrics(
        torch.stack(vectors), ids, [p.split("/")[0] for p in ids], list(range(5)) * len(products)
    )
    return metrics


def save_candidate(path, model, opt, sched, c, completed, bank, reason):
    """재개를 허용하지 않더라도 중간 가중치와 상태를 원자적으로 보존합니다."""
    state = {
        "model": model.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
        "config": c,
        "global_step": completed,
        "stage": 1,
        "task": "RGB_SPATIAL_PRETRAINING_NO_CONDITIONS",
        "provenance": stage1_fingerprints(c, "artifacts/spatial/scn/common30k_train_448"),
        "queue": bank,
        "rng_torch": torch.get_rng_state(),
        "rng_numpy": np.random.get_state(),
        "rng_python": __import__("random").getstate(),
        "stop_reason": reason,
        "resume_supported": False,
    }
    temporary = path.with_suffix(".tmp.pt")
    torch.save(state, temporary)
    temporary.replace(path)


def representation_gate(value, baseline_ap):
    """재붕괴 후보의 장기 실행을 막는 잠정 연구 게이트입니다. 성능 인증 기준은 아닙니다."""
    m = value["representation"]
    # Mask AP는 별도로 기록합니다. 초기300step의 AP만으로 공간 표현 후보를 탈락시키지 않습니다.
    value["mask_ap_ratio_to_matched_baseline"] = value["auprc"] / baseline_ap
    return bool(
        m["normalized_std"] >= 0.003337
        and m["gap"] > 0
        and m["same_category_gap"] > 0
        and m["all_top1"] > m["all_random_top1"]
    )


def train(config, output, steps, seconds):
    """새로운 실험만 실행합니다. queue/RNG 완전 복구가 미구현이므로 resume을 지원하지 않습니다."""
    c = yaml.safe_load(Path(config).read_text())
    c["execution_limits"] = {"steps": steps, "seconds": seconds}
    setup(c["seed"], 4)
    from .data import SpatialDataset

    data = SpatialDataset("artifacts/spatial/scn/common30k_train_448", "train", roi_policy="none")
    valid = SpatialDataset(
        "artifacts/spatial/scn/common30k_train_448", "internal_validation", roi_policy="none"
    )
    data.rss_limit_mb = valid.rss_limit_mb = 4096
    train_ids = set(json.loads(Path(c["train_subset"]).read_text())["product_ids"])
    val_ids = set(json.loads(Path(c["eval_subset"]).read_text())["product_ids"])
    assert not train_ids & val_ids
    data.products = [p for p in data.products if p["product_id"] in train_ids]
    model = Improved(c["model"], c["variant"], c.get("pooling", "avg"))
    # 공통 encoder/decoder 시작값은 기존 seed42 모델과 일치시킵니다.
    with torch.random.fork_rng():
        torch.manual_seed(c["seed"])
        reference = Stage1MVSCN(**c["model"])
    shared = {k: v for k, v in reference.state_dict().items() if not k.startswith("contrastive.")}
    model.load_state_dict(shared, strict=False)
    del reference
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c.get("weight_decay", 0))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=2000, eta_min=c["min_lr"])
    from hcgan.common import digest

    bank = []
    rows = []
    start = time.monotonic()
    reason = "STEP_LIMIT"
    completed = 0
    stop_requested = [False]
    handlers = {
        sig: signal.signal(sig, lambda *_: stop_requested.__setitem__(0, True))
        for sig in (signal.SIGINT, signal.SIGTERM)
    }
    output.joinpath("config.yaml").write_text(yaml.safe_dump(c))
    from .rootcause import freeze_sources

    freeze_sources(output)
    with MemoryMonitor() as monitor:
        try:
            for step in range(steps):
                if stop_requested[0]:
                    reason = "SIGNAL"
                    break
                if time.monotonic() - start >= seconds:
                    reason = "TIME_LIMIT"
                    break
                guard(4096, 1536)
                tick = time.monotonic()
                model.train()
                opt.zero_grad(set_to_none=True)
                order = sorted(
                    range(len(data)),
                    key=lambda i: digest(
                        f"{c['seed']}:{step // len(data)}:{data.products[i]['product_id']}"
                    ),
                )
                index = order[step % len(data)]
                pid = data.products[index]["product_id"]
                result, labels, originals, masks = forward_stage1(model, data, index, "cpu")
                mask, _ = stage1_losses(
                    result, labels, {"mask": 1}, c["loss_options"], originals, masks
                )
                z = torch.stack(result["view_projections"])
                ids = [pid] * 5
                v = list(range(5))
                if c["variant"] == "fresh":
                    candidates = [
                        j
                        for j, p in enumerate(data.products)
                        if p["product_id"] != pid
                        and (
                            not c.get("same_category")
                            or p["product_id"].split("/")[0] == pid.split("/")[0]
                        )
                    ]
                    if not candidates:
                        raise ValueError("No distinct negative product")
                    j = candidates[step % len(candidates)]
                    other, _, _, _ = forward_stage1(model, data, j, "cpu")
                    z = torch.cat([z, torch.stack(other["view_projections"])])
                    ids += [data.products[j]["product_id"]] * 5
                    v += list(range(5))
                elif bank:
                    eligible = [(p, t) for p, t in bank if p != pid]
                    if eligible:
                        z = torch.cat([z, torch.stack([t for _, t in eligible])])
                        ids += [p for p, _ in eligible]
                        v += [-1] * len(eligible)
                contrast, diagnostic = pair_loss(z, ids, v)
                if c["variant"] != "fresh":
                    from .stage1 import ContrastiveQueue, contrastive_loss

                    queue = ContrastiveQueue(64)
                    queue.bank = bank.copy()
                    contrast = contrastive_loss(result["view_projections"], queue, product_id=pid)
                    neg = queue.negatives("cpu", product_id=pid)
                    count = 0 if neg is None else len(neg)
                    current_z = torch.stack(result["view_projections"])
                    anchors = F.normalize(
                        torch.stack(
                            [
                                torch.cat([current_z[:j], current_z[j + 1 :]]).mean(0)
                                for j in range(5)
                            ]
                        ),
                        dim=1,
                    )
                    positives = F.normalize(current_z, dim=1)
                    diagnostic.update(
                        negative_count=count,
                        excluded_same_product=sum(p == pid for p, _ in bank),
                        queue_duplicate_products=len(bank) - len({p for p, _ in bank}),
                        positive_logit=float((anchors * positives).sum(1).mean().detach() / 0.2),
                        negative_logit=float(
                            (anchors @ F.normalize(neg, dim=1).T).mean().detach() / 0.2
                        )
                        if count
                        else None,
                        negative_max=float(
                            (anchors @ F.normalize(neg, dim=1).T).max().detach() / 0.2
                        )
                        if count
                        else None,
                        baseline=math.log1p(count),
                        difference=float(contrast.detach()) - math.log1p(count),
                    )
                variance = variance_loss(z, ids) if c["variant"] == "variance" else z.sum() * 0
                auxiliary = 0.1 * contrast + c.get("variance_weight", 1) * variance
                # 보조 손실만의 encoder gradient를 실제 graph에서 따로 측정합니다.
                params = list(model.image_encoder.parameters())
                ag = torch.autograd.grad(auxiliary, params, retain_graph=True, allow_unused=True)
                mg = torch.autograd.grad(mask, params, retain_graph=True, allow_unused=True)
                av = torch.cat(
                    [
                        torch.zeros_like(p).flatten() if g is None else g.flatten()
                        for p, g in zip(params, ag)
                    ]
                )
                mv = torch.cat(
                    [
                        torch.zeros_like(p).flatten() if g is None else g.flatten()
                        for p, g in zip(params, mg)
                    ]
                )
                block_gradients = {}
                offset = 0
                for name, parameter in model.image_encoder.named_parameters():
                    key = name.split(".")[0]
                    size = parameter.numel()
                    item = block_gradients.setdefault(key, [[], []])
                    item[0].append(av[offset : offset + size])
                    item[1].append(mv[offset : offset + size])
                    offset += size
                block_metrics = {
                    key: {
                        "aux_norm": float(torch.cat(a).norm()),
                        "mask_norm": float(torch.cat(m).norm()),
                        "cosine": float(
                            F.cosine_similarity(torch.cat(a)[None], torch.cat(m)[None])
                        ),
                    }
                    for key, (a, m) in block_gradients.items()
                }
                total = mask + auxiliary
                if not torch.isfinite(total):
                    raise FloatingPointError("Nonfinite loss")
                total.backward()
                head_gradient = (
                    sum(
                        float(p.grad.detach().square().sum())
                        for p in model.contrastive.parameters()
                        if p.grad is not None
                    )
                    ** 0.5
                )
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
                opt.step()
                sched.step()
                completed = step + 1
                bank.append((pid, torch.stack(result["view_projections"]).mean(0).detach().clone()))
                bank = bank[-64:]
                normalized = F.normalize(torch.stack(result["view_projections"]).detach(), dim=1)
                row = dict(
                    negative_product_id=data.products[j]["product_id"]
                    if c["variant"] == "fresh"
                    else None,
                    projection_gradient_l2=head_gradient,
                    queue_age_min=1 if bank else None,
                    queue_age_max=len(bank),
                    queue_stale_same_product_cosines=[
                        float(
                            F.cosine_similarity(
                                t[None],
                                torch.stack(result["view_projections"]).mean(0).detach()[None],
                            )
                        )
                        for p, t in bank[:-1]
                        if p == pid
                    ],
                    queue_norm_mean=float(torch.stack([t for _, t in bank]).norm(dim=1).mean())
                    if bank
                    else None,
                    block_gradients=block_metrics,
                    step=completed,
                    product_id=pid,
                    loss=float(total.detach()),
                    contrastive=float(contrast.detach()),
                    variance=float(variance.detach()),
                    aux_encoder_gradient=float(av.norm()),
                    mask_encoder_gradient=float(mv.norm()),
                    gradient_cosine=float(F.cosine_similarity(av[None], mv[None])),
                    normalized_std=float(normalized.std(0, unbiased=False).mean()),
                    norm=float(torch.stack(result["view_projections"]).detach().norm(dim=1).mean()),
                    seconds=time.monotonic() - tick,
                    **diagnostic,
                )
                rows.append(row)
                with (output / "metrics.jsonl").open("a") as f:
                    f.write(json.dumps(row) + "\n")
                if completed % 100 == 0:
                    value = validation_with_representation(model, valid, val_ids)
                    (output / f"validation_{completed:06}.json").write_text(
                        json.dumps(value, indent=2)
                    )
                    print(completed, value, flush=True)
                    save_candidate(
                        output / f"checkpoint_{completed:06}.pt",
                        model,
                        opt,
                        sched,
                        c,
                        completed,
                        bank,
                        "INTERVAL",
                    )
                    baselines = c.get("late_validation_gates", {})
                    if completed in baselines and not representation_gate(
                        value, float(baselines[completed])
                    ):
                        reason = "REPRESENTATION_GATE_FAILED"
                        break
                # 다음 제품을 읽기 전에 이전 두 제품 graph의 참조를 놓아 피크를 줄입니다.
                if c["variant"] == "fresh":
                    del other
                del (
                    result,
                    labels,
                    originals,
                    masks,
                    total,
                    mask,
                    auxiliary,
                    contrast,
                    variance,
                    z,
                    ag,
                    mg,
                    av,
                    mv,
                )
        except KeyboardInterrupt:
            reason = "INTERRUPTED"
        except (MemoryError, FloatingPointError, RuntimeError) as e:
            reason = type(e).__name__ + ":" + str(e)
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
            save_candidate(output / "checkpoint.pt", model, opt, sched, c, completed, bank, reason)

    summary = {
        "variant": c["variant"],
        "steps": completed,
        "stop_reason": reason,
        "peak_rss_mb": monitor.peak(),
        "seconds": time.monotonic() - start,
        "mean_step_seconds": float(np.mean([r["seconds"] for r in rows])) if rows else None,
        "config_sha256": sha(config),
        "last": rows[-1] if rows else None,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    """출력은 매번 새로운 폴더를 요구해 기존 결과를 보호합니다."""
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["audit", "train"])
    p.add_argument("--checkpoint")
    p.add_argument("--config")
    p.add_argument("--output", required=True)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--seconds", type=int, default=600)
    p.add_argument("--limit", type=int)
    p.add_argument("--initialize", action="store_true")
    p.add_argument("--resume")
    a = p.parse_args()
    if a.resume:
        p.error("Exact queue/sampler/RNG resume is not verified; start a new run")
    setup(42, 4)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    if a.action == "audit":
        audit(a.checkpoint, out, a.limit, a.initialize)
    else:
        print(json.dumps(train(a.config, out, a.steps, a.seconds), indent=2))


if __name__ == "__main__":
    main()
