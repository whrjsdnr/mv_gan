"""공간 개발용 Overlay와 기존 단일 시점 GAN 연결을 구분합니다."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from hcgan.common import digest, output, sha
from hcgan.contracts import MultiViewGANOutput
from hcgan.models import Generator


def changed_bbox(change):
    """목표 마스크가 아니라 실제 RGB 변화(1/255 초과)의 BBox입니다."""
    yy, xx = torch.where(change[0, 0] > 1 / 255)
    return (int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1)) if len(xx) else None


def assemble(inputs, images, residuals, alphas, mode, checkpoint_hash, version):
    """다섯 시점의 결과를 공통 출력 계약으로 묶습니다. 현재 제품 batch=1만 지원합니다."""
    masks = []
    changes = []
    for j, normal, views in inputs.iter_views():
        masks.append(torch.tensor(views[0].target_mask)[None, None])
        changes.append((images[j] - normal).abs().mean(1, keepdim=True))
    out = MultiViewGANOutput(
        synthetic_product_id="MV_DEV_"
        + digest(
            [
                inputs.products[0].product_id,
                inputs.shared_conditions[0].latent_seed,
                version,
                checkpoint_hash,
                inputs.shared_conditions[0].defect_instance_id,
            ]
        )[:16],
        source_product_id=inputs.products[0].product_id,
        generated_images=tuple(images),
        residual_maps=tuple(residuals),
        alpha_masks=tuple(alphas),
        effective_change_masks=tuple(changes),
        target_masks=tuple(masks),
        generated_bboxes=tuple(changed_bbox(x) for x in changes),
        shared_condition=inputs.shared_conditions[0],
        view_conditions=inputs.view_conditions[0],
        checkpoint_hash=checkpoint_hash,
        generator_version=version,
        generation_seed=inputs.shared_conditions[0].latent_seed,
        quality_status="REVIEW_REQUIRED",
        provider_mode=inputs.provider_mode,
        generator_mode=mode,
    )
    return out.validate(inputs)


class MockGenerator:
    """마스크 Overlay 전용입니다. 출력은 절대 GAN 합성 학습 결과로 보고하지 않습니다."""

    def generate(self, inputs):
        inputs.validate()
        images = []
        residuals = []
        alphas = []
        for j, normal, views in inputs.iter_views():
            v = views[0]
            m = torch.tensor(v.target_mask)[None, None]
            delta = torch.zeros_like(normal)
            delta[:, 0] = 0.15
            alpha = torch.ones_like(m, dtype=torch.float32)
            fake = (
                (normal + m * delta).clamp(0, 1)
                if v.visibility_status in ["VISIBLE", "PARTIALLY_VISIBLE"]
                else normal.clone()
            )
            images.append(fake)
            residuals.append(delta)
            alphas.append(alpha)
        return assemble(inputs, images, residuals, alphas, "mock", "", "MOCK_OVERLAY_NOT_GAN")


class ExistingGeneratorAdapter:
    """같은 기존 Generator와 latent를 시점별로 호출하는 연결 시험입니다.

    Cross-view fusion이나 멀티뷰 손실은 구현하지 않습니다. 기존 체크포인트를 쓰더라도
    이 연결만으로 물리적 멀티뷰 일관성이 검증되었다고 주장할 수 없습니다.
    """

    def __init__(self, checkpoint):
        path = Path(checkpoint)
        if not path.exists():
            raise ValueError("기존 GAN checkpoint가 필요합니다. Mock으로 자동 대체하지 않습니다.")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.model = Generator(**ck["config"]["model"])
        self.model.load_state_dict(ck["generator"])
        self.model.eval()
        self.checkpoint_hash = sha(path)
        self.scope = ck.get("scope", "UNKNOWN")

    def generate(self, inputs):
        inputs.validate(self.model.latent)
        images = []
        residuals = []
        alphas = []
        with torch.no_grad():
            for j, normal, views in inputs.iter_views():
                v = views[0]
                m = torch.tensor(v.target_mask, dtype=torch.float32)[None, None]
                # 새 계약 채널 순서는 H,confidence,rare,unseen,ROI입니다.
                # 기존 Generator는 H,rare,unseen,confidence,ROI 순서를 사용하므로 명시적으로 재배열합니다.
                heat = torch.tensor(np.nan_to_num(v.heatmap[[0, 2, 3, 1, 4]]))[None]
                heat = torch.nn.functional.interpolate(heat, size=normal.shape[-2:], mode="nearest")
                ids = torch.tensor(
                    [[int(inputs.category_ids[0]), j, int(inputs.defect_class_ids[0]), 0]]
                )
                if ids[0, 2] < 0:
                    raise ValueError(
                        "신규 유형의 기존 texture class 연결 정책은 아직 구현하지 않았습니다."
                    )
                c = inputs.shared_conditions[0]
                continuous = torch.tensor(
                    [[float(m.mean()), np.sin(c.orientation), np.cos(c.orientation), c.intensity]],
                    dtype=torch.float32,
                )
                if v.visibility_status in ["NOT_VISIBLE", "UNKNOWN"]:
                    result = {
                        "image": normal.clone(),
                        "residual": torch.zeros_like(normal),
                        "alpha": torch.zeros_like(m),
                    }
                else:
                    result = self.model(normal, m, heat, ids, continuous, inputs.shared_latent)
                images.append(result["image"])
                residuals.append(result["residual"])
                alphas.append(result["alpha"])
        return assemble(
            inputs,
            images,
            residuals,
            alphas,
            "existing",
            self.checkpoint_hash,
            "EXISTING_SINGLE_VIEW_ADAPTER_" + self.scope,
        )


def generator_adapter(mode, checkpoint=None):
    """모드 선택은 명시적입니다. real 미구현은 오류이며 Mock으로 숨기지 않습니다."""
    if mode == "mock":
        return MockGenerator()
    if mode == "existing":
        return ExistingGeneratorAdapter(checkpoint or "")
    if mode == "real":
        raise NotImplementedError(
            "NOT_IMPLEMENTED: 실제 MV-HCGAN Generator는 개발자 B의 연구 과제입니다."
        )
    raise ValueError("알 수 없는 generator 모드")


def preview(inputs, result=None, path="artifacts/team/mock_five_views.png"):
    """5시점 마스크/위치/BBox/가시성/ROI 위반/공통 ID를 한 패널에서 확인합니다."""
    panels = []
    for j, normal, views in inputs.iter_views():
        v = views[0]
        x = normal if result is None else result.generated_images[j]
        rgb = np.uint8(x[0].detach().numpy().transpose(1, 2, 0) * 255)
        panel = Image.fromarray(rgb).resize((192, 192))
        draw = ImageDraw.Draw(panel)
        # 범위 밖인 조건도 디버그 패널에서 눈에 띄게 표시할 수 있습니다.
        violation = bool((v.target_mask & ~v.roi_mask).any())
        draw.text((3, 3), f"{v.view_id} {v.visibility_status}", fill="yellow")
        draw.text(
            (3, 17),
            "ROI VIOLATION" if violation else "ROI OK",
            fill="red" if violation else "white",
        )
        if v.target_bbox:
            h, w = v.target_mask.shape
            b = v.target_bbox
            draw.rectangle(
                (b[0] * 192 / w, b[1] * 192 / h, (b[2] - 1) * 192 / w, (b[3] - 1) * 192 / h),
                outline="lime",
            )
        panels.append(panel)
    canvas = Image.new("RGB", (960, 224))
    for j, panel in enumerate(panels):
        canvas.paste(panel, (j * 192, 32))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (3, 3), "MOCK / DEV_ONLY - " + inputs.shared_conditions[0].defect_instance_id, fill="white"
    )
    canvas.save(output(path))
    output(str(Path(path).with_suffix(".json"))).write_text(
        json.dumps(
            {
                "provider": inputs.provider_mode,
                "generator": result.generator_mode if result else "NONE",
                "geometry": inputs.shared_conditions[0].geometry_status,
                "shared_defect_instance_id": inputs.shared_conditions[0].defect_instance_id,
            },
            indent=2,
        )
    )
    return str(output(path))
