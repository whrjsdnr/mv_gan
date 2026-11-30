"""공통 계약을 고치지 않고448 조건과 선택적 특징 sidecar를 개발자 B에게 전달합니다."""

import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import torch

from hcgan.common import ROOT, digest, dump, output, setup, sha
from hcgan.contracts import (
    VIEWS,
    MultiViewGANInput,
    MultiViewProduct,
    SharedDefectCondition,
    ViewDefectCondition,
)
from hcgan.geometry import bbox, decode_mask, read

from .data import SpatialDataset
from .model import MVSCN
from .preprocess import localize_heatmap
from .training import forward_product


def predict(checkpoint, prepared, product_id=None, split="internal_validation"):
    """실제 RGB에서 예측합니다. 정상 기반 위치 생성 성능이 검증되었다고 해석하면 안 됩니다."""
    setup()
    ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
    data = SpatialDataset(prepared, split)
    if ck["provenance"]["manifest_hash"] != data.state["manifest_hash"]:
        raise ValueError("Checkpoint 데이터 버전 불일치")
    if ck["provenance"]["prior_hash"] != sha(Path(prepared) / "heatmaps/manifest.json"):
        raise ValueError("Checkpoint prior 버전 불일치")
    index = (
        next((i for i, p in enumerate(data.products) if p["product_id"] == product_id), None)
        if product_id
        else 0
    )
    if index is None or not data.products:
        raise ValueError("해당 제품이 지정한 split에 없습니다.")
    model = MVSCN(**ck["config"]["model"])
    model.load_state_dict(ck["model"])
    model.eval()
    with torch.no_grad():
        result, labels = forward_product(model, data, index, "cpu")
    return ck, data, index, result, labels


def export_conditions(
    checkpoint,
    prepared,
    condition_mask,
    defect_class_id,
    destination,
    product_id=None,
    split="internal_validation",
    visibility_confidence=0.75,
    threshold=0.5,
    allow_uncalibrated=False,
):
    """외부의 실제 형태 마스크를 요청 조건으로 받아 기존 입력 계약 JSON을 만듭니다.

    canonical mask는 요청 조건입니다. 각 시점 정답으로 복제하지 않습니다. 미보정 가시성의
    신뢰도가 낮으면 UNKNOWN/빈 목표로 보류하고, 정상 배치 성능을 허위로 승인하지 않습니다.
    """
    ck, data, index, result, labels = predict(checkpoint, prepared, product_id, split)
    p = data.products[index]
    rows = data.rows(p["product_id"])
    folder = output(Path(destination) / "metadata.json").parent
    mapping = json.loads((ROOT / "manifests/taxonomy.json").read_text())["name_to_id"]
    if not 0 <= defect_class_id < 111 or not any(
        v == defect_class_id and k.startswith(p["category"] + "/") for k, v in mapping.items()
    ):
        raise ValueError("요청 불량 ID가 품목과 원본111 불량 정의에 맞지 않습니다.")
    condition_mask = Path(condition_mask).expanduser()
    canonical = decode_mask(read(condition_mask, True))
    canonical = (
        cv2.resize(canonical.astype(np.uint8), (448, 448), interpolation=cv2.INTER_NEAREST) > 0
    )
    if not canonical.any():
        raise ValueError("요청 형태 마스크가448 nearest 변환에서 소실되었습니다.")
    yy, xx = np.nonzero(canonical)
    shared = SharedDefectCondition(
        defect_instance_id="SCN_REQUEST_" + digest([product_id, sha(condition_mask), 42])[:16],
        category_id=p["category_id"],
        defect_class_id=defect_class_id,
        novel_defect_id=None,
        generation_policy="frequency",
        surface_region="REVIEW_REQUIRED",
        canonical_position=(float(xx.mean() / 448), float(yy.mean() / 448)),
        canonical_mask=canonical,
        size=float(canonical.mean()),
        orientation=0,
        intensity=0.5,
        morphology_type="EXTERNAL_REAL_MASK_REQUEST",
        latent_seed=42,
        geometry_status="APPROXIMATE",
    )
    product = MultiViewProduct(
        product_id=p["product_id"],
        category_id=p["category_id"],
        category_name=p["category"],
        split=split,
        view_ids=VIEWS,
        image_paths=tuple(r["image_path"] for r in rows),
        mask_paths=tuple(r["mask_path"] or None for r in rows),
        roi_paths=(None,) * 5,
        image_shapes=tuple((r["height"], r["width"]) for r in rows),
        product_label=p["status"],
        view_labels=tuple(r["status"] for r in rows),
        annotation_status=tuple(
            "KNOWN_MASK"
            if r["mask_path"]
            else "KNOWN_NORMAL"
            if r["status"] == "OK"
            else "MISSING_MASK"
            for r in rows
        ),
        manifest_hash=data.state["manifest_hash"],
        scope=data.state["scope"],
    )
    views = []
    visibility = []
    valid = []
    vectors = []
    masks = []
    probabilities = []
    roi_arrays = []
    for pred, label in zip(result["views"], labels):
        prob = torch.sigmoid(pred["mask_logits"])[0, 0].numpy()
        roi = label["roi"][0, 0].numpy().astype(bool)
        confidence = float(pred["visibility_confidence"])
        vp = float(pred["visibility_probability"])
        status = (
            "UNKNOWN"
            if confidence < visibility_confidence
            else "VISIBLE"
            if vp >= 0.5
            else "NOT_VISIBLE"
        )
        if not allow_uncalibrated:
            status = "UNKNOWN"
        target = (prob >= threshold) & roi if status == "VISIBLE" else np.zeros((448, 448), bool)
        if status == "VISIBLE" and not target.any():
            status = "UNKNOWN"
        transform = dict(
            label["transform"],
            format="XYXY_EXCLUSIVE",
            frame="PATCH",
            heatmap_frame="FULL_IMAGE_NORMALIZED",
            geometry_status="APPROXIMATE",
            patch_bbox=label["transform"]["crop"],
        )
        with np.load(Path(prepared) / f"heatmaps/{p['category']}/{label['row']['view']}.npz") as z:
            h = np.full((64, 64), np.nan, np.float32)
            np.divide(z["positive"], z["known"], out=h, where=z["known"] > 0)
            conf = np.minimum(z["known"] / 5, 1)
            heat = np.stack(
                [
                    h,
                    conf,
                    np.where(z["known"] > 0, conf * (1 - np.nan_to_num(h)) ** 2, 0),
                    (z["known"] >= 5) & (z["positive"] == 0),
                    z["known"] > 0,
                ]
            ).astype(np.float32)
        pos = None
        if target.any():
            y, x = np.nonzero(target)
            pos = (float(x.mean()), float(y.mean()))
        views.append(
            ViewDefectCondition(
                view_id=label["row"]["view"],
                visibility_status=status,
                visibility_confidence=confidence,
                target_mask=target,
                roi_mask=roi,
                heatmap=heat,
                target_bbox=tuple(bbox(target)) if target.any() else None,
                patch_bbox=tuple(label["transform"]["crop"]),
                projected_position=pos,
                projected_size=float(target.mean()),
                projected_orientation=None,
                projection_method="LEARNED_OBSERVED_RGB_NOT_VERIFIED_GEOMETRY",
                projection_confidence=0,
                coordinate_transform=transform,
            )
        )
        visibility.append(1.0 if status == "VISIBLE" else 0.0)
        valid.append(status != "UNKNOWN")
        vectors.append(pred["feature_vector"].numpy())
        masks.append(target)
        probabilities.append(prob)
        roi_arrays.append(roi)

    def load(j):
        # 학습 때와 같은448 전처리를 재사용하므로 원본을64에서 확대하는 경로가 없습니다.
        return next(frame["image"] for k, frame in enumerate(data.iter_views(index)) if k == j)

    payload = MultiViewGANInput(
        products=(product,),
        shared_conditions=(shared,),
        view_conditions=(tuple(views),),
        shared_latent=torch.randn(1, 8, generator=torch.Generator().manual_seed(42)),
        view_ids=torch.arange(5)[None],
        visibility=torch.tensor([visibility]),
        visibility_valid=torch.tensor([valid]),
        category_ids=torch.tensor([p["category_id"]]),
        defect_class_ids=torch.tensor([defect_class_id]),
        manifest_hash=data.state["manifest_hash"],
        provider_mode="existing",
        load_view=load,
    )
    payload.validate()
    for _ in payload.iter_views():
        pass

    # 공통 자료형을 바꾸지 않는 독립 JSON writer입니다. 기존 B reader로 roundtrip 검사합니다.
    def numbers(value):
        if hasattr(value, "tolist"):
            return numbers(value.tolist())
        if isinstance(value, dict):
            return {k: numbers(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [numbers(x) for x in value]
        if isinstance(value, float) and not np.isfinite(value):
            return None
        return value

    raw = {
        "contract_version": shared.condition_version,
        "provider_mode": "existing",
        "products": [asdict(product)],
        "shared_conditions": [asdict(shared)],
        "view_conditions": [[asdict(v) for v in views]],
        "shared_latent": payload.shared_latent,
        "view_ids": payload.view_ids,
        "visibility": payload.visibility,
        "visibility_valid": payload.visibility_valid,
        "manifest_hash": payload.manifest_hash,
    }
    dump(folder / "gan_conditions.json", numbers(raw))
    np.savez_compressed(
        output(folder / "spatial_features.npz"),
        feature_vectors=np.stack(vectors),
        probability_maps=np.stack(probabilities),
        target_masks=np.stack(masks),
        roi_masks=np.stack(roi_arrays),
    )
    # B의 reader는 Crop 후448 resize를 같은 보간으로 고정하지 않습니다. 값의 동등성을 따로 측정합니다.
    from hcgan.adapters.condition_json import load_conditions

    restored = load_conditions(folder / "gan_conditions.json", data_root=data.state["data_root"])
    restored.validate()
    rgb_error = max(
        float((a[1] - b[1]).abs().max())
        for a, b in zip(payload.iter_views(), restored.iter_views())
    )
    adapted = load_conditions(folder / "gan_conditions.json", load_view=load)
    adapted.validate()
    adapted_rgb_error = max(
        float((a[1] - b[1]).abs().max()) for a, b in zip(payload.iter_views(), adapted.iter_views())
    )
    sidecar = {
        "schema": "MV_SCN_OPTIONAL_FEATURE_SIDECAR_V1",
        "core_contract_unchanged": True,
        "checkpoint_sha256": sha(checkpoint),
        "model_version": "MV-SCN-v1-448",
        "task": ck["task"],
        "data_scope": data.state["scope"],
        "product_id": p["product_id"],
        "geometry": "UNVERIFIED",
        "quality_status": "REVIEW_REQUIRED",
        "visibility_uncertainty": "BERNOULLI_ENTROPY_UNCALIBRATED",
        "uncalibrated_proposals_opt_in": allow_uncalibrated,
        "predicted_visibility_probabilities": [
            float(v["visibility_probability"]) for v in result["views"]
        ],
        "feature_file": "spatial_features.npz",
        "feature_sha256": sha(folder / "spatial_features.npz"),
        "trained_heads": ck["trained_heads"],
        "coordinate_supervision": ck["coordinate_supervision"],
        "statuses": [v.visibility_status for v in views],
        "input_image_shapes": [[1, 3, 448, 448]] * 5,
        "legacy_reader_rgb_max_error": rgb_error,
        "a_loader_rgb_max_error": adapted_rgb_error,
        "compatibility_note": "기존 B JSON reader는 INTER_AREA를 사용하므로 MV bilinear/antialias와 픽셀 동등하지 않습니다. A의448 loader를 연결해야 합니다.",
    }
    dump(folder / "metadata.json", sidecar)
    return sidecar


def iter_gan_views(inputs):
    """448 RGB와 동일 Crop의 local heat를 제공합니다. 기존 B 가중치용 채널 순서도 명시합니다."""
    inputs.validate()
    for j, image, conditions in inputs.iter_views():
        view = conditions[0]
        t = view.coordinate_transform
        local = localize_heatmap(view.heatmap, t["original_shape"], view.patch_bbox, grid=448)
        yield {
            "view_id": view.view_id,
            "image": image,
            "target_mask": torch.tensor(view.target_mask)[None, None],
            "roi_mask": torch.tensor(view.roi_mask)[None, None],
            "heatmap_contract_order": torch.tensor(np.nan_to_num(local))[None],
            "heatmap_existing_gan_order": torch.tensor(np.nan_to_num(local[[0, 2, 3, 1, 4]]))[None],
            "visibility_status": view.visibility_status,
            "coordinate_transform": t,
        }


def load_gan_conditions(path, prepared):
    """공통 B reader의 기존 callback 확장을 써서448 RGB와 숫자 조건을 다시 읽습니다.

    B의 기본 INTER_AREA를 임의 수정하지 않습니다. 반환 input은 기존 계약 객체이며,
    특징은 별도 sidecar입니다. 실제 GAN forward/학습의 성능을 검증하는 함수는 아닙니다.
    """
    from hcgan.adapters.condition_json import load_conditions

    raw = json.loads(Path(path).read_text())
    product = raw["products"][0]
    data = SpatialDataset(prepared, product["split"])
    if raw["manifest_hash"] != data.state["manifest_hash"]:
        raise ValueError("GAN Export와 준비 데이터 버전이 다릅니다.")
    index = next(
        (i for i, p in enumerate(data.products) if p["product_id"] == product["product_id"]), None
    )
    if index is None:
        raise ValueError("Export 원본 제품이 이 split에 없습니다.")

    def load(j):
        return next(f["image"] for k, f in enumerate(data.iter_views(index)) if k == j)

    inputs = load_conditions(path, load_view=load)
    metadata_path = Path(path).parent / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    if sha(Path(path).parent / metadata["feature_file"]) != metadata["feature_sha256"]:
        raise ValueError("공간 특징 sidecar SHA256이 다릅니다.")
    return inputs, metadata
