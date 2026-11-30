"""MV-HCGAN 공통 계약입니다. UNKNOWN은 불가시 정답이 아니며 MOCK은 실제 기하학이 아닙니다."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import PurePosixPath

import numpy as np
import torch

VIEWS = ("C1", "C2", "C3", "C4", "C5")
HEATMAP_CHANNELS = (
    "defect_probability",
    "confidence_map",
    "rare_region_map",
    "unseen_region_map",
    "roi_mask",
)
VISIBILITY = ("VISIBLE", "PARTIALLY_VISIBLE", "NOT_VISIBLE", "UNKNOWN")
GEOMETRY = ("MOCK", "APPROXIMATE", "STATISTICAL", "VERIFIED")
VERSION = "mv-hcgan-contract-v1"


class ContractError(ValueError):
    pass


def require(condition, message):
    """조건이 틀리면 조용히 고치지 않고 이해 가능한 계약 오류로 알립니다."""
    if not condition:
        raise ContractError(message)


def safe_relative(path):
    """팀원별 데이터 위치가 달라도 읽도록 상대 경로만 허용합니다."""
    return not path or (
        not PurePosixPath(path).is_absolute() and ".." not in PurePosixPath(path).parts
    )


@dataclass(frozen=True)
class MultiViewProduct:
    """같은 제품의 다섯 원본 경로와 제품/시점 라벨을 묶습니다. 경로는 상대 경로입니다."""

    product_id: str
    category_id: int
    category_name: str
    split: str
    view_ids: tuple[str, ...]
    image_paths: tuple[str, ...]
    mask_paths: tuple[str | None, ...]
    roi_paths: tuple[str | None, ...]
    image_shapes: tuple[tuple[int, int], ...]  # 원본 (높이, 너비)를 C1~C5 순서로 저장합니다.
    product_label: str  # 제품 전체의 정상/불량이며 시점별 라벨과 다를 수 있습니다.
    view_labels: tuple[str, ...]  # 누락 주석 시점은 UNKNOWN을 유지합니다.
    annotation_status: tuple[str, ...]
    manifest_hash: str
    scope: str = "DEV_ONLY"

    def validate(self):
        """Shape·라벨·좌표·출처를 검사하고 조건 위반은 예외로 알립니다."""
        require(bool(self.product_id), "Missing product_id")
        require(tuple(self.view_ids) == VIEWS, "View order must be C1,C2,C3,C4,C5")
        require(
            self.split in ["train", "internal_validation", "validation", "test"], "Unknown split"
        )
        require(0 <= self.category_id < 30, "Category ID outside 0..29")
        for field in [
            self.image_paths,
            self.mask_paths,
            self.roi_paths,
            self.image_shapes,
            self.view_labels,
            self.annotation_status,
        ]:
            require(len(field) == 5, "Exactly five ordered views required")
        require(len(set(self.image_paths)) == 5, "Repeated view image")
        # 기존 메타데이터의 정상 제품 ID는 OK/NORMAL/S번호이며 실제 경로는 OK/S번호입니다.
        # 이 명시적 별칭만 허용하고 제품 ID 자체나 기존 split은 바꾸지 않습니다.
        import re

        for expected, path in zip(VIEWS, self.image_paths):
            match = re.search(r"_C([1-5])(?:_|\.)", PurePosixPath(path).name)
            require(
                match is not None and "C" + match[1] == expected,
                "Image filename/view order mismatch",
            )
        require(
            all(safe_relative(p) for p in [*self.image_paths, *self.mask_paths, *self.roi_paths]),
            "Paths must be dataset-relative",
        )
        require(
            all(
                p and str(PurePosixPath(p).parent) == self.product_id.replace("/OK/NORMAL/", "/OK/")
                for p in self.image_paths
            ),
            "Product ID/path mismatch",
        )
        require(all(len(s) == 2 and min(s) > 0 for s in self.image_shapes), "Invalid image shapes")
        require(self.product_label in ["OK", "NG", "UNKNOWN"], "Invalid product label")
        require(all(x in ["OK", "NG", "UNKNOWN"] for x in self.view_labels), "Invalid view labels")
        require(
            all(
                x in ["KNOWN_NORMAL", "KNOWN_MASK", "MISSING_MASK", "UNKNOWN"]
                for x in self.annotation_status
            ),
            "Invalid annotation status",
        )
        for label, status, path in zip(self.view_labels, self.annotation_status, self.mask_paths):
            if status == "KNOWN_MASK":
                require(bool(path), "Known mask must reference file")
            if label == "NG" and not path:
                require(
                    status in ["MISSING_MASK", "UNKNOWN"], "Missing NG mask must remain UNKNOWN"
                )
        require(
            self.product_label != "OK" or all(v == "OK" for v in self.view_labels),
            "Normal product has non-normal view",
        )
        require(len(self.manifest_hash) == 64, "Manifest SHA256 required")
        return self


@dataclass(frozen=True)
class SharedDefectCondition:
    """다섯 시점이 공유하는 하나의 불량 조건입니다. 기존 클래스와 신규 ID를 섞지 않습니다."""

    defect_instance_id: str
    category_id: int
    defect_class_id: int | None  # 기존 불량0~110. 신규 유형은 None과 별도 novel ID를 씁니다.
    novel_defect_id: str | None
    generation_policy: str
    surface_region: str
    canonical_position: tuple[float, float]
    canonical_mask: np.ndarray  # bool 배열. 실제 마스크의 출처와 좌표 가정을 함께 기록합니다.
    size: float
    orientation: float
    intensity: float
    morphology_type: str
    latent_seed: int
    geometry_status: str
    condition_version: str = VERSION

    def validate(self):
        """Shape·라벨·좌표·출처를 검사하고 조건 위반은 예외로 알립니다."""
        require(bool(self.defect_instance_id), "Missing common defect instance ID")
        require(0 <= self.category_id < 30, "Invalid category ID")
        require(
            (self.defect_class_id is None) != (self.novel_defect_id is None),
            "Choose existing defect ID OR novel ID",
        )
        if self.defect_class_id is not None:
            require(
                0 <= self.defect_class_id < 111,
                "Existing defect must use preserved 0..110; OK IDs 111..140 are not defects",
            )
        require(
            self.generation_policy
            in [
                "random",
                "frequency",
                "rare",
                "unseen",
                "boundary",
                "hybrid",
                "rare_class",
                "novel_morphology",
            ],
            "Invalid generation policy",
        )
        require(
            len(self.canonical_position) == 2 and all(0 <= x <= 1 for x in self.canonical_position),
            "Canonical position must be normalized",
        )
        require(
            self.canonical_mask.ndim == 2
            and self.canonical_mask.dtype == np.bool_
            and self.canonical_mask.any(),
            "Canonical mask must be nonempty bool",
        )
        require(
            0 < self.size <= 1 and 0 <= self.intensity <= 1, "Invalid normalized size/intensity"
        )
        require(np.isfinite(self.orientation), "Nonfinite orientation")
        require(self.geometry_status in GEOMETRY, "Geometry status required")
        require(self.condition_version == VERSION, "Contract version mismatch")
        return self


@dataclass(frozen=True)
class ViewDefectCondition:
    """한 시점의 가시성, 국소 마스크, 전체 히트맵과 좌표 변환을 함께 보관합니다."""

    view_id: str
    visibility_status: str
    visibility_confidence: float
    target_mask: np.ndarray
    roi_mask: np.ndarray
    heatmap: np.ndarray  # K×64×64. 채널 순서는 공통 설정과 같아야 합니다.
    target_bbox: tuple[int, int, int, int] | None
    patch_bbox: tuple[int, int, int, int]
    projected_position: tuple[float, float] | None
    projected_size: float | None
    projected_orientation: float | None
    projection_method: str
    projection_confidence: float
    coordinate_transform: dict

    def validate(self):
        """Shape·라벨·좌표·출처를 검사하고 조건 위반은 예외로 알립니다."""
        require(self.view_id in VIEWS, "Invalid view ID")
        require(self.visibility_status in VISIBILITY, "Invalid visibility status")
        require(
            0 <= self.visibility_confidence <= 1 and 0 <= self.projection_confidence <= 1,
            "Invalid confidence",
        )
        require(
            self.target_mask.dtype == np.bool_ and self.roi_mask.dtype == np.bool_,
            "Masks must be bool",
        )
        require(
            self.target_mask.ndim == 2 and self.target_mask.shape == self.roi_mask.shape,
            "Mask/ROI shape mismatch",
        )
        require(not (self.target_mask & ~self.roi_mask).any(), "Whole mask exceeds ROI")
        require(
            self.heatmap.shape == (len(HEATMAP_CHANNELS), 64, 64),
            "Heatmap shape/channel contract mismatch",
        )
        # NaN H is meaningful only at confidence0; all remaining channels must be finite.
        require(np.isfinite(self.heatmap[1:]).all(), "Nonfinite heatmap metadata")
        require(not np.isinf(self.heatmap[0]).any(), "Infinite probability")
        require(
            not ((~np.isfinite(self.heatmap[0])) & (self.heatmap[1] > 0)).any(),
            "UNKNOWN probability has positive confidence",
        )
        finite = self.heatmap[np.isfinite(self.heatmap)]
        require((finite >= 0).all() and (finite <= 1).all(), "Heatmap outside 0..1")
        h, w = self.target_mask.shape
        if self.visibility_status in ["VISIBLE", "PARTIALLY_VISIBLE"]:
            require(self.target_mask.any(), "Visible view needs target mask")
        elif self.visibility_status == "NOT_VISIBLE":
            require(
                not self.target_mask.any() and self.target_bbox is None,
                "Invisible view must have no defect",
            )
        # UNKNOWN can carry a proposed mask but has no visibility supervision.
        if self.target_mask.any():
            yy, xx = np.nonzero(self.target_mask)
            expected = (int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1))
            require(self.target_bbox == expected, "Target BBox must match mask, XYXY exclusive")
        else:
            require(self.target_bbox is None, "Empty mask must have no BBox")
        p = self.patch_bbox
        require(
            len(p) == 4
            and all(isinstance(x, int) for x in p)
            and 0 <= p[0] < p[2]
            and 0 <= p[1] < p[3],
            "Invalid original patch BBox",
        )
        t = self.coordinate_transform
        require(
            t.get("format") == "XYXY_EXCLUSIVE" and t.get("frame") in ["PATCH", "FULL_IMAGE"],
            "Explicit coordinate frame required",
        )
        require(
            t.get("heatmap_frame") == "FULL_IMAGE_NORMALIZED", "Heatmap reference frame required"
        )
        require(t.get("geometry_status") in GEOMETRY, "Transform geometry status required")
        require(t.get("patch_bbox") == list(p), "Transform/patch BBox mismatch")
        matrix = np.asarray(t.get("original_to_patch"), float)
        require(
            matrix.shape == (3, 3)
            and np.isfinite(matrix).all()
            and abs(np.linalg.det(matrix)) > 1e-12,
            "Invalid coordinate transform matrix",
        )
        # 원본 Crop 사각형의 양 끝이 실제 Patch의 (0,0)/(W,H)로 옮겨지는지 확인합니다.
        corners = np.array([[p[0], p[1], 1], [p[2], p[3], 1]], float).T
        mapped = matrix @ corners
        require((np.abs(mapped[2]) > 1e-12).all(), "Coordinate transform maps to infinity")
        require(
            np.allclose((mapped[:2] / mapped[2]).T, [[0, 0], [w, h]], atol=1e-5),
            "Coordinate transform/crop scale mismatch",
        )
        if self.projected_position is not None:
            require(
                len(self.projected_position) == 2
                and 0 <= self.projected_position[0] < w
                and 0 <= self.projected_position[1] < h,
                "Projected center outside target frame",
            )
        return self


@dataclass
class ViewPayload:
    """한 시점만 메모리에 올리기 위한 RGB Tensor와 조건 묶음입니다."""

    image: torch.Tensor  # [B,3,H,W]; lazy: only one view is required in RAM
    condition: ViewDefectCondition


@dataclass
class MultiViewGANInput:
    """A에서 B로 전달하는 입력입니다. RGB는 한 시점씩 불러와도 됩니다."""

    products: tuple[MultiViewProduct, ...]
    shared_conditions: tuple[SharedDefectCondition, ...]
    view_conditions: tuple[tuple[ViewDefectCondition, ...], ...]
    shared_latent: torch.Tensor  # 제품마다 한 번 뽑아 5시점에 같은 값을 전달합니다.
    view_ids: torch.Tensor
    visibility: torch.Tensor  # VISIBLE1 / PARTIAL .5 / NOT_VISIBLE0 / UNKNOWN0 with valid=false
    visibility_valid: torch.Tensor
    category_ids: torch.Tensor
    defect_class_ids: torch.Tensor  # novel=-1; never write -1 to original 141 taxonomy
    manifest_hash: str
    provider_mode: str
    load_view: Callable[[int], torch.Tensor] | None = None
    images: torch.Tensor | None = None
    target_masks: torch.Tensor | None = None
    roi_masks: torch.Tensor | None = None
    heatmaps: torch.Tensor | None = None

    def validate(self, latent_dim=None, for_training=False):
        """Shape·라벨·좌표·출처를 검사하고 조건 위반은 예외로 알립니다."""
        from hcgan.common.config import load_contract_config

        from .validation import validate_taxonomy

        if latent_dim is None:
            latent_dim = load_contract_config()["latent_dim"]
        validate_taxonomy(self)
        b = len(self.products)
        require(
            b > 0 and len(self.shared_conditions) == len(self.view_conditions) == b,
            "Batch contract mismatch",
        )
        require(
            self.provider_mode in ["mock", "existing", "real"], "Explicit provider mode required"
        )
        require(
            self.shared_latent.shape == (b, latent_dim)
            and torch.isfinite(self.shared_latent).all(),
            "Shared latent shape/finite mismatch",
        )
        require(
            self.view_ids.shape == (b, 5)
            and torch.equal(self.view_ids.cpu(), torch.arange(5).expand(b, 5)),
            "View IDs/order mismatch",
        )
        require(
            self.visibility.shape == self.visibility_valid.shape == (b, 5)
            and self.visibility_valid.dtype == torch.bool,
            "Visibility shape/type mismatch",
        )
        require(
            self.category_ids.shape == self.defect_class_ids.shape == (b,),
            "ID tensor shape mismatch",
        )
        require(len({p.product_id for p in self.products}) == b, "Repeated product IDs in batch")
        for i, (p, c, views) in enumerate(
            zip(self.products, self.shared_conditions, self.view_conditions)
        ):
            p.validate()
            c.validate()
            require(p.manifest_hash == self.manifest_hash, "Data version mismatch")
            require(
                p.category_id == c.category_id == int(self.category_ids[i]), "Category ID mismatch"
            )
            require(
                int(self.defect_class_ids[i])
                == (c.defect_class_id if c.defect_class_id is not None else -1),
                "Class ID mismatch",
            )
            if for_training:
                require(p.split == "train", "Training requires source train products only")
            require(tuple(v.view_id for v in views) == VIEWS, "Condition view order mismatch")
            for j, v in enumerate(views):
                v.validate()
                known = v.visibility_status != "UNKNOWN"
                require(
                    bool(self.visibility_valid[i, j]) == known,
                    "UNKNOWN visibility supervision mismatch",
                )
                expected = {
                    "VISIBLE": 1.0,
                    "PARTIALLY_VISIBLE": 0.5,
                    "NOT_VISIBLE": 0.0,
                    "UNKNOWN": 0.0,
                }[v.visibility_status]
                require(float(self.visibility[i, j]) == expected, "Visibility encoding mismatch")
                if self.provider_mode == "real":
                    require(
                        c.geometry_status != "MOCK"
                        and v.coordinate_transform["geometry_status"] != "MOCK",
                        "Real provider cannot contain MOCK geometry",
                    )
        require(
            self.images is not None or self.load_view is not None,
            "Dense images or lazy loader required",
        )
        if self.images is not None:
            require(
                self.images.ndim == 5 and self.images.shape[:3] == (b, 5, 3),
                "Images shape must be B,5,3,H,W",
            )
            for j in range(5):
                self._validate_image(self.images[:, j], j)
        for value, channels, resolution in [
            (self.target_masks, 1, None),
            (self.roi_masks, 1, None),
            (self.heatmaps, len(HEATMAP_CHANNELS), 64),
        ]:
            if value is not None:
                require(
                    value.ndim == 5 and value.shape[:3] == (b, 5, channels),
                    "Dense condition shape mismatch",
                )
                if resolution:
                    require(value.shape[-2:] == (64, 64), "Dense heatmap resolution mismatch")
                elif self.images is not None:
                    require(
                        value.shape[-2:] == self.images.shape[-2:],
                        "Dense condition/image size mismatch",
                    )
        # 두 표현이 함께 있으면 dense Tensor와 시점별 조건이 정확히 같아야 합니다.
        for value, attribute in [
            (self.target_masks, "target_mask"),
            (self.roi_masks, "roi_mask"),
            (self.heatmaps, "heatmap"),
        ]:
            if value is not None:
                for i, conditions in enumerate(self.view_conditions):
                    for j, v in enumerate(conditions):
                        expected = torch.as_tensor(getattr(v, attribute), device=value.device)
                        if attribute != "heatmap":
                            expected = expected[None]
                        require(
                            value[i, j].shape == expected.shape
                            and torch.allclose(
                                value[i, j].float(), expected.float(), equal_nan=True
                            ),
                            "Dense values differ from view conditions",
                        )
        return self

    def _validate_image(self, x, j):
        """Shape·라벨·좌표·출처를 검사하고 조건 위반은 예외로 알립니다."""
        require(
            x.ndim == 4 and x.shape[:2] == (len(self.products), 3), "Lazy image must be [B,3,H,W]"
        )
        require(torch.is_floating_point(x), "RGB는 [0,1] 실수 Tensor여야 합니다.")
        require(
            torch.isfinite(x).all() and x.min() >= 0 and x.max() <= 1,
            "Image must be finite RGB [0,1]",
        )
        require(
            all(v[j].target_mask.shape == tuple(x.shape[-2:]) for v in self.view_conditions),
            "Image/condition spatial shape mismatch",
        )

    def iter_views(self) -> Iterator[tuple[int, torch.Tensor, tuple[ViewDefectCondition, ...]]]:
        """Shape·라벨·좌표·출처를 검사하고 조건 위반은 예외로 알립니다."""
        for j in range(5):
            x = self.images[:, j] if self.images is not None else self.load_view(j)
            self._validate_image(x, j)
            yield j, x, tuple(v[j] for v in self.view_conditions)


@dataclass
class MultiViewGANOutput:
    """B의 제품 단위 출력입니다. 목표 마스크와 실제 변화 영역을 별도로 저장합니다."""

    synthetic_product_id: str
    source_product_id: str
    generated_images: tuple[torch.Tensor, ...]
    residual_maps: tuple[torch.Tensor, ...]
    alpha_masks: tuple[torch.Tensor, ...]
    effective_change_masks: tuple[torch.Tensor, ...]
    target_masks: tuple[torch.Tensor, ...]
    generated_bboxes: tuple[tuple[int, int, int, int] | None, ...]
    shared_condition: SharedDefectCondition
    view_conditions: tuple[ViewDefectCondition, ...]
    checkpoint_hash: (
        str  # 실제 가중치 파일의 SHA256입니다. Mock은 실제 가중치처럼 표시하지 않습니다.
    )
    generator_version: str
    generation_seed: int
    quality_status: str
    provider_mode: str
    generator_mode: str

    def validate(self, inputs: MultiViewGANInput):
        """Shape·라벨·좌표·출처를 검사하고 조건 위반은 예외로 알립니다."""
        require(len(inputs.products) == 1, "Current output envelope represents one product")
        require(
            self.source_product_id == inputs.products[0].product_id,
            "Output source product mismatch",
        )
        require(
            bool(self.synthetic_product_id) and self.synthetic_product_id != self.source_product_id,
            "Synthetic product ID required",
        )
        require(
            self.shared_condition.defect_instance_id
            == inputs.shared_conditions[0].defect_instance_id,
            "Common defect ID mismatch",
        )
        require(
            self.generator_mode in ["mock", "existing", "real"]
            and self.provider_mode == inputs.provider_mode,
            "Module provenance mismatch",
        )
        require(
            self.generator_mode == "mock" or len(self.checkpoint_hash) == 64,
            "Actual model checkpoint hash required",
        )
        require(
            self.quality_status in ["REVIEW_REQUIRED", "REJECTED", "APPROVED", "NOVEL_EVAL_ONLY"],
            "Invalid quality status",
        )
        require(
            self.generator_mode != "mock" or self.quality_status != "APPROVED",
            "Mock outputs cannot be approved GAN data",
        )
        # 공통 ID만 같고 크기/강도/클래스가 바뀌는 오류도 잡습니다.
        self.shared_condition.validate()
        expected_condition = inputs.shared_conditions[0]
        for key in [
            "category_id",
            "defect_class_id",
            "novel_defect_id",
            "generation_policy",
            "surface_region",
            "canonical_position",
            "size",
            "orientation",
            "intensity",
            "morphology_type",
            "latent_seed",
            "geometry_status",
            "condition_version",
        ]:
            require(
                getattr(self.shared_condition, key) == getattr(expected_condition, key),
                "Shared condition field mismatch: " + key,
            )
        require(
            np.array_equal(self.shared_condition.canonical_mask, expected_condition.canonical_mask),
            "Shared canonical mask mismatch",
        )
        for values in [
            self.generated_images,
            self.residual_maps,
            self.alpha_masks,
            self.effective_change_masks,
            self.target_masks,
            self.generated_bboxes,
            self.view_conditions,
        ]:
            require(len(values) == 5, "Output must retain all five ordered views")
        for j, normal, conditions in inputs.iter_views():
            fake = self.generated_images[j]
            require(
                fake.shape == normal.shape
                and torch.isfinite(fake).all()
                and fake.min() >= 0
                and fake.max() <= 1,
                "Generated image invalid",
            )
            v = conditions[0]
            require(self.view_conditions[j].view_id == VIEWS[j], "Output view order mismatch")
            target = torch.tensor(v.target_mask, device=fake.device)[None, None]
            require(torch.equal(self.target_masks[j].bool(), target), "Output target mask changed")
            require(
                self.residual_maps[j].shape == fake.shape
                and self.alpha_masks[j].shape == target.shape,
                "Residual/alpha shape mismatch",
            )
            require(
                torch.isfinite(self.residual_maps[j]).all()
                and torch.isfinite(self.alpha_masks[j]).all(),
                "Nonfinite residual/alpha",
            )
            require(
                self.alpha_masks[j].min() >= 0 and self.alpha_masks[j].max() <= 1,
                "Alpha outside 0..1",
            )
            change = (fake - normal.to(fake.device)).abs().mean(1, keepdim=True)
            require(
                self.effective_change_masks[j].shape == change.shape
                and torch.allclose(self.effective_change_masks[j], change, atol=1e-7),
                "Effective change must be measured from generated RGB",
            )
            require(
                torch.equal(
                    fake.masked_select(~target.expand_as(fake)),
                    normal.to(fake.device).masked_select(~target.expand_as(fake)),
                ),
                "Background changed outside target",
            )
            if v.visibility_status in ["NOT_VISIBLE", "UNKNOWN"]:
                require(
                    torch.equal(fake, normal.to(fake.device)),
                    "Invisible/UNKNOWN view must be preserved by conservative adapter",
                )
            yy, xx = torch.where(change[0, 0] > 1 / 255)
            expected = (
                (int(xx.min()), int(yy.min()), int(xx.max() + 1), int(yy.max() + 1))
                if len(xx)
                else None
            )
            require(
                self.generated_bboxes[j] == expected, "Generated BBox must describe actual change"
            )
        return self
