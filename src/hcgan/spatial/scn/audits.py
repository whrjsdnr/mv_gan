"""실제 RGB를 쓰는 계산 그래프/라벨 누수 검사입니다. 물리 대응 정확도를 계산하지 않습니다."""

import copy

import torch

from hcgan.common import setup

from .data import SpatialDataset
from .model import MVSCN


def joint_gradient_audit(prepared):
    """한 제품만 임시 보관해 sequential/dense 및 detach의 Gradient 차이를 비교합니다."""
    setup(42, 4)
    data = SpatialDataset(prepared)
    frames = list(data.iter_views(0))
    prototype = MVSCN(base=8, max_channels=32, fusion="gated", decoder_mode="probe")
    reports = {}
    reference = None
    gradients = {}
    for execution, detach in [("sequential", False), ("dense", False), ("sequential", True)]:
        model = copy.deepcopy(prototype)
        images = [f["image"].clone().requires_grad_(True) for f in frames]
        inputs = [{"image": x, "roi": f["roi"], "heat": f["heat"]} for x, f in zip(images, frames)]
        out = model(
            iter(inputs),
            torch.tensor([data.products[0]["category_id"]]),
            execution=execution,
            detach_common=detach,
        )
        objective = out["views"][0]["mask_logits"].mean()
        values = torch.autograd.grad(
            objective, [model.image_encoder.stem[0].weight, *images], allow_unused=True
        )
        key = execution + ("_detached" if detach else "_joint")
        weights = values[0].detach()
        gradients[key] = weights
        logits = out["views"][0]["mask_logits"].detach()
        if reference is None:
            reference = logits
        reports[key] = {
            "first_view_logit_max_difference": float((logits - reference).abs().max()),
            "input_gradient_l1": [
                float(v.abs().sum()) if v is not None else 0.0 for v in values[1:]
            ],
        }
    reports["sequential_dense_weight_gradient_max_difference"] = float(
        (gradients["sequential_joint"] - gradients["dense_joint"]).abs().max()
    )
    reports["joint_detached_weight_gradient_max_difference"] = float(
        (gradients["sequential_joint"] - gradients["sequential_detached"]).abs().max()
    )
    reports["task"] = "COMPUTATIONAL_GRAPH_AUDIT_REAL_448_RGB_NOT_GEOMETRIC_ACCURACY"
    reports["optimizer_steps"] = 0
    return reports
