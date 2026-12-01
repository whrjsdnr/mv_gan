"""기존 P6에서 실제 제품 2개의 현재 표현을 이용해 gradient 충돌을 진단합니다."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from hcgan.common import setup

from .stage1 import ContrastiveQueue, contrastive_loss, forward_stage1, stage1_losses
from .stage1_review import evaluation_data, load


def main():
    """과거 queue를 추측하지 않고 현재 모델로 계산한 negative만 명시적으로 사용합니다."""
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    setup(42, 4)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    model, ck = load(Path(a.checkpoint))
    data, _ = evaluation_data(ck, "train")
    model.train()
    with torch.no_grad():
        other, _, _, _ = forward_stage1(model, data, 1, "cpu")
    queue = ContrastiveQueue()
    queue.push(torch.stack(other["view_projections"]).mean(0), data.products[1]["product_id"])
    result, labels, _, _ = forward_stage1(model, data, 0, "cpu")
    mask, _ = stage1_losses(result, labels, {"mask": 1}, ck["config"]["loss_options"])
    contrast = contrastive_loss(
        result["view_projections"], queue, product_id=data.products[0]["product_id"]
    )
    params = list(model.image_encoder.named_parameters())
    g1 = torch.autograd.grad(mask, [p for _, p in params], retain_graph=True, allow_unused=True)
    g2 = torch.autograd.grad(contrast, [p for _, p in params], retain_graph=True, allow_unused=True)
    combined = torch.autograd.grad(mask + 0.1 * contrast, [p for _, p in params], allow_unused=True)
    error = max(
        float(
            (
                (torch.zeros_like(p) if actual is None else actual)
                - (torch.zeros_like(p) if m is None else m)
                - 0.1 * (torch.zeros_like(p) if c is None else c)
            )
            .abs()
            .max()
        )
        for (_, p), actual, m, c in zip(params, combined, g1, g2)
    )
    groups = {}
    for (name, p), m, c in zip(params, g1, g2):
        key = name.split(".")[0]
        ms, cs = groups.setdefault(key, ([], []))
        ms.append((torch.zeros_like(p) if m is None else m).flatten())
        cs.append((torch.zeros_like(p) if c is None else c).flatten())
    groups["all"] = (
        [x for a, _ in groups.values() for x in a],
        [x for _, a in groups.values() for x in a],
    )
    record = {}
    for k, (m, c) in groups.items():
        m = torch.cat(m)
        c = torch.cat(c)
        record[k] = {
            "mask_norm": float(m.norm()),
            "contrastive_norm_unweighted": float(c.norm()),
            "combined_norm_weight_01": float((m + 0.1 * c).norm()),
            "cosine": float(F.cosine_similarity(m[None], c[None])),
        }
    (out / "gradient.json").write_text(
        json.dumps(
            {
                "negative_source": "CURRENT_OTHER_TRAIN_PRODUCT_DETACHED_NOT_HISTORICAL_QUEUE",
                "product": data.products[0]["product_id"],
                "negative_product": data.products[1]["product_id"],
                "mask_loss": float(mask.detach()),
                "contrastive_loss": float(contrast.detach()),
                "gradients": record,
                "combined_gradient_max_error": error,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
