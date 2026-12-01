import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from .stage1 import forward_stage1
from .stage1_review import evaluation_data, load


@torch.no_grad()
def evaluate_reconstruction(model, data):
    generator = torch.Generator().manual_seed(2026)

    squared = 0.0
    absolute = 0.0
    baseline_squared = 0.0
    elements = 0

    for i in range(len(data.products)):
        result, _, originals, masks = forward_stage1(
            model,
            data,
            i,
            "cpu",
            mask_input=True,
            generator=generator,
        )

        for pred, target, mask in zip(
            result["views"], originals, masks
        ):
            hidden = mask.expand_as(target).bool()
            visible = 1 - mask

            error = pred["recon"] - target

            # 보이는 영역의 채널별 평균을 복원 기준선으로 사용
            channel_mean = (
                (target * visible).sum(dim=(2, 3), keepdim=True)
                / visible.sum(dim=(2, 3), keepdim=True).clamp_min(1)
            )

            baseline = channel_mean.expand_as(target) - target

            squared += float(error[hidden].square().sum())
            absolute += float(error[hidden].abs().sum())
            baseline_squared += float(baseline[hidden].square().sum())
            elements += int(hidden.sum())

    assert elements > 0

    mse = squared / elements
    baseline_mse = baseline_squared / elements

    return {
        "products": len(data.products),
        "masked_rgb_elements": elements,
        "masked_mse": mse,
        "masked_mae": absolute / elements,
        "visible_mean_baseline_mse": baseline_mse,
        "relative_mse_improvement": (
            1 - mse / baseline_mse
            if baseline_mse > 0 else None
        ),
        "mask_seed": 2026,
    }


@torch.no_grad()
def evaluate_contrastive(model, data):
    projections = []
    ids = []
    categories = []
    views = []

    for i, product in enumerate(data.products):
        result, labels, _, _ = forward_stage1(
            model, data, i, "cpu"
        )

        pid = product["product_id"]

        for vector, label in zip(
            result["view_projections"], labels
        ):
            projections.append(vector.cpu())
            ids.append(pid)
            categories.append(pid.split("/")[0])
            views.append(label["row"]["view"])

    raw = torch.stack(projections)
    features = F.normalize(raw, dim=-1)
    similarity = features @ features.T

    n = len(ids)

    same_product = torch.tensor([
        [a == b for b in ids] for a in ids
    ])

    same_category = torch.tensor([
        [a == b for b in categories] for a in categories
    ])

    same_view = torch.tensor([
        [a == b for b in views] for a in views
    ])

    diagonal = torch.eye(n, dtype=torch.bool)

    positive = same_product & ~diagonal
    negative = ~same_product
    hard_negative = negative & same_category

    # 동일 시점을 제외한 다른 시점에서 동일 제품 검색
    candidates = similarity.masked_fill(
        same_view | diagonal, -float("inf")
    )

    nearest = candidates.argmax(dim=1)

    top1 = sum(
        ids[i] == ids[int(j)]
        for i, j in enumerate(nearest)
    ) / n

    def masked_mean(mask):
        if not mask.any():
            return None
        return float(similarity[mask].mean())

    pos = masked_mean(positive)
    neg = masked_mean(negative)
    hard = masked_mean(hard_negative)

    return {
        "products": len(data.products),
        "vectors": n,
        "embedding_dim": raw.shape[1],
        "same_product_cosine": pos,
        "different_product_cosine": neg,
        "same_category_negative_cosine": hard,
        "positive_negative_gap": pos - neg,
        "same_category_gap": (
            pos - hard if hard is not None else None
        ),
        "cross_view_retrieval_top1": top1,
        "normalized_feature_std_mean": float(
            features.std(dim=0, unbiased=False).mean()
        ),
        "zero_norm_vectors": int(
            (raw.norm(dim=1) < 1e-8).sum()
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--phase",
        choices=["train", "validation"],
        default="validation",
    )
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        raise FileExistsError(output)

    torch.set_num_threads(4)
    torch.manual_seed(42)

    model, ck = load(Path(args.checkpoint))
    data, _ = evaluation_data(ck, phase=args.phase)

    result = {
        "global_step": ck["global_step"],
        "evaluation_role": (
            "TRAIN_SUBSET"
            if args.phase == "train"
            else "INTERNAL_VALIDATION"
        ),
    }

    if model.recon_head is not None:
        result["reconstruction"] = evaluate_reconstruction(
            model, data
        )

    if model.contrastive is not None:
        result["contrastive"] = evaluate_contrastive(
            model, data
        )

    if len(result) == 2:
        raise ValueError("No supported auxiliary head")

    output.mkdir(parents=True, exist_ok=False)

    (output / "auxiliary_metrics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )

    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
