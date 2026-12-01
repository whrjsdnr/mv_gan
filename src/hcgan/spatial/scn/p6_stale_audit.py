"""동일 checkpoint·동일 negative ID로 저장 bank와 재계산 bank를 비교합니다."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from hcgan.common import guard, setup

from .anti_collapse import Improved, variance_loss
from .stage1 import ContrastiveQueue, contrastive_loss, forward_stage1
from .stage1_review import evaluation_data


def main():
    """과거 P6에 없는 queue를 만들지 않습니다. 새 후보가 실제 저장한 bank만 읽습니다."""
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    a = p.parse_args()
    setup(42, 4)
    out = Path(a.output)
    out.mkdir(parents=True, exist_ok=False)
    ck = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
    c = ck["config"]
    model = Improved(c["model"], c["variant"], c.get("pooling", "avg"))
    model.load_state_dict(ck["model"])
    model.eval()
    data, _ = evaluation_data(ck, "train")
    mapping = {p["product_id"]: i for i, p in enumerate(data.products)}
    bank = ck["queue"]
    selected = bank[::8]
    current_pid = bank[-1][0]
    selected = [(pid, z) for pid, z in selected if pid != current_pid]
    stale = ContrastiveQueue()
    fresh = ContrastiveQueue()
    pairs = []
    with torch.no_grad():
        current, _, _, _ = forward_stage1(model, data, mapping[current_pid], "cpu")
        for pid, old in selected:
            guard(4096, 1536)
            result, _, _, _ = forward_stage1(model, data, mapping[pid], "cpu")
            now = torch.stack(result["view_projections"]).mean(0)
            stale.push(old, pid)
            fresh.push(now, pid)
            pairs.append(
                {
                    "product_id": pid,
                    "past_current_cosine": float(F.cosine_similarity(old[None], now[None])),
                    "old_norm": float(old.norm()),
                    "current_norm": float(now.norm()),
                }
            )
        ls = contrastive_loss(current["view_projections"], stale, product_id=current_pid)
        lf = contrastive_loss(current["view_projections"], fresh, product_id=current_pid)
    current_z = torch.stack(current["view_projections"])
    ids = [current_pid] * 5 + [pid for pid, _ in selected]
    old_z = torch.cat([current_z, torch.stack([t for _, t in stale.bank])])
    fresh_z = torch.cat([current_z, torch.stack([t for _, t in fresh.bank])])
    record = {
        "checkpoint": a.checkpoint,
        "negative_ids_identical": True,
        "variance_with_stale": float(variance_loss(old_z, ids)),
        "variance_with_recomputed": float(variance_loss(fresh_z, ids)),
        "negative_count": len(selected),
        "stale_loss": float(ls),
        "fresh_recomputed_loss": float(lf),
        "fresh_minus_stale": float(lf - ls),
        "pairs": pairs,
        "meaning": "FIXED_MODEL_COUNTERFACTUAL_BANK_REPLACEMENT_NOT_RETRAINING",
    }
    (out / "stale_comparison.json").write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
