"""실제 추출 특징과 학습 로그로 그림/CSV를 다시 만듭니다. 가상 군집이나 곡선을 만들지 않습니다."""

import argparse


def main():
    """입력은 읽기만 하고 모든 그림은 새 출력 폴더에 저장합니다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-root", default="artifacts/spatial/scn/p6_anti_collapse_v1")
    parser.add_argument("--runs-root", default="runs/spatial/p6_anti_collapse_v1")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    import os
    from pathlib import Path

    os.environ.setdefault(
        "MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / ".cache/matplotlib")
    )
    import csv
    import json
    from pathlib import Path

    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = Path(args.features_root)
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    runs = Path(args.runs_root)
    records = []
    for folder in root.iterdir():
        if not (folder / "metrics.json").exists():
            continue
        d = json.loads((folder / "metrics.json").read_text())
        for location, m in d["metrics"].items():
            records.append(
                {
                    "audit": folder.name,
                    "step": d["step"],
                    "location": location,
                    **{k: v for k, v in m.items() if not isinstance(v, list)},
                }
            )
    with (out / "feature_metrics.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    # 벡터 길이 분포도 실제 feature에서 계산합니다. 평균 하나로 norm 증가를 숨기지 않습니다.
    norm_rows = []
    for folder in root.iterdir():
        path = folder / "pooled_features.npz"
        if not path.exists():
            continue
        with np.load(path) as bank:
            for key in bank.files:
                if key in ("ids", "categories", "views"):
                    continue
                norms = np.linalg.norm(bank[key].astype(np.float64), axis=1)
                values = np.percentile(norms, [0, 5, 25, 50, 75, 95, 100])
                norm_rows.append(
                    {
                        "audit": folder.name,
                        "location": key,
                        "std": float(norms.std()),
                        **{f"p{q}": float(v) for q, v in zip([0, 5, 25, 50, 75, 95, 100], values)},
                    }
                )
    with (out / "feature_norm_distribution.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(norm_rows[0]))
        writer.writeheader()
        writer.writerows(norm_rows)
    # gallery를 고정하고 제품 단위 query 묶음만 복원추출합니다. 독립 Test CI가 아닙니다.
    intervals = {}
    rng = np.random.default_rng(42)
    for folder in root.glob("screen_fresh*_audit"):
        with np.load(folder / "pooled_features.npz") as bank:
            x = bank["projection"].astype(np.float64)
            ids = bank["ids"]
            views = bank["views"]
            categories = bank["categories"]
            x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
            similarity = x @ x.T
            for label, extra in [
                ("all", np.ones(similarity.shape, dtype=bool)),
                ("same_category", categories[:, None] == categories[None, :]),
            ]:
                allowed = (views[:, None] != views[None, :]) & extra
                indices = np.argmax(np.where(allowed, similarity, -np.inf), axis=1)
                success = ids[indices] == ids
                product_scores = np.array([success[ids == pid].mean() for pid in np.unique(ids)])
                bootstrap = product_scores[
                    rng.integers(0, len(product_scores), size=(1000, len(product_scores)))
                ].mean(1)
                intervals[folder.name + "/" + label] = {
                    "top1": float(product_scores.mean()),
                    "ci95": np.percentile(bootstrap, [2.5, 97.5]).tolist(),
                    "method": "FIXED_GALLERY_PRODUCT_QUERY_BOOTSTRAP_1000_SEED42",
                }
    (out / "retrieval_query_bootstrap.json").write_text(json.dumps(intervals, indent=2))
    rows = []
    for run in runs.glob("*"):
        if (run / "summary.json").exists():
            d = json.loads((run / "summary.json").read_text())
            rows.append(
                {
                    "run": run.name,
                    **{k: v for k, v in d.items() if k != "last"},
                    **d.get("last", {}),
                }
            )
    keys = sorted(set().union(*(r.keys() for r in rows))) if rows else ["run"]
    with (out / "experiment_comparison.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for run in runs.glob("screen*"):
        if not (run / "metrics.jsonl").exists():
            continue
        r = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]
        ax[0].plot([x["step"] for x in r], [x["contrastive"] for x in r], label=run.name)
        ax[1].plot([x["step"] for x in r], [x["normalized_std"] for x in r], label=run.name)
    for run in runs.glob("screen*"):
        values = [
            (int(p.stem.split("_")[-1]), json.loads(p.read_text()))
            for p in sorted(run.glob("validation_*.json"))
        ]
        if values:
            ax[2].plot([n for n, _ in values], [d["auprc"] for _, d in values], label=run.name)
        rep = [
            (n, d["representation"]["normalized_std"]) for n, d in values if "representation" in d
        ]
        if rep:
            ax[1].plot(
                [n for n, _ in rep],
                [v for _, v in rep],
                "o--",
                label=run.name + " validation cross-product",
            )
    for a in ax:
        a.legend()
        a.set_xlabel("optimizer step")
    ax[2].set_ylabel("Internal validation mask AP")
    ax[1].set_yscale("log")
    ax[0].set_ylabel("InfoNCE")
    ax[1].set_ylabel("within-product normalized STD (not cross-product)")
    fig.tight_layout()
    fig.savefig(out / "training_curves.png")
    plt.close(fig)
    f = np.load(root / "audit_2000/pooled_features.npz")
    x = f["projection"]
    center = x - x.mean(0)
    _u, _s, v = np.linalg.svd(center, full_matrices=False)
    xy = center @ v[:2].T
    fig, ax = plt.subplots()
    ax.scatter(xy[:, 0], xy[:, 1], c=f["views"], s=10)
    ax.set_title("P6 step2000 actual projection PCA; color=view")
    fig.savefig(out / "feature_pca.png")
    plt.close(fig)
    z = x / np.linalg.norm(x, axis=1, keepdims=True)
    sim = z @ z.T
    ids = f["ids"]
    views = f["views"]
    same = ids[:, None] == ids[None, :]
    different_view = views[:, None] != views[None, :]
    fig, ax = plt.subplots()
    ax.hist(
        sim[same & different_view],
        bins=30,
        alpha=0.5,
        density=True,
        label="same product cross view",
    )
    ax.hist(
        sim[~same & different_view],
        bins=30,
        alpha=0.5,
        density=True,
        label="different product cross view",
    )
    ax.legend()
    fig.savefig(out / "similarity_distributions.png")
    plt.close(fig)
    fig, ax = plt.subplots()
    for location in ("pooled", "grid", "projection", "decoder"):
        d = json.loads((root / "audit_2000/metrics.json").read_text())
        ax.plot(d["metrics"][location]["singular_values"], label=location)
    ax.set_yscale("log")
    ax.legend()
    fig.savefig(out / "singular_value_distribution.png")
    plt.close(fig)
    fig, ax = plt.subplots()
    for run in runs.glob("screen*"):
        if not (run / "metrics.jsonl").exists():
            continue
        r = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]
        ax.plot([x["step"] for x in r], [x["gradient_cosine"] for x in r], label=run.name)
    ax.axhline(0, color="black")
    ax.legend()
    ax.set_ylabel("mask vs auxiliary encoder gradient cosine")
    fig.savefig(out / "gradient_conflict.png")
    plt.close(fig)
    # 동일 실제 제품의 checkpoint 간 변화입니다. 과거 Queue 자체를 복원한 값은 아닙니다.
    a = np.load(root / "audit_000500/pooled_features.npz")
    b = f
    assert np.array_equal(a["ids"], b["ids"])
    drift = {}
    for key in ("pooled", "token", "projection", "decoder"):
        left = a[key]
        right = b[key]
        cos = (left * right).sum(1) / (np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1))
        drift[key] = {
            "mean_cos_500_vs_2000": float(cos.mean()),
            "mean_l2": float(np.linalg.norm(left - right, axis=1).mean()),
        }
    (out / "checkpoint_drift.json").write_text(json.dumps(drift, indent=2))
    dominance = {}
    for key in ("pooled", "token", "projection", "decoder"):
        raw = f[key].reshape(-1, 5, f[key].shape[-1])
        between = raw.mean(1).var(0).mean()
        within = raw.var(1).mean()
        correct = []
        for i in range(len(raw)):
            centroid = (raw.sum(0) - raw[i]) / (len(raw) - 1)
            q = raw[i] / np.maximum(np.linalg.norm(raw[i], axis=1, keepdims=True), 1e-12)
            c = centroid / np.maximum(np.linalg.norm(centroid, axis=1, keepdims=True), 1e-12)
            correct.extend(np.argmax(q @ c.T, axis=1) == np.arange(5))
        dominance[key] = {
            "between_product_variance": float(between),
            "within_product_view_variance": float(within),
            "loo_product_view_centroid_accuracy": float(np.mean(correct)),
            "view_random_accuracy": 0.2,
        }
    (out / "view_dominance.json").write_text(json.dumps(dominance, indent=2))


if __name__ == "__main__":
    main()
