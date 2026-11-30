"""실제 Fixture 이미지·마스크만으로 3품목×5시점의 개발용 GT 히트맵을 만듭니다."""

import numpy as np
import pandas as pd

from hcgan.common import ROOT, dump, output, sha
from hcgan.data import source
from hcgan.geometry import decode_mask, read, roi_candidate
from hcgan.spatial import accumulate


def build_fixture_heatmaps(data_root):
    """가상 픽셀/확률은 만들지 않습니다. 마스크 누락은 UNKNOWN으로 누적합니다."""
    views = pd.read_csv(ROOT / "tests/fixtures/multiview/fixture_views.csv", keep_default_na=False)
    records = []
    for (category, view), g in views.groupby(["category", "view_id"]):

        def observations(group=g):
            for r in group.to_dict("records"):
                image = read(source(data_root, r["image_path"]))
                roi = roi_candidate(image)
                mask = None
                if r["mask_path"]:
                    mask = decode_mask(read(source(data_root, r["mask_path"]), True))
                elif r["annotation_status"] == "KNOWN_NORMAL":
                    mask = np.zeros(roi.shape, bool)
                yield mask, roi

        maps = accumulate(observations())
        path = output(f"artifacts/team/fixture_heatmaps/{category}/{view}.npz")
        np.savez_compressed(path, **maps)
        records.append(
            {
                "category": category,
                "view": view,
                "source_products": len(g),
                "scope": "DEV_ONLY_REAL_MASKS",
                "path": str(path.relative_to(ROOT)),
                "sha256": sha(path),
            }
        )
    dump(
        "artifacts/team/fixture_heatmaps/manifest.json",
        {
            "groups": records,
            "fixture_sha256": sha(ROOT / "tests/fixtures/multiview/fixture_views.csv"),
            "note": "기존 Train의 실제 Fixture 부분집합이며 최종30K/150개 히트맵이 아닙니다.",
        },
    )
    return {"groups": len(records), "scope": "DEV_ONLY_REAL_MASKS"}
