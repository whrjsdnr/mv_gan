import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from hcgan import common
from hcgan.models import Discriminator, Generator
from hcgan.quality import export_dataset, inspect, rle
from hcgan.training import restore


def test_quality_shape_roi_class_and_change():
    n = np.ones((32, 32, 3)) * 0.5
    m = np.zeros((32, 32), bool)
    m[10:14, 10:14] = 1
    f = n.copy()
    f[m] += 0.1
    q = inspect(n, f, m, np.ones_like(m), 3, {"x": 3})
    assert q["quality_status"] == "REVIEW_REQUIRED" and q["background_mae"] == 0
    assert inspect(n, n, m, np.ones_like(m), 3, {"x": 3})["quality_status"] == "REJECTED"
    assert "OUTSIDE_ROI" in inspect(n, f, m, ~m, 3, {"x": 3})["rejection_reason"]
    assert "CLASS_MAPPING" in inspect(n, f, m, np.ones_like(m), 4, {"x": 3})["rejection_reason"]
    assert inspect(n, f[:2], m, np.ones_like(m), 3, {"x": 3})["quality_status"] == "REJECTED"
    assert inspect(n, f, m, np.ones_like(m), "", {}, True)["quality_status"] == "NOVEL_EVAL_ONLY"


def test_coco_rle_roundtrip():
    m = np.zeros((8, 10), bool)
    m[2:4, 3:8] = 1
    counts = rle(m)
    values = np.repeat(np.arange(len(counts)) % 2, counts).reshape(m.shape, order="F")
    np.testing.assert_array_equal(values, m)


def test_export_mapping_and_yolo(tmp_path, monkeypatch):
    import pandas as pd
    from PIL import Image

    import hcgan.quality as q

    monkeypatch.setattr(common, "ROOT", tmp_path)
    monkeypatch.setattr(q, "ROOT", tmp_path)
    (tmp_path / "manifests").mkdir()
    (tmp_path / "artifacts/synthetic").mkdir(parents=True)
    (tmp_path / "manifests/taxonomy.json").write_text(
        json.dumps({"name_to_id": {f"c{i}": i for i in range(141)}})
    )
    m = np.zeros((32, 32), np.uint8)
    m[4:8, 2:10] = 255
    Image.fromarray(m).save(tmp_path / "mask.png")
    Image.fromarray(np.zeros((32, 32, 3), np.uint8)).save(tmp_path / "image.png")
    row = {
        "quality_status": "REVIEW_REQUIRED",
        "is_novel_defect": False,
        "bbox": "[2,4,10,8]",
        "existing_class_id": 87,
        "image_path": "image.png",
        "mask_path": "mask.png",
        "width": 32,
        "height": 32,
    }
    pd.DataFrame([row]).to_csv(tmp_path / "artifacts/synthetic/synthetic_manifest.csv", index=False)
    assert export_dataset("coco")["images"] == 0
    assert export_dataset("coco", include_review=True)["images"] == 1
    data = json.loads((tmp_path / "artifacts/synthetic/synthetic_annotations.json").read_text())
    assert data["annotations"][0]["category_id"] == 87
    assert data["annotations"][0]["bbox"] == [2, 4, 8, 4]
    assert len(data["categories"]) == 141
    export_dataset("yolo", include_review=True)
    assert (
        tmp_path / "artifacts/synthetic/yolo/labels/image.txt"
    ).read_text() == "87 0.1875 0.1875 0.25 0.125\n"


def test_checkpoint_rng_resume_and_hash_guard(tmp_path, monkeypatch):
    import hcgan.training as t

    g = Generator(base=8, max_channels=32)
    d = Discriminator(base=8, max_channels=32)
    config = {"steps": 2}
    monkeypatch.setattr(
        t,
        "provenance",
        lambda c: {"config_hash": str(c), "manifest_hash": "m", "taxonomy_hash": "t"},
    )
    rng = torch.get_rng_state()
    ck = {
        "generator": g.state_dict(),
        "discriminator": d.state_dict(),
        "provenance": t.provenance(config),
        "rng_python": __import__("random").getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch": rng,
        "rng_cuda": [],
    }
    cp = tmp_path / "model.pt"
    torch.save(ck, cp)
    expected = torch.randn(5)
    torch.randn(5)
    restore(cp, g, d, config=config)
    torch.testing.assert_close(torch.randn(5), expected)
    with pytest.raises(ValueError, match="changed"):
        restore(cp, g, d, config={"steps": 3})


def test_output_write_protection():
    with pytest.raises(ValueError):
        common.output("/home/geonug/MV/forbidden")
    with pytest.raises(ValueError):
        common.output(".git/forbidden")


def test_cli_help_and_bad_source():
    from hcgan.cli import parser

    cli = parser()
    for name in cli._subparsers._group_actions[0].choices:
        with pytest.raises(SystemExit) as e:
            cli.parse_args([name, "--help"])
        assert e.value.code == 0
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from hcgan.cli import main; raise SystemExit(main())",
            "audit-data",
            "--data-root",
            "/not-existing",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2 and "Dataset root missing" in result.stderr


def test_memory_guard_and_missing_checkpoint(monkeypatch):
    monkeypatch.setattr(common, "resources", lambda: {"rss_mb": 4000, "available_mb": 1000})
    with pytest.raises(MemoryError, match="budget"):
        common.guard()
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from hcgan.cli import main; raise SystemExit(main())",
            "generate",
            "--checkpoint",
            "/missing/checkpoint.pt",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2 and "Trained checkpoint missing" in result.stderr
