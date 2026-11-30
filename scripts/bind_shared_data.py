"""팀원의 이미 공유된 데이터 경로를 연결합니다. 원본 데이터나 기존 state를 덮어쓰지 않습니다."""

import argparse
import json
import shutil
from pathlib import Path

from hcgan.common import ROOT, output, sha
from hcgan.data import source


def main():
    """supplemental의 상대경로 매니페스트를 새 작업 폴더에서만 연결합니다."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", required=True)
    p.add_argument("--supplement-dir", default="supplemental")
    args = p.parse_args()
    root = Path(args.data_root).expanduser().resolve()
    supp = Path(args.supplement_dir).resolve()
    if (ROOT / "manifests/state.json").exists():
        raise ValueError(
            "기존 manifests/state.json이 있습니다. 덮어쓰지 않으므로 새 작업 폴더에서 실행하세요."
        )
    template = json.loads((supp / "manifests/state.template.json").read_text())
    hashes = json.loads((supp / "SUPPLEMENT_SHA256.json").read_text())
    for name, expected in hashes.items():
        if sha(supp / name) != expected:
            raise ValueError(f"공유 파생 파일 SHA256 불일치: {name}")
    import pandas as pd

    rows = pd.read_csv(supp / "manifests/source.csv", keep_default_na=False)
    for row in rows.to_dict("records"):
        source(root, row["image_path"])
        if row["mask_path"]:
            source(root, row["mask_path"])
    # 복사는 작은 파생 파일에만 한정합니다. 원본 이미지와 가중치는 포함되지 않습니다.
    for base in ["manifests", "artifacts"]:
        for path in (supp / base).rglob("*"):
            if not path.is_file() or path.name == "state.template.json":
                continue
            dest = output(str(path.relative_to(supp)))
            if dest.exists():
                if sha(dest) != sha(path):
                    raise ValueError(f"기존 파생 결과가 달라 덮어쓰지 않습니다: {dest}")
                continue
            shutil.copyfile(path, dest)
    template["data_root"] = str(root)
    output("manifests/state.json").write_text(json.dumps(template, indent=2, ensure_ascii=False))
    print("새 작업 폴더에 DEV_ONLY 데이터 경로를 연결했습니다. 원본은 수정하지 않았습니다.")


if __name__ == "__main__":
    main()
