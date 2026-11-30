"""명시적인 허용 목록으로 팀 공유 ZIP을 만듭니다. 데이터셋·가중치·비밀 파일은 포함하지 않습니다."""

import json
import shutil
import subprocess
import zipfile
from pathlib import Path

from hcgan.common import ROOT, sha

SHARE = ROOT / "share"
SOURCE_DIRS = ["src", "tests", "configs", "docs", "notebooks", "reports", "scripts", "environments"]


def package():
    """기존 ZIP을 덮어쓰지 않고 소스 묶음과 Git 제외 파생 자산 묶음을 생성합니다."""
    SHARE.mkdir(exist_ok=True)
    full = SHARE / "MV_HCGAN_TEAM_BUNDLE.zip"
    extra = SHARE / "MV_HCGAN_SUPPLEMENTAL.zip"
    if full.exists() or extra.exists():
        raise ValueError("기존 공유 ZIP이 있습니다. 먼저 이름을 변경하여 보존하세요.")
    stage = SHARE / "supplemental"
    stage.mkdir(exist_ok=False)

    def copy(path, relative):
        dest = stage / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)

    for path in (ROOT / "manifests").iterdir():
        if path.suffix in [".csv", ".json"] and path.name != "state.json":
            copy(path, Path("manifests") / path.name)
    # 개인별 절대 경로는 실행 설정으로 전달하며 템플릿에는 넣지 않습니다.
    state = json.loads((ROOT / "manifests/state.json").read_text())
    for key in ["data_root", "metadata", "taxonomy_source"]:
        state.pop(key, None)
    (stage / "manifests/state.template.json").write_text(
        json.dumps(state, indent=2, ensure_ascii=False)
    )
    # 공유하는 배열은 실제 GT 분석 파생물만 선택합니다. 가상/합성 RGB 예시는 넣지 않습니다.
    for base in ["artifacts/heatmaps", "artifacts/team/fixture_heatmaps"]:
        for path in (ROOT / base).rglob("*"):
            if path.is_file() and path.suffix in [".npz", ".json", ".png", ".csv"]:
                copy(path, path.relative_to(ROOT))
    path = ROOT / "artifacts/team/spatial_conditions.json"
    if path.exists():
        copy(path, path.relative_to(ROOT))
    # 원본 기존 히트맵은 크기와 해시·재구축 정보를 제공하고 전체 배열을 복사하지 않습니다.
    assets = []
    base = Path.home() / "MV/outputs/windows_preserved_20261111_v1"
    for name in [
        "occupancy_known.npy",
        "occupancy_positive.npy",
        "presence_count.npy",
        "observation_count.npy",
    ]:
        path = base / name
        if path.exists():
            assets.append(
                {
                    "path": str(path),
                    "bytes": path.stat().st_size,
                    "sha256": sha(path),
                    "included": False,
                    "rebuild": "기존 MV mv_analysis/presence_heatmaps.py와 preserved metadata 사용. 신규 DEV_ONLY는 hcgan build-heatmaps.",
                }
            )
    (stage / "EXTERNAL_ASSETS.json").write_text(json.dumps(assets, indent=2, ensure_ascii=False))
    files = {str(p.relative_to(stage)): sha(p) for p in stage.rglob("*") if p.is_file()}
    (stage / "SUPPLEMENT_SHA256.json").write_text(json.dumps(files, indent=2))
    code = [ROOT / "manifests/README.md", ROOT / "manifests/taxonomy.json"]
    for base in SOURCE_DIRS:
        code += [
            p
            for p in (ROOT / base).rglob("*")
            if p.is_file()
            and "__pycache__" not in p.parts
            and p.suffix not in [".pyc", ".pt", ".pth"]
        ]
    code += [
        p
        for p in ROOT.iterdir()
        if p.is_file() and (p.suffix in [".md", ".toml", ".lock"] or p.name == ".gitignore")
    ]
    branches = {
        name: subprocess.check_output(["git", "rev-parse", name], cwd=ROOT, text=True).strip()
        for name in ["main", "develop", "feature/multiview-spatial", "feature/multiview-generative"]
    }
    if len(set(branches.values())) != 1:
        raise ValueError("공통 기준 커밋이 일치하지 않습니다.")
    (SHARE / "BRANCH_STATE.json").write_text(json.dumps(branches, indent=2))
    with zipfile.ZipFile(extra, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in stage.rglob("*"):
            if path.is_file():
                z.write(path, str(path.relative_to(SHARE)))
    with zipfile.ZipFile(full, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in code:
            z.write(path, str(path.relative_to(ROOT)))
        for path in stage.rglob("*"):
            if path.is_file():
                z.write(path, str(path.relative_to(SHARE)))
        z.write(SHARE / "BRANCH_STATE.json", "BRANCH_STATE.json")
        bundle = SHARE / "MV_HCGAN_LOCAL_HISTORY.bundle"
        if bundle.exists():
            z.write(bundle, bundle.name)
    result = {}
    for path in [full, extra]:
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            if any(
                any(
                    part in name.split("/")
                    for part in [".git", ".venv", ".uv-cache", "__pycache__", "dataset"]
                )
                or name.endswith((".pt", ".pth", ".env"))
                for name in names
            ):
                raise ValueError("공유 금지 경로가 ZIP에 포함되었습니다.")
            if len(names) != len(set(names)):
                raise ValueError("중복 ZIP 경로입니다.")
        result[path.name] = {"bytes": path.stat().st_size, "sha256": sha(path), "files": len(names)}
    (SHARE / "PACKAGE_SUMMARY.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    package()
