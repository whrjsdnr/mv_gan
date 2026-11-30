"""Small reproducibility, safe path and resource primitives."""

import hashlib
import json
import os
import platform
import random
import subprocess
from pathlib import Path

import cv2
import numpy as np
import psutil
import torch

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))


def output(path):
    p = (ROOT / path).resolve()
    if not p.is_relative_to(ROOT) or any(
        x in p.parts for x in (".git", ".agents", ".aws", ".codex")
    ):
        raise ValueError("Output must remain inside the HCGAN workspace")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def dump(path, data):
    output(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def setup(seed=42, threads=4):
    for key, value in {
        "OMP_NUM_THREADS": threads,
        "MKL_NUM_THREADS": threads,
        "OPENBLAS_NUM_THREADS": 1,
        "NUMEXPR_NUM_THREADS": 1,
    }.items():
        os.environ[key] = str(value)
    torch.set_num_threads(threads)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resources():
    p = psutil.Process()
    rss = p.memory_info().rss + sum(
        c.memory_info().rss for c in p.children(recursive=True) if c.is_running()
    )
    return {
        "rss_mb": rss / 2**20,
        "available_mb": psutil.virtual_memory().available / 2**20,
        "swap_mb": psutil.swap_memory().used / 2**20,
        "cpu_percent": psutil.cpu_percent(),
    }


def guard(rss_mb=3072, available_mb=1536):
    r = resources()
    if r["rss_mb"] > rss_mb or r["available_mb"] < available_mb:
        raise MemoryError(f"Resource budget reached: {r}")
    return r


def doctor():
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except subprocess.CalledProcessError:
        commit = "UNCOMMITTED"
    return dict(
        os=platform.platform(),
        python=platform.python_version(),
        cpu=platform.processor(),
        logical_cpus=psutil.cpu_count(),
        physical_cpus=psutil.cpu_count(logical=False),
        ram_mb=psutil.virtual_memory().total / 2**20,
        disk_free_gb=psutil.disk_usage(ROOT).free / 2**30,
        torch=torch.__version__,
        cuda_available=torch.cuda.is_available(),
        torch_cuda_build=torch.version.cuda,
        git_commit=commit,
        **resources(),
    )


# 기존 단일 시점 로직을 보존하면서 common 하위 폴더 import만 지원합니다.
__path__ = [str(Path(__file__).with_suffix(""))]
