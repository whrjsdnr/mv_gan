"""Bounded alternating GAN optimization, provenance and exact RNG resume."""

import json
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader, WeightedRandomSampler

from . import losses
from .common import ROOT, digest, doctor, dump, guard, output, resources, setup, sha
from .data import PatchDataset
from .models import Discriminator, Generator, GlobalDiscriminator


def load_config(path):
    config = yaml.safe_load(Path(path).read_text())
    if config["steps"] <= 0 or config["max_seconds"] <= 0:
        raise ValueError("Positive step and time limits required")
    return config


def provenance(config):
    return {
        "config_hash": digest(config),
        "manifest_hash": sha(ROOT / "manifests/gan_manifest_sha256.json"),
        "taxonomy_hash": sha(ROOT / "manifests/taxonomy.json"),
        "git_commit": doctor()["git_commit"],
    }


def make_models(config, device):
    g = Generator(**config.get("model", {})).to(device)
    d = Discriminator(**config.get("discriminator", {})).to(device)
    return g, d


def finite_grad(model):
    values = [p.grad for p in model.parameters() if p.grad is not None]
    return (
        bool(values)
        and all(torch.isfinite(v).all() for v in values)
        and any(v.abs().sum() > 0 for v in values)
    )


def save_checkpoint(
    path, g, d, og, od, scaler, sg, sd, step, config, extra=None, global_d=None, global_opt=None
):
    data = {
        "generator": g.state_dict(),
        "discriminator": d.state_dict(),
        "optimizer_g": og.state_dict(),
        "optimizer_d": od.state_dict(),
        "scheduler_g": sg.state_dict(),
        "scheduler_d": sd.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": 0,
        "global_step": step,
        "config": config,
        "provenance": provenance(config),
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch": torch.get_rng_state(),
        "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "scope": PatchDataset().state["scope"],
        "extra": extra or {},
        "global_discriminator": global_d.state_dict() if global_d else None,
        "global_optimizer": global_opt.state_dict() if global_opt else None,
    }
    destination = output(path)
    temporary = destination.with_suffix(".tmp.pt")
    torch.save(data, temporary)
    temporary.replace(destination)


def restore(
    path,
    g,
    d,
    og=None,
    od=None,
    scaler=None,
    sg=None,
    sd=None,
    config=None,
    global_d=None,
    global_opt=None,
):
    # Only load locally produced trusted checkpoints; Python/NumPy RNG requires pickle.
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if config is not None:
        p = provenance(config)
        for key in ["config_hash", "manifest_hash", "taxonomy_hash"]:
            if ck["provenance"][key] != p[key]:
                raise ValueError(f"Checkpoint {key} changed; resume blocked")
    g.load_state_dict(ck["generator"])
    d.load_state_dict(ck["discriminator"])
    for obj, key in [
        (og, "optimizer_g"),
        (od, "optimizer_d"),
        (scaler, "scaler"),
        (sg, "scheduler_g"),
        (sd, "scheduler_d"),
        (global_d, "global_discriminator"),
        (global_opt, "global_optimizer"),
    ]:
        if obj is not None:
            obj.load_state_dict(ck[key])
    random.setstate(ck["rng_python"])
    np.random.set_state(ck["rng_numpy"])
    torch.set_rng_state(ck["rng_torch"])
    if ck["rng_cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(ck["rng_cuda"])
    return ck


def image_save(path, tensor):
    a = tensor.detach().cpu().clamp(0, 1).numpy()
    if a.ndim == 4:
        a = a[0]
    if a.shape[0] == 1:
        a = a[0]
    else:
        a = a.transpose(1, 2, 0)
    Image.fromarray(np.uint8(a * 255)).save(output(path))


def train(config_path, resume=None, run=None):
    c = load_config(config_path)
    setup(c.get("seed", 42), c.get("threads", 4))
    device = c.get("device", "cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA unavailable; CPU execution does not validate GPU training")
    run = run or c.get("run", "runs/tiny")
    folder = output(f"{run}/config.yaml").parent
    if (folder / "checkpoint.pt").exists() and not resume:
        raise ValueError("Run already exists; choose --run or explicitly --resume")
    output(f"{run}/config.yaml").write_text(yaml.safe_dump(c))
    guard()
    dataset = PatchDataset(c["patch_size"])
    classes = [int(x["class_id"]) for x in dataset.rows]
    counts = {k: classes.count(k) for k in set(classes)}
    sampler = WeightedRandomSampler(
        [1 / counts[x] for x in classes], len(dataset), replacement=True
    )
    loader = DataLoader(
        dataset,
        batch_size=c.get("batch_size", 1),
        sampler=sampler,
        generator=torch.Generator().manual_seed(c.get("seed", 42)),
        num_workers=0,
        pin_memory=False,
        drop_last=False,
    )
    g, d = make_models(c, device)
    gd = (
        GlobalDiscriminator(**c.get("discriminator", {})).to(device)
        if c.get("global_discriminator")
        else None
    )
    og = torch.optim.Adam(g.parameters(), lr=c.get("lr", 0.0002), betas=(0.5, 0.999))
    od = torch.optim.Adam(d.parameters(), lr=c.get("lr", 0.0002), betas=(0.5, 0.999))
    go = (
        torch.optim.Adam(gd.parameters(), lr=c.get("lr", 0.0002), betas=(0.5, 0.999))
        if gd
        else None
    )
    sg = torch.optim.lr_scheduler.LambdaLR(og, lambda _: 1.0)
    sd = torch.optim.lr_scheduler.LambdaLR(od, lambda _: 1.0)
    amp = device == "cuda" and c.get("amp", True)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    start_step = 0
    if resume:
        start_step = restore(resume, g, d, og, od, scaler, sg, sd, c, gd, go)["global_step"]
    baseline_g = {k: v.detach().clone() for k, v in g.named_parameters()}
    baseline_d = {k: v.detach().clone() for k, v in d.named_parameters()}
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    stop_requested = [False]

    def stop(signum, frame):
        stop_requested[0] = True

    previous = signal.signal(signal.SIGINT, stop)
    previous_term = signal.signal(signal.SIGTERM, stop)
    logs = []
    completed = start_step
    reason = "STEP_LIMIT"
    iterator = iter(loader)
    accumulation = c.get("accumulation", 1)
    if accumulation < 1:
        raise ValueError("accumulation must be positive")
    loss_kind = c.get("adversarial", "non_saturating")
    weights = c.get("loss_weights", {})
    last_batch = None
    try:
        for step in range(start_step, c["steps"]):
            if stop_requested[0] or time.monotonic() - started > c["max_seconds"]:
                reason = "SIGNAL" if stop_requested[0] else "TIME_LIMIT"
                break
            metrics = guard(c.get("rss_limit_mb", 3072), c.get("min_available_mb", 1536))
            tick = time.monotonic()
            og.zero_grad(set_to_none=True)
            od.zero_grad(set_to_none=True)
            if go:
                go.zero_grad(set_to_none=True)
            dtotal, gtotal = 0.0, 0.0
            sampler.generator = torch.Generator().manual_seed(c.get("seed", 42) + step)
            loader.generator.manual_seed(c.get("seed", 42) + step)
            iterator = iter(loader)
            micro_batches = []
            for micro in range(accumulation):
                try:
                    b = next(iterator)
                except StopIteration:
                    iterator = iter(loader)
                    b = next(iterator)
                b = {k: v.to(device) if torch.is_tensor(v) else v for k, v in b.items()}
                last_batch = b
                micro_batches.append(b)
                z = torch.randn(len(b["normal"]), g.latent, device=device)
                with torch.autocast(device_type=device, enabled=amp):
                    out = g(b["normal"], b["mask"], b["heat"], b["ids"], b["continuous"], z)
                    rs = d(b["real"], b["mask"], b["ids"][:, 2])
                    fs = d(out["image"].detach(), b["mask"], b["ids"][:, 2])
                    dl = losses.adversarial(rs, True, loss_kind) + losses.adversarial(
                        fs, False, loss_kind
                    )
                    if loss_kind == "wgan_gp":
                        dl = dl + 10 * losses.gradient_penalty(
                            d, b["real"], out["image"], b["mask"], b["ids"][:, 2]
                        )
                if not torch.isfinite(dl):
                    raise FloatingPointError("Nonfinite discriminator loss")
                scaler.scale(dl / accumulation).backward()
                dtotal += float(dl.detach()) / accumulation
                if gd:
                    global_loss = losses.adversarial(
                        gd(b["real"], b["mask"], b["ids"][:, 2]), True, loss_kind
                    ) + losses.adversarial(
                        gd(out["image"].detach(), b["mask"], b["ids"][:, 2]), False, loss_kind
                    )
                    scaler.scale(global_loss / accumulation).backward()
            scaler.unscale_(od)
            dg = finite_grad(d)
            if not dg:
                raise FloatingPointError("Invalid/zero discriminator gradients")
            scaler.step(od)
            if go:
                scaler.step(go)
            for model in [d] + ([gd] if gd else []):
                for p in model.parameters():
                    p.requires_grad_(False)
            # Generator sees the same accumulated batch conditions with fresh latent.
            for b in micro_batches:
                z = torch.randn(len(b["normal"]), g.latent, device=device)
                with torch.autocast(device_type=device, enabled=amp):
                    out = g(b["normal"], b["mask"], b["heat"], b["ids"], b["continuous"], z)
                    fs, ff = d(out["image"], b["mask"], b["ids"][:, 2], True)
                    gl = losses.adversarial(fs, True, loss_kind, generator=True)
                    if gd:
                        gl = gl + losses.adversarial(
                            gd(out["image"], b["mask"], b["ids"][:, 2]), True, loss_kind
                        )
                    terms = {
                        "background": losses.background(out["image"], b["normal"], b["mask"]),
                        "location": losses.location(out["image"], b["normal"], b["mask"]),
                        "boundary": losses.boundary(out["image"], b["normal"], b["mask"]),
                        "texture": losses.texture(out["image"], b["real"], b["mask"]),
                    }
                    if weights.get("feature_matching", 0):
                        _, rf = d(b["real"], b["mask"], b["ids"][:, 2], True)
                        terms["feature_matching"] = losses.feature_matching(ff, rf)
                    if weights.get("diversity", 0):
                        z2 = torch.randn_like(z)
                        other = g(b["normal"], b["mask"], b["heat"], b["ids"], b["continuous"], z2)
                        terms["diversity"] = losses.diversity(
                            out["image"], other["image"], z, z2, b["mask"]
                        )
                    gl = gl + sum(weights.get(k, 0) * v for k, v in terms.items())
                if not torch.isfinite(gl):
                    raise FloatingPointError("Nonfinite generator loss")
                scaler.scale(gl / accumulation).backward()
                gtotal += float(gl.detach()) / accumulation
            scaler.unscale_(og)
            gg = finite_grad(g)
            if not gg:
                raise FloatingPointError("Invalid/zero generator gradients")
            scaler.step(og)
            scaler.update()
            sg.step()
            sd.step()
            for model in [d] + ([gd] if gd else []):
                for p in model.parameters():
                    p.requires_grad_(True)
            if device == "cuda":
                torch.cuda.synchronize()
            elapsed = time.monotonic() - tick
            completed = step + 1
            row = dict(
                step=completed,
                loss_g=gtotal,
                loss_d=dtotal,
                step_seconds=elapsed,
                samples_per_second=len(b["normal"]) * accumulation / elapsed,
                generator_gradient_valid=gg,
                discriminator_gradient_valid=dg,
                background_mae=float(terms["background"].detach()),
                **metrics,
            )
            logs.append(row)
            with output(f"{run}/metrics.jsonl").open("a") as f:
                f.write(json.dumps(row) + "\n")
            if completed % 10 == 0:
                print(json.dumps(row), flush=True)
            if completed % c.get("checkpoint_interval", 50) == 0:
                save_checkpoint(
                    f"{run}/checkpoint_{completed:06}.pt",
                    g,
                    d,
                    og,
                    od,
                    scaler,
                    sg,
                    sd,
                    completed,
                    c,
                    global_d=gd,
                    global_opt=go,
                )
                image_save(f"{run}/preview_{completed:06}.png", out["image"])
    except (MemoryError, FloatingPointError, torch.OutOfMemoryError) as exc:
        reason = type(exc).__name__ + ": " + str(exc)
    finally:
        signal.signal(signal.SIGINT, previous)
        signal.signal(signal.SIGTERM, previous_term)
        save_checkpoint(
            f"{run}/checkpoint.pt",
            g,
            d,
            og,
            od,
            scaler,
            sg,
            sd,
            completed,
            c,
            global_d=gd,
            global_opt=go,
        )
    if last_batch is None:
        raise ValueError(f"No completed data loading: {reason}; checkpoint saved")
    g2, d2 = make_models(c, device)
    ck = restore(folder / "checkpoint.pt", g2, d2, config=c)
    g.eval()
    g2.eval()
    with torch.no_grad():
        b = last_batch
        z = torch.zeros(len(b["normal"]), g.latent, device=device)
        a = g(b["normal"], b["mask"], b["heat"], b["ids"], b["continuous"], z)
        reloaded = g2(b["normal"], b["mask"], b["heat"], b["ids"], b["continuous"], z)
        reload_error = float((a["image"] - reloaded["image"]).abs().max())
        for key, t in [
            ("normal", b["normal"]),
            ("real", b["real"]),
            ("target_mask", b["mask"]),
            ("generated", a["image"]),
            ("alpha", a["alpha"]),
            ("change", a["effective_change"] * 10),
            ("residual", a["residual"] + 0.5),
        ]:
            image_save(f"{run}/{key}.png", t)
    summary = {
        "scope": ck["scope"],
        "steps": completed,
        "eligible_patch_pairs": len(dataset),
        "excluded_patches_for_size": dataset.excluded_for_size,
        "start_step": start_step,
        "stop_reason": reason,
        "duration_seconds": time.monotonic() - started,
        "mean_step_seconds": float(np.mean([x["step_seconds"] for x in logs])) if logs else None,
        "max_rss_mb": max([x["rss_mb"] for x in logs], default=resources()["rss_mb"]),
        "generator_parameters": sum(p.numel() for p in g.parameters()),
        "discriminator_parameters": sum(p.numel() for p in d.parameters()),
        "generator_weight_delta": sum(
            float((p.detach() - baseline_g[k]).abs().sum()) for k, p in g.named_parameters()
        ),
        "discriminator_weight_delta": sum(
            float((p.detach() - baseline_d[k]).abs().sum()) for k, p in d.named_parameters()
        ),
        "reload_max_error": reload_error,
        "device": device,
        "threads": c.get("threads", 4),
        "patch_size": c["patch_size"],
        "environment": doctor(),
        "provenance": provenance(c),
        "peak_allocated_vram_mb": torch.cuda.max_memory_allocated() / 2**20
        if device == "cuda"
        else None,
        "peak_reserved_vram_mb": torch.cuda.max_memory_reserved() / 2**20
        if device == "cuda"
        else None,
        "final_losses": logs[-1] if logs else None,
        "realism": "UNVERIFIED; development-only trained generator",
    }
    dump(f"{run}/summary.json", summary)
    return summary
