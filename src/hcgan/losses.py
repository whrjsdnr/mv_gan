"""Unpaired losses; no defective image used as a pixel reconstruction target."""

import torch
from torch.nn import functional as F


def adversarial(score, real=True, kind="non_saturating", generator=False):
    if kind == "non_saturating":
        return F.softplus(-score if real else score).mean()
    if kind == "lsgan":
        return (score - float(real)).square().mean()
    if kind == "wgan_gp":
        return -score.mean() if real else score.mean()
    raise ValueError("Choose exactly one adversarial objective")


def gradient_penalty(discriminator, real, fake, mask, cls):
    eps = torch.rand(real.shape[0], 1, 1, 1, device=real.device)
    mix = (eps * real + (1 - eps) * fake.detach()).requires_grad_(True)
    score = discriminator(mix, mask, cls)
    grad = torch.autograd.grad(score.sum(), mix, create_graph=True)[0]
    return (grad.flatten(1).norm(2, dim=1) - 1).square().mean()


def background(fake, normal, mask):
    # Exactly zero under hard composition. Diagnostic only; disabled by default.
    return ((fake - normal).abs() * (1 - mask)).sum() / ((1 - mask).sum() * 3).clamp_min(1)


def location(fake, normal, mask, intensity=0.5):
    # Differentiable measured change; not a copied mask prediction.
    delta = (fake - normal).square().mean(1, keepdim=True)
    target = mask * (0.03 * intensity) ** 2
    return (delta - target).square().mean() * 10000


def boundary(fake, normal, mask):
    change = fake - normal
    ring = mask - F.max_pool2d(1 - mask, 3, 1, 1).neg().add(1)
    ring = ring.clamp_min(0)
    return (change.abs() * ring).sum() / (ring.sum() * 3).clamp_min(1)


def texture(fake, real, mask):
    def statistics(image):
        x = image * mask
        denom = mask.sum((2, 3)).clamp_min(1)
        mean = x.sum((2, 3)) / denom
        var = ((image - mean[:, :, None, None]).square() * mask).sum((2, 3)) / denom
        return mean, var

    a, b = statistics(fake), statistics(real.detach())
    return F.l1_loss(a[0], b[0]) + F.l1_loss(a[1], b[1])


def feature_matching(fake_features, real_features):
    return sum(
        F.l1_loss(a.mean((2, 3)), b.detach().mean((2, 3)))
        for a, b in zip(fake_features, real_features)
    )


def diversity(fake1, fake2, z1, z2, mask):
    difference = ((fake1 - fake2).abs() * mask).sum() / ((mask.sum() * 3).clamp_min(1))
    return -difference / (z1 - z2).abs().mean().clamp_min(0.1)
