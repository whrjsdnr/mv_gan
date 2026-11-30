"""Configurable lightweight U-Net, spatial conditioning and conditional PatchGAN."""

import itertools

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def norm(c):
    return nn.GroupNorm(min(8, c), c)


class Block(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride, 1),
            norm(cout),
            nn.LeakyReLU(0.2),
            nn.Conv2d(cout, cout, 3, 1, 1),
            norm(cout),
            nn.LeakyReLU(0.2),
        )

    def forward(self, x):
        return self.net(x)


class ConditionEncoder(nn.Module):
    def __init__(self, latent=8, dim=32):
        super().__init__()
        self.embeddings = nn.ModuleList([nn.Embedding(n, 8) for n in [30, 5, 141, 32]])
        self.net = nn.Sequential(nn.Linear(32 + 4 + latent, dim), nn.SiLU(), nn.Linear(dim, dim))

    def forward(self, ids, continuous, z):
        return self.net(
            torch.cat(
                [*[emb(ids[:, i]) for i, emb in enumerate(self.embeddings)], continuous, z], dim=1
            )
        )


class HeatmapEncoder(nn.Module):
    def __init__(self, channels=16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(5, channels, 3, 1, 1),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.SiLU(),
        )

    def forward(self, heat):
        return self.net(heat)


class SPADE(nn.Module):
    def __init__(self, channels, condition_channels):
        super().__init__()
        self.norm = nn.GroupNorm(min(8, channels), channels, affine=False)
        self.condition = nn.Sequential(
            nn.Conv2d(condition_channels, 16, 3, 1, 1),
            nn.SiLU(),
            nn.Conv2d(16, channels * 2, 3, 1, 1),
        )

    def forward(self, x, condition):
        # Adaptive max pooling retains even one-pixel mask support when downsampling.
        condition = F.adaptive_max_pool2d(condition, x.shape[-2:])
        gamma, beta = self.condition(condition).chunk(2, dim=1)
        return (1 + gamma) * self.norm(x) + beta


class Generator(nn.Module):
    def __init__(
        self,
        base=16,
        max_channels=128,
        latent=8,
        heat_mode="none",
        spade_layers=0,
        alpha=True,
        attention=False,
        gradient_checkpointing=False,
        morphology=True,
    ):
        super().__init__()
        if heat_mode not in ["none", "concat", "encoder", "fusion", "spade"]:
            raise ValueError("Unsupported heat conditioning mode")
        self.latent = latent
        self.heat_mode = heat_mode
        self.use_alpha = alpha
        self.use_morphology = morphology
        self.gradient_checkpointing = gradient_checkpointing
        self.condition = ConditionEncoder(latent)
        self.heat = HeatmapEncoder(16) if heat_mode in ["encoder", "fusion", "spade"] else None
        extra = 5 if heat_mode == "concat" else 16 if heat_mode == "encoder" else 0
        widths = [min(base * 2**i, max_channels) for i in range(5)]
        self.encoders = nn.ModuleList(
            [Block(4 + extra, widths[0])]
            + [Block(widths[i - 1], widths[i], 2) for i in range(1, 5)]
        )
        self.condition_proj = nn.Linear(32, widths[-1])
        self.attention = (
            nn.MultiheadAttention(widths[-1], 4, batch_first=True) if attention else None
        )
        self.decoders = nn.ModuleList(
            [Block(widths[i + 1] + widths[i], widths[i]) for i in [3, 2, 1, 0]]
        )
        self.fusion = (
            nn.ModuleList([nn.Conv2d(16, widths[i], 1) for i in [3, 2, 1, 0]])
            if heat_mode == "fusion"
            else None
        )
        self.spades = nn.ModuleDict({str(i): SPADE(widths[3 - i], 6) for i in range(spade_layers)})
        self.residual_head = nn.Conv2d(base, 3, 3, 1, 1)
        self.alpha_head = nn.Conv2d(base, 1, 3, 1, 1)

    def forward(self, normal, mask, heat, ids, continuous, z):
        if normal.shape[-1] % 16 or normal.shape[-2] % 16:
            raise ValueError("Patch dimensions must be multiples of 16")
        if not self.use_morphology:
            continuous = torch.zeros_like(continuous)
        condition = self.condition(ids, continuous, z)
        encoded_heat = self.heat(heat) if self.heat is not None else None
        inputs = [normal, mask]
        if self.heat_mode == "concat":
            inputs.append(heat)
        elif self.heat_mode == "encoder":
            inputs.append(encoded_heat)
        x = torch.cat(inputs, dim=1)
        skips = []
        for enc in self.encoders:
            x = (
                checkpoint(enc, x, use_reentrant=False)
                if self.gradient_checkpointing and self.training
                else enc(x)
            )
            skips.append(x)
        x = x + self.condition_proj(condition)[:, :, None, None]
        if self.attention is not None:
            tokens = x.flatten(2).transpose(1, 2)
            x = x + self.attention(tokens, tokens, tokens, need_weights=False)[0].transpose(
                1, 2
            ).reshape_as(x)
        spatial = torch.cat([mask, heat], 1)
        for i, (dec, skip) in enumerate(zip(self.decoders, reversed(skips[:-1]))):
            x = dec(
                torch.cat(
                    [
                        F.interpolate(
                            x, size=skip.shape[-2:], mode="bilinear", align_corners=False
                        ),
                        skip,
                    ],
                    1,
                )
            )
            if self.fusion is not None:
                x = x + self.fusion[i](
                    F.interpolate(encoded_heat, size=x.shape[-2:], mode="nearest")
                )
            if str(i) in self.spades:
                x = F.silu(self.spades[str(i)](x, spatial))
        residual = torch.tanh(self.residual_head(x)) * 0.5
        alpha = torch.sigmoid(self.alpha_head(x)) if self.use_alpha else torch.ones_like(mask)
        fake = (normal + mask * alpha * residual).clamp(0, 1)
        change = (fake - normal).abs().mean(1, keepdim=True)
        return {"image": fake, "residual": residual, "alpha": alpha, "effective_change": change}


class Discriminator(nn.Module):
    """3 stride-2 k3 layers + stride-1 k3 head: receptive field 31, output ceil(H/8)."""

    receptive_field = 31

    def __init__(self, base=16, max_channels=128, spectral=False):
        super().__init__()
        self.embedding = nn.Embedding(141, 8)
        channels = [12, base, min(base * 2, max_channels), min(base * 4, max_channels)]
        blocks = []
        for cin, cout in itertools.pairwise(channels):
            conv = nn.Conv2d(cin, cout, 3, 2, 1)
            if spectral:
                conv = nn.utils.parametrizations.spectral_norm(conv)
            blocks.append(nn.Sequential(conv, nn.LeakyReLU(0.2)))
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Conv2d(channels[-1], 1, 3, 1, 1)

    def forward(self, image, mask, class_id, features=False):
        c = self.embedding(class_id)[:, :, None, None].expand(-1, -1, *image.shape[-2:])
        x = torch.cat([image, mask, c], 1)
        feats = []
        for block in self.blocks:
            x = block(x)
            feats.append(x)
        score = self.head(x)
        return (score, feats) if features else score


class GlobalDiscriminator(Discriminator):
    def forward(self, image, mask, class_id, features=False):
        result = super().forward(image, mask, class_id, features)
        if features:
            score, feats = result
            return score.mean((2, 3), keepdim=True), feats
        return result.mean((2, 3), keepdim=True)
