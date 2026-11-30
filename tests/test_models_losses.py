import pytest
import torch

from hcgan import losses
from hcgan.models import SPADE, ConditionEncoder, Discriminator, Generator, GlobalDiscriminator
from hcgan.training import finite_grad


@pytest.mark.parametrize("mode", ["none", "concat", "encoder", "fusion", "spade"])
def test_generator_shape_background_and_latent(batch, mode):
    g = Generator(base=8, max_channels=32, heat_mode=mode, spade_layers=2, attention=True)
    out = g(**batch)
    assert out["image"].shape == batch["normal"].shape
    assert out["alpha"].shape == batch["mask"].shape
    outside = (1 - batch["mask"]).expand_as(out["image"]).bool()
    torch.testing.assert_close(out["image"][outside], batch["normal"][outside], rtol=0, atol=0)
    other = g(**{**batch, "z": batch["z"] + 2})
    assert (other["image"] - out["image"]).abs().sum() > 0


def test_condition_embedding(batch):
    e = ConditionEncoder()
    a = e(batch["ids"], batch["continuous"], batch["z"])
    b = e(batch["ids"] + torch.tensor([[1, 0, 0, 0]]), batch["continuous"], batch["z"])
    assert a.shape == (1, 32) and not torch.equal(a, b)


def test_spade_retains_tiny_condition():
    condition = torch.zeros(1, 6, 64, 64)
    condition[0, 0, 31, 31] = 1
    pooled = torch.nn.functional.adaptive_max_pool2d(condition, (4, 4))
    assert pooled[0, 0].sum() == 1
    s = SPADE(16, 6)
    x = torch.rand(1, 16, 4, 4)
    assert s(x, condition).shape == x.shape
    assert not torch.equal(s(x, condition), s(x, condition * 0))


def test_discriminator_shapes(batch):
    d = Discriminator(base=8, max_channels=32, spectral=True)
    assert d(batch["normal"], batch["mask"], batch["ids"][:, 2]).shape == (1, 1, 8, 8)
    assert d.receptive_field == 31
    assert GlobalDiscriminator(base=8)(
        batch["normal"], batch["mask"], batch["ids"][:, 2]
    ).shape == (1, 1, 1, 1)


@pytest.mark.parametrize("kind", ["non_saturating", "lsgan", "wgan_gp"])
def test_alternating_optimizer_gradient(batch, kind):
    g = Generator(base=8, max_channels=32, gradient_checkpointing=True)
    d = Discriminator(base=8, max_channels=32)
    og = torch.optim.Adam(g.parameters(), lr=0.001)
    od = torch.optim.Adam(d.parameters(), lr=0.001)
    gp0 = next(g.parameters()).detach().clone()
    dp0 = next(d.parameters()).detach().clone()
    out = g(**batch)
    real = torch.rand_like(batch["normal"])
    dl = losses.adversarial(
        d(real, batch["mask"], batch["ids"][:, 2]), True, kind
    ) + losses.adversarial(d(out["image"].detach(), batch["mask"], batch["ids"][:, 2]), False, kind)
    if kind == "wgan_gp":
        dl += losses.gradient_penalty(d, real, out["image"], batch["mask"], batch["ids"][:, 2])
    dl.backward()
    assert finite_grad(d)
    od.step()
    og.zero_grad()
    gl = losses.adversarial(d(out["image"], batch["mask"], batch["ids"][:, 2]), True, kind)
    gl.backward()
    assert finite_grad(g)
    og.step()
    assert not torch.equal(gp0, next(g.parameters()))
    assert not torch.equal(dp0, next(d.parameters()))


@pytest.mark.parametrize(
    "name", ["location", "boundary", "texture", "feature_matching", "diversity"]
)
def test_each_loss_has_gradient(batch, name):
    g = Generator(base=8, max_channels=32)
    a = g(**batch)["image"]
    real = torch.rand_like(a)
    if name == "feature_matching":
        d = Discriminator(base=8, max_channels=32)
        _, f = d(a, batch["mask"], batch["ids"][:, 2], True)
        _, r = d(real, batch["mask"], batch["ids"][:, 2], True)
        loss = losses.feature_matching(f, r)
    elif name == "diversity":
        b = g(**{**batch, "z": batch["z"] + 3})["image"]
        loss = losses.diversity(a, b, batch["z"], batch["z"] + 3, batch["mask"])
    elif name == "texture":
        loss = losses.texture(a, real, batch["mask"])
    else:
        loss = getattr(losses, name)(a, batch["normal"], batch["mask"])
    loss.backward()
    assert torch.isfinite(loss) and finite_grad(g)


def test_background_structurally_zero(batch):
    g = Generator(base=8, max_channels=32)
    loss = losses.background(g(**batch)["image"], batch["normal"], batch["mask"])
    assert loss == 0
    loss.backward()
    assert not finite_grad(g)
