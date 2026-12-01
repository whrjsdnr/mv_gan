import torch

from hcgan.spatial.scn.stage1 import (
    ContrastiveQueue,
    contrastive_loss,
    stage1_losses,
)


def test_same_product_excluded_from_negatives():
    queue = ContrastiveQueue(size=4)

    queue.push(torch.tensor([1.0, 0.0]), product_id="A")
    queue.push(torch.tensor([0.0, 1.0]), product_id="B")
    queue.push(torch.tensor([0.5, 0.5]), product_id="A")

    negatives = queue.negatives("cpu", product_id="A")

    assert negatives.shape == (1, 2)
    assert torch.equal(negatives[0], torch.tensor([0.0, 1.0]))


def test_no_negative_returns_zero():
    queue = ContrastiveQueue(size=4)
    queue.push(torch.rand(8), product_id="A")

    projections = [
        torch.rand(8, requires_grad=True)
        for _ in range(5)
    ]

    loss = contrastive_loss(
        projections, queue, product_id="A"
    )

    assert loss.item() == 0.0
    loss.backward()

    assert all(p.grad is not None for p in projections)


def test_different_product_gradient():
    torch.manual_seed(42)

    queue = ContrastiveQueue(size=4)
    queue.push(torch.rand(8), product_id="B")

    projections = [
        torch.rand(8, requires_grad=True)
        for _ in range(5)
    ]

    loss = contrastive_loss(
        projections, queue, product_id="A"
    )

    assert torch.isfinite(loss)
    assert loss.item() > 0

    loss.backward()

    assert all(torch.isfinite(p.grad).all() for p in projections)
    assert sum(p.grad.abs().sum().item() for p in projections) > 0


def test_queue_fifo_capacity():
    queue = ContrastiveQueue(size=2)

    for i in range(3):
        queue.push(torch.tensor([float(i)]), product_id=str(i))

    negatives = queue.negatives("cpu")

    assert negatives.shape == (2, 1)
    assert negatives.flatten().tolist() == [1.0, 2.0]


def test_queue_detached_storage():
    queue = ContrastiveQueue(size=4)
    vector = torch.rand(8, requires_grad=True)

    queue.push(vector, product_id="A")

    stored = queue.negatives("cpu")

    assert not stored.requires_grad
    assert stored.grad_fn is None


def test_reconstruction_channel_normalization():
    for channels in (1, 3):
        pred = torch.ones(
            1, channels, 8, 8, requires_grad=True
        )

        result = {
            "views": [{
                "mask_logits": torch.zeros(1, 1, 8, 8),
                "recon": pred,
            }]
        }

        labels = [{
            "mask": torch.zeros(1, 1, 8, 8),
            "mask_valid": True,
        }]

        hidden = torch.zeros(1, 1, 8, 8)
        hidden[:, :, :4, :4] = 1

        loss, terms = stage1_losses(
            result,
            labels,
            {"mask": 0.0, "recon": 1.0},
            loss_options={"preset": "balanced_bce_dice"},
            recon_target=[torch.zeros_like(pred)],
            recon_mask=[hidden],
        )

        assert torch.isclose(terms["recon"], torch.tensor(1.0))

        loss.backward()

        assert torch.isfinite(pred.grad).all()
        assert pred.grad[:, :, :4, :4].abs().sum() > 0
        assert pred.grad[:, :, 4:, :].abs().sum() == 0
        assert pred.grad[:, :, :, 4:].abs().sum() == 0
