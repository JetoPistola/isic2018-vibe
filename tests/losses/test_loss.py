import torch

from isic2018.losses.combined import BCEDiceLoss


def _sample() -> tuple[torch.Tensor, torch.Tensor]:
    target = torch.zeros(2, 1, 8, 8)
    target[:, :, 2:6, 2:6] = 1.0
    logits = torch.randn(2, 1, 8, 8)
    return logits, target


def test_returns_finite_scalar() -> None:
    logits, target = _sample()
    loss = BCEDiceLoss()(logits, target)
    assert loss.ndim == 0
    assert torch.isfinite(loss)


def test_weight_extremes_select_components() -> None:
    logits, target = _sample()
    combined = BCEDiceLoss(bce_weight=0.5, dice_weight=0.5)(logits, target)
    bce_only = BCEDiceLoss(bce_weight=1.0, dice_weight=0.0)(logits, target)
    dice_only = BCEDiceLoss(bce_weight=0.0, dice_weight=1.0)(logits, target)
    assert torch.isclose(combined, 0.5 * bce_only + 0.5 * dice_only, atol=1e-5)


def test_perfect_prediction_is_low() -> None:
    target = torch.zeros(1, 1, 8, 8)
    target[:, :, 2:6, 2:6] = 1.0
    confident_logits = target * 20.0 - 10.0
    loss = BCEDiceLoss()(confident_logits, target)
    assert loss < 0.05


def test_scalar_pos_weight_accepted() -> None:
    logits, target = _sample()
    loss = BCEDiceLoss(pos_weight=2.0)(logits, target)
    assert torch.isfinite(loss)
