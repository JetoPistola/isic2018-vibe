import torch

from isic2018.metrics.segmentation import DiceMetric, IoUMetric, ISICScore


def _logits(binary: torch.Tensor) -> torch.Tensor:
    """Map a 0/1 tensor to large +/- logits so the 0.5 prob threshold reproduces it."""
    return binary.float() * 20.0 - 10.0


def _pred_target(pred: torch.Tensor, target: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _logits(pred).reshape(1, 1, *pred.shape), target.float().reshape(1, 1, *target.shape)


def test_iou_simple_overlap() -> None:
    target = torch.zeros(10, 10)
    target[:] = 1.0
    pred = torch.zeros(10, 10)
    pred.reshape(-1)[:65] = 1.0  # 65/100 overlap, no false positives -> IoU 0.65
    logits, tgt = _pred_target(pred, target)
    metric = IoUMetric()
    metric.update(logits, tgt)
    assert torch.isclose(metric.compute(), torch.tensor(0.65), atol=1e-4)


def test_dice_simple_overlap() -> None:
    target = torch.ones(10, 10)
    pred = torch.zeros(10, 10)
    pred.reshape(-1)[:65] = 1.0
    logits, tgt = _pred_target(pred, target)
    metric = DiceMetric()
    metric.update(logits, tgt)
    # Dice = 2*65 / (65 + 100) = 0.78787...
    assert torch.isclose(metric.compute(), torch.tensor(2 * 65 / 165), atol=1e-4)


def test_empty_vs_empty_is_perfect() -> None:
    pred = torch.zeros(8, 8)
    target = torch.zeros(8, 8)
    logits, tgt = _pred_target(pred, target)
    for metric in (IoUMetric(), DiceMetric(), ISICScore()):
        metric.update(logits, tgt)
        assert torch.isclose(metric.compute(), torch.tensor(1.0), atol=1e-6)


def test_isic_score_threshold_boundary() -> None:
    target = torch.ones(10, 10)
    # Image A: IoU exactly 0.65 -> counted as 0.65.
    pred_a = torch.zeros(10, 10)
    pred_a.reshape(-1)[:65] = 1.0
    # Image B: IoU 0.64 -> below 0.65 threshold -> 0.0.
    pred_b = torch.zeros(10, 10)
    pred_b.reshape(-1)[:64] = 1.0

    logits = torch.stack([_logits(pred_a), _logits(pred_b)]).reshape(2, 1, 10, 10)
    targets = torch.stack([target, target]).reshape(2, 1, 10, 10)

    metric = ISICScore()
    metric.update(logits, targets)
    # mean(0.65, 0.0) = 0.325
    assert torch.isclose(metric.compute(), torch.tensor(0.325), atol=1e-4)


def test_isic_score_perfect_prediction() -> None:
    target = torch.ones(6, 6)
    logits, tgt = _pred_target(target, target)
    metric = ISICScore()
    metric.update(logits, tgt)
    assert torch.isclose(metric.compute(), torch.tensor(1.0), atol=1e-6)


def test_accumulates_across_batches() -> None:
    target = torch.ones(10, 10)
    pred_full = torch.ones(10, 10)
    pred_half = torch.zeros(10, 10)
    pred_half.reshape(-1)[:50] = 1.0

    metric = IoUMetric()
    metric.update(*_pred_target(pred_full, target))  # IoU 1.0
    metric.update(*_pred_target(pred_half, target))  # IoU 0.5
    assert torch.isclose(metric.compute(), torch.tensor(0.75), atol=1e-4)
