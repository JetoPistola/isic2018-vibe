from functools import partial

import torch
from lightning.pytorch import Trainer
from torch import nn
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

from isic2018.losses.combined import BCEDiceLoss
from isic2018.models.lit_module import LitSegmentation


class _RandomSegmentationDataset(Dataset[dict[str, torch.Tensor]]):
    """Tiny in-test dataset yielding the {"image": [C,H,W], "mask": [1,H,W]} contract.

    The finite-loss check only needs well-formed batches through Trainer.fit, not realistic
    imagery, so images are random and masks are random binary tensors.
    """

    def __init__(self, length: int, image_size: int) -> None:
        self.length = length
        self.image_size = image_size

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        generator = torch.Generator().manual_seed(index)
        image = torch.rand(3, self.image_size, self.image_size, generator=generator)
        mask = (torch.rand(1, self.image_size, self.image_size, generator=generator) > 0.5).float()
        return {"image": image, "mask": mask}


class TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 1, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


def _module(scheduler: object = None) -> LitSegmentation:
    return LitSegmentation(
        model=TinyModel(),
        loss=BCEDiceLoss(),
        optimizer=partial(AdamW, lr=1e-3),
        scheduler=scheduler,  # type: ignore[arg-type]
    )


def test_forward_shape() -> None:
    module = _module()
    out = module(torch.randn(2, 3, 16, 16))
    assert out.shape == (2, 1, 16, 16)


def test_configure_optimizers_without_scheduler() -> None:
    result = _module().configure_optimizers()
    assert isinstance(result, Optimizer)


def test_configure_optimizers_with_scheduler() -> None:
    module = _module(scheduler=partial(CosineAnnealingLR, T_max=5))
    result = module.configure_optimizers()
    assert isinstance(result, dict)
    assert "optimizer" in result
    assert "lr_scheduler" in result


def test_steps_produce_finite_loss() -> None:
    module = _module()
    dataset = _RandomSegmentationDataset(length=4, image_size=16)
    loader: DataLoader[dict[str, torch.Tensor]] = DataLoader(dataset, batch_size=2)
    trainer = Trainer(
        fast_dev_run=True,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(module, train_dataloaders=loader, val_dataloaders=loader)
    assert trainer.state.finished
    assert torch.isfinite(torch.tensor(float(trainer.callback_metrics["train/loss_step"])))
