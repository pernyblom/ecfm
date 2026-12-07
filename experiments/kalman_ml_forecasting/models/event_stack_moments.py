"""Low-capacity motion features for a causal event stack."""

import torch
from torch import nn

from experiments.object_detection.models.backbones import EncoderOutput


class EventStackMomentsEncoder(nn.Module):
    """Pool temporal slices over two spatial scales around the anchor."""

    def __init__(self, in_channels: int, out_dim: int):
        super().__init__()
        self.proj = nn.Linear(in_channels * 14, out_dim)

    def forward(self, stack: torch.Tensor) -> EncoderOutput:
        height, width = stack.shape[-2:]
        x = torch.linspace(-1, 1, width, device=stack.device, dtype=stack.dtype)
        y = torch.linspace(-1, 1, height, device=stack.device, dtype=stack.dtype)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        xx, yy = xx.reshape(-1), yy.reshape(-1)
        radius_squared = xx.square() + yy.square()
        sigma = stack.new_tensor([.26, .63])
        masks = torch.exp(-.5 * radius_squared[None] / sigma[:, None].square())
        intensity = stack.clamp(min=0).flatten(2)
        sample_peak = intensity.amax(dim=(1, 2), keepdim=True).clamp(min=1e-6)
        intensity = torch.log1p(9 * intensity / sample_peak)
        weights = intensity[:, :, None, :] * masks
        mass = weights.sum(dim=-1).clamp(min=1e-6)
        x_mean = (weights * xx).sum(dim=-1) / mass
        y_mean = (weights * yy).sum(dim=-1) / mass
        xx_mean = (weights * xx.square()).sum(dim=-1) / mass
        yy_mean = (weights * yy.square()).sum(dim=-1) / mass
        xy_mean = (weights * xx * yy).sum(dim=-1) / mass
        coverage = ((intensity[:, :, None, :] > 0) * masks).sum(dim=-1) / masks.sum(dim=-1)
        features = torch.stack((x_mean, y_mean, xx_mean - x_mean.square(), yy_mean - y_mean.square(),
                                xy_mean - x_mean * y_mean, mass / masks.sum(dim=-1), coverage), dim=-1)
        return EncoderOutput(fmap=stack, pooled=self.proj(features.flatten(1)))


class EventStackPositionEncoder(nn.Module):
    """Estimate one target location per temporal slice using local evidence."""

    def __init__(self, in_channels: int):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Conv2d(in_channels, 24, 5, padding=2),
            nn.SiLU(),
            nn.Conv2d(24, 24, 5, padding=2),
            nn.SiLU(),
            nn.Conv2d(24, in_channels, 3, padding=1),
        )

    def forward(self, stack: torch.Tensor) -> EncoderOutput:
        intensity = torch.nn.functional.avg_pool2d(stack.clamp(min=0), kernel_size=2)
        peak = intensity.amax(dim=(1, 2, 3), keepdim=True)
        intensity = torch.log1p(9 * intensity / peak.clamp(min=1e-6))
        height, width = intensity.shape[-2:]
        x = torch.linspace(-1, 1, width, device=stack.device, dtype=stack.dtype)
        y = torch.linspace(-1, 1, height, device=stack.device, dtype=stack.dtype)
        yy, xx = torch.meshgrid(y, x, indexing="ij")
        prior = -.5 * (xx.square() + yy.square()) / .7**2
        logits = self.attention(intensity) + torch.log(intensity + .003) + prior
        weights = logits.flatten(2).softmax(dim=-1)
        positions = torch.stack((weights @ xx.flatten(), weights @ yy.flatten()), dim=-1)
        return EncoderOutput(fmap=stack, pooled=positions.flatten(1) * (peak.reshape(-1, 1) > 0))
