"""Small unconditional image DDPM, with explicit observable hidden activations.

Images are flattened only to keep this CPU teaching example fast. This is an
epsilon-predicting MLP, not a pretrained U-Net or a latent diffusion foundation
model. All diffusion tensors use (batch, side * side) shape.
"""

import math

import numpy as np
import torch
from torch import nn


def make_shapes(n: int, side: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Pairs share size, position and brightness; only circle/square differs."""
    if n < 2 or n % 2 or side < 8:
        raise ValueError("Use an even sample count >= 2 and side >= 8.")
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:side, :side]
    images, labels = [], []
    for _ in range(n // 2):
        cx, cy = (side - 1) / 2 + rng.uniform(-1.15, 1.15, 2)
        radius = rng.uniform(side * 0.18, side * 0.27)
        brightness = rng.uniform(0.8, 1.0)
        for label in (0, 1):
            if label == 0:
                sdf = np.hypot(xx - cx, yy - cy) - radius
            else:
                # Area-matched square reduces an obvious total-intensity cue.
                half = radius * math.sqrt(math.pi) / 2
                sdf = np.maximum(np.abs(xx - cx), np.abs(yy - cy)) - half
            mask = np.clip(0.5 - sdf / 0.65, 0, 1)
            images.append((mask * brightness * 2 - 1).ravel())
            labels.append(label)
    return np.asarray(images, dtype=np.float32), np.asarray(labels, dtype=np.int64)


class Schedule:
    """Cosine VP schedule, indices 0..T-1; reverse generation goes T-1 -> 0."""

    def __init__(self, steps: int, device: str = "cpu"):
        if steps < 2:
            raise ValueError("Diffusion needs at least two steps.")
        self.steps = steps
        u = torch.linspace(0, 1, steps + 1, dtype=torch.float64)
        ab = torch.cos((u + 0.008) / 1.008 * math.pi / 2).square()
        ab = ab / ab[0]
        beta = (1 - ab[1:] / ab[:-1]).clamp(1e-5, 0.999)
        self.beta = beta.float().to(device)
        self.alpha = 1 - self.beta
        self.alpha_bar = self.alpha.cumprod(0)
        previous = torch.cat([torch.ones(1, device=device), self.alpha_bar[:-1]])
        self.posterior_variance = self.beta * (1 - previous) / (1 - self.alpha_bar)
        self.mean_x0 = self.beta * previous.sqrt() / (1 - self.alpha_bar)
        self.mean_xt = (1 - previous) * self.alpha.sqrt() / (1 - self.alpha_bar)

    def add_noise(self, clean, timestep, noise):
        ab = self.alpha_bar[timestep, None]
        return ab.sqrt() * clean + (1 - ab).sqrt() * noise


class TinyDenoiser(nn.Module):
    """Three hidden layers; return native features for probes and intervention."""

    def __init__(self, side: int = 12, width: int = 256):
        super().__init__()
        self.side = side
        self.width = width
        self.register_buffer("frequencies", torch.exp(-math.log(10000) * torch.arange(16) / 15))
        self.first = nn.Linear(side * side + 32, width)
        self.second = nn.Linear(width, width)
        self.third = nn.Linear(width, width)
        self.output = nn.Linear(width, side * side)

    def forward(self, noisy, timestep, steps: int, edit=None):
        phase = timestep[:, None].float() * (1000 / steps) * self.frequencies[None, :]
        time = torch.cat([phase.sin(), phase.cos()], dim=1)
        h1 = torch.nn.functional.silu(self.first(torch.cat([noisy, time], dim=1)))
        h2 = torch.nn.functional.silu(self.second(h1))
        if edit is not None:
            lo, hi = edit["window"]
            active = ((timestep >= lo) & (timestep <= hi))[:, None]
            direction = edit["direction"].to(noisy.device)
            h2 = h2 + active * float(edit["strength"]) * direction[None, :]
        h3 = torch.nn.functional.silu(self.third(h2))
        return self.output(h3), {"h1": h1, "h2": h2, "h3": h3}


def reverse_step(noisy, epsilon, timestep: int, schedule: Schedule, innovation):
    """DDPM posterior with a bounded clean-image estimate; no new noise at t=0."""
    ab = schedule.alpha_bar[timestep]
    clean_prediction = ((noisy - (1 - ab).sqrt() * epsilon) / ab.sqrt()).clamp(-1, 1)
    mean = schedule.mean_x0[timestep] * clean_prediction + schedule.mean_xt[timestep] * noisy
    if timestep > 0:
        mean = mean + schedule.posterior_variance[timestep].sqrt() * innovation
    return mean, clean_prediction


@torch.no_grad()
def sample(model, schedule, n: int, seed: int, start=None, start_t=None, edit=None):
    """States are saved *before* the reverse update with the stated time index.

    Seeded innovations support paired replay. For clones, identical input rows
    receive independent subsequent innovations, rather than duplicated noise.
    """
    model.eval()
    device = next(model.parameters()).device
    rng = torch.Generator(device=device).manual_seed(seed)
    if start_t is None:
        start_t = schedule.steps - 1
    if not 0 <= start_t < schedule.steps:
        raise ValueError("start_t is outside the diffusion schedule.")
    if start is None:
        noisy = torch.randn(n, model.side * model.side, generator=rng, device=device)
    else:
        noisy = start.detach().clone().to(device)
        if noisy.shape != (n, model.side * model.side):
            raise ValueError("Clone state shape does not match the requested batch.")
    states = {}
    for t in range(start_t, -1, -1):
        states[t] = noisy.detach().cpu().clone()
        times = torch.full((n,), t, dtype=torch.long, device=device)
        epsilon, _ = model(noisy, times, schedule.steps, edit=edit)
        innovation = torch.randn(noisy.shape, generator=rng, device=device)
        noisy, _ = reverse_step(noisy, epsilon, t, schedule, innovation)
    return noisy.cpu(), states
