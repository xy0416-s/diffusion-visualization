"""Small unsupervised reconstruction baselines for the same CIFAR-10 subset."""
import copy
import json

import numpy as np
import torch
from torch import nn

from features import OUT, SEED, SIZES, dataset


class Autoencoder(nn.Module):
    def __init__(self, variational):
        super().__init__()
        self.variational = variational
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 16, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(16, 32, 4, 2, 1), nn.SiLU(),
            nn.Conv2d(32, 64, 4, 2, 1), nn.SiLU(),
            nn.Flatten(), nn.Linear(1024, 128 if variational else 64))
        self.decoder = nn.Sequential(
            nn.Linear(64, 1024), nn.Unflatten(1, (64, 4, 4)), nn.SiLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(32, 16, 4, 2, 1), nn.SiLU(),
            nn.ConvTranspose2d(16, 3, 4, 2, 1), nn.Tanh())

    def forward(self, x):
        z = self.encoder(x)
        kl = x.new_zeros(())
        if self.variational:
            mu, logvar = z.chunk(2, dim=1)
            kl = 0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum(1).mean()
            z = mu + (0.5 * logvar).exp() * torch.randn_like(mu) if self.training else mu
        return self.decoder(z), z, kl


def fit(x, name):
    torch.manual_seed(SEED)
    net = Autoencoder(name == "VAE")
    opt = torch.optim.Adam(net.parameters(), lr=0.002)
    n, v, _ = SIZES
    val = x[n:n+v]
    best = float("inf")
    history = []
    for epoch in range(1, 26):
        net.train()
        for indices in torch.randperm(n).split(128):
            batch = x[indices]
            reconstruction, _, kl = net(batch)
            loss = (reconstruction - batch).square().mean() + 0.0002 * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            mse = (net(val)[0] - val).square().mean().item()
        history.append(mse)
        if mse < best:
            best, state = mse, copy.deepcopy(net.state_dict())
        if epoch % 5 == 0:
            print(name, epoch, mse, flush=True)
    net.load_state_dict(state)
    torch.save(state, OUT / f"{name}.pt")
    with torch.no_grad():
        z = torch.cat([net(b)[1] for b in x.split(256)])
        test = x[n+v:]
        test_mse = (net(test)[0] - test).square().mean().item()
    assert torch.isfinite(z).all()
    return z.numpy(), dict(val_mse=history, best_epoch=history.index(best)+1, test_mse=test_mse)


if __name__ == "__main__":
    torch.set_num_threads(3)
    x, _, ids = dataset()
    for name in ("AE", "VAE"):
        z, stats = fit(x, name)
        np.savez(OUT / f"{name}.npz", z=z, ids=ids)
        (OUT / f"{name}.json").write_text(json.dumps(stats, indent=2))
