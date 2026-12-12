"""Generative models on sentence embeddings (both conditioned on the topic label).

* CVAE      - conditional VAE, loss = reconstruction (MSE) + beta * KL
* CWGAN-GP  - conditional Wasserstein GAN with gradient penalty

Embeddings are standardised before training; the scaler is kept outside the models.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def one_hot(y: np.ndarray | torch.Tensor, n: int) -> torch.Tensor:
    y = torch.as_tensor(y, dtype=torch.long)
    return F.one_hot(y, n).float()


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.LeakyReLU(0.2), nn.Linear(h, h), nn.LeakyReLU(0.2), nn.Linear(h, o))


# ======================================================================= CVAE
class CVAE(nn.Module):
    def __init__(self, x_dim: int, n_cond: int, latent: int = 16, hidden: int = 256):
        super().__init__()
        self.n_cond, self.latent = n_cond, latent
        self.enc = mlp(x_dim + n_cond, hidden, 2 * latent)
        self.dec = mlp(latent + n_cond, hidden, x_dim)

    def encode(self, x, c):
        mu, logvar = self.enc(torch.cat([x, c], 1)).chunk(2, dim=1)
        return mu, logvar.clamp(-10, 10)

    def decode(self, z, c):
        return self.dec(torch.cat([z, c], 1))

    def forward(self, x, c):
        mu, logvar = self.encode(x, c)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode(z, c), mu, logvar


def vae_loss(xh, x, mu, logvar, beta: float):
    rec = F.mse_loss(xh, x, reduction="none").sum(1).mean()
    kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(1)).mean()
    return rec + beta * kl, rec, kl


def train_cvae(X: np.ndarray, y: np.ndarray, n_cond: int, beta: float, latent: int, hidden: int,
               epochs: int, batch: int, lr: float, seed: int) -> tuple[CVAE, list[float]]:
    torch.manual_seed(seed)
    model = CVAE(X.shape[1], n_cond, latent, hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    Xt, Ct = torch.tensor(X, dtype=torch.float32), one_hot(y, n_cond)
    g = torch.Generator().manual_seed(seed)
    hist = []
    for _ in range(epochs):
        perm = torch.randperm(len(Xt), generator=g)
        tot = 0.0
        for i in range(0, len(Xt), batch):
            b = perm[i:i + batch]
            xh, mu, lv = model(Xt[b], Ct[b])
            loss, _, _ = vae_loss(xh, Xt[b], mu, lv, beta)
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        hist.append(tot / len(Xt))
    return model.eval(), hist


@torch.no_grad()
def cvae_sample(model: CVAE, y: np.ndarray, seed: int) -> np.ndarray:
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(len(y), model.latent, generator=g)
    return model.decode(z, one_hot(y, model.n_cond)).numpy()


@torch.no_grad()
def cvae_evaluate(model: CVAE, X: np.ndarray, y: np.ndarray) -> dict:
    x, c = torch.tensor(X, dtype=torch.float32), one_hot(y, model.n_cond)
    mu, logvar = model.encode(x, c)
    xh = model.decode(mu, c)
    rec = F.mse_loss(xh, x, reduction="none").sum(1).mean().item()
    kl_per_dim = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).mean(0)
    active = int((mu.var(0) > 0.01).sum().item())     # "active units" (Burda et al.)
    return {"recon_mse": rec, "kl": float(kl_per_dim.sum()), "active_units": active, "mu": mu.numpy()}


# ======================================================================= CWGAN-GP
class Generator(nn.Module):
    def __init__(self, noise: int, n_cond: int, x_dim: int, hidden: int):
        super().__init__()
        self.noise, self.n_cond = noise, n_cond
        self.net = mlp(noise + n_cond, hidden, x_dim)

    def forward(self, z, c):
        return self.net(torch.cat([z, c], 1))


class Critic(nn.Module):
    def __init__(self, x_dim: int, n_cond: int, hidden: int):
        super().__init__()
        self.net = mlp(x_dim + n_cond, hidden, 1)

    def forward(self, x, c):
        return self.net(torch.cat([x, c], 1))


def gradient_penalty(critic, real, fake, c):
    eps = torch.rand(len(real), 1)
    xi = (eps * real + (1 - eps) * fake).requires_grad_(True)
    out = critic(xi, c)
    grad = torch.autograd.grad(out.sum(), xi, create_graph=True)[0]
    return ((grad.norm(2, dim=1) - 1) ** 2).mean()


def train_wgan_gp(X: np.ndarray, y: np.ndarray, n_cond: int, noise: int, hidden: int, steps: int,
                  batch: int, n_critic: int, lam: float, seed: int) -> tuple[Generator, dict]:
    torch.manual_seed(seed)
    G, D = Generator(noise, n_cond, X.shape[1], hidden), Critic(X.shape[1], n_cond, hidden)
    og = torch.optim.Adam(G.parameters(), lr=1e-4, betas=(0.5, 0.9))
    od = torch.optim.Adam(D.parameters(), lr=1e-4, betas=(0.5, 0.9))
    Xt, Ct = torch.tensor(X, dtype=torch.float32), one_hot(y, n_cond)
    g = torch.Generator().manual_seed(seed)
    hist = {"w_distance": [], "g_loss": []}
    for step in range(steps):
        for _ in range(n_critic):
            b = torch.randint(0, len(Xt), (batch,), generator=g)
            real, c = Xt[b], Ct[b]
            fake = G(torch.randn(batch, noise, generator=g), c).detach()
            w = D(real, c).mean() - D(fake, c).mean()
            loss_d = -w + lam * gradient_penalty(D, real, fake, c)
            od.zero_grad(); loss_d.backward(); od.step()
        b = torch.randint(0, len(Xt), (batch,), generator=g)
        c = Ct[b]
        loss_g = -D(G(torch.randn(batch, noise, generator=g), c), c).mean()
        og.zero_grad(); loss_g.backward(); og.step()
        if step % 20 == 0 or step == steps - 1:
            hist["w_distance"].append(float(w.item())); hist["g_loss"].append(float(loss_g.item()))
    return G.eval(), hist


@torch.no_grad()
def gan_sample(G: Generator, y: np.ndarray, seed: int) -> np.ndarray:
    g = torch.Generator().manual_seed(seed)
    return G(torch.randn(len(y), G.noise, generator=g), one_hot(y, G.n_cond)).numpy()
