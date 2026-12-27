"""Lightweight single-layer overcomplete Sparse Autoencoder (tied/untied, L1 or Top-K)."""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def build_sae_module(
    input_dim: int,
    latent_dim: int,
    tied: bool = False,
    topk: int | None = None,
):
    """Create a SparseAutoencoder nn.Module (lazy torch import)."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class SparseAutoencoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_dim = input_dim
            self.latent_dim = latent_dim
            self.tied = tied
            self.topk = topk

            self.b_dec = nn.Parameter(torch.zeros(input_dim))
            self.b_enc = nn.Parameter(torch.zeros(latent_dim))
            self.W_enc = nn.Parameter(torch.empty(latent_dim, input_dim))
            nn.init.kaiming_uniform_(self.W_enc, a=math.sqrt(5))

            if not tied:
                self.W_dec = nn.Parameter(self.W_enc.detach().clone().T)
            else:
                self.W_dec = None

            self.normalize_decoder()

        @torch.no_grad()
        def normalize_decoder(self) -> None:
            if self.tied:
                norms = self.W_enc.norm(dim=1, keepdim=True).clamp(min=1e-8)
                self.W_enc.div_(norms)
            else:
                assert self.W_dec is not None
                norms = self.W_dec.norm(dim=0, keepdim=True).clamp(min=1e-8)
                self.W_dec.div_(norms)

        @torch.no_grad()
        def remove_parallel_grad(self) -> None:
            """Project out decoder gradient components parallel to unit-norm feature vectors."""
            if self.tied:
                if self.W_enc.grad is None:
                    return
                proj = (self.W_enc.grad * self.W_enc).sum(dim=1, keepdim=True)
                self.W_enc.grad.sub_(proj * self.W_enc)
            else:
                assert self.W_dec is not None
                if self.W_dec.grad is None:
                    return
                proj = (self.W_dec.grad * self.W_dec).sum(dim=0, keepdim=True)
                self.W_dec.grad.sub_(proj * self.W_dec)

        def encode(self, x: torch.Tensor) -> torch.Tensor:
            pre = F.linear(x - self.b_dec, self.W_enc, self.b_enc)
            z = F.relu(pre)
            if self.topk is not None and self.topk < self.latent_dim:
                vals, idx = torch.topk(z, k=self.topk, dim=-1)
                mask_z = torch.zeros_like(z)
                mask_z.scatter_(-1, idx, vals)
                z = mask_z
            return z

        def decode(self, z: torch.Tensor) -> torch.Tensor:
            weight = self.W_enc.T if self.tied else self.W_dec
            assert weight is not None
            return F.linear(z, weight, self.b_dec)

        def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            z = self.encode(x)
            x_hat = self.decode(z)
            return x_hat, z

        def decoder_directions(self) -> torch.Tensor:
            """Return unit-norm feature directions of shape [latent_dim, input_dim]."""
            if self.tied:
                return self.W_enc.detach()
            assert self.W_dec is not None
            return self.W_dec.detach().T

    return SparseAutoencoder()


def resolve_sae_device(device_pref: str):
    import torch

    if device_pref == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(device_pref)


def train_sae(
    x_centered: np.ndarray,
    expansion_factor: int = 4,
    l1_coeff: float = 1e-3,
    topk: int | None = None,
    tied: bool = False,
    epochs: int = 10,
    batch_size: int = 1024,
    lr: float = 1e-3,
    device_pref: str = "auto",
    seed: int = 42,
) -> tuple[Any, np.ndarray, dict[str, Any]]:
    """Train an overcomplete SAE on centered activations and return (model, latents, log)."""
    import torch
    import torch.nn.functional as F

    torch.manual_seed(seed)
    device = resolve_sae_device(device_pref)

    x_tensor = torch.as_tensor(np.asarray(x_centered, dtype=np.float32))
    n_samples, input_dim = x_tensor.shape
    latent_dim = input_dim * expansion_factor

    # Normalize scale during training so l1_coeff behaves consistently across models.
    rms_scale = float(x_tensor.pow(2).mean().sqrt().item())
    rms_scale = max(rms_scale, 1e-6)
    x_scaled = x_tensor / rms_scale

    model = build_sae_module(
        input_dim=input_dim,
        latent_dim=latent_dim,
        tied=tied,
        topk=topk,
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    eff_batch = max(1, min(batch_size, n_samples))
    total_steps = max(1, epochs * math.ceil(n_samples / eff_batch))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    history: list[dict[str, float]] = []
    gen = torch.Generator()
    gen.manual_seed(seed)

    model.train()
    for epoch in range(epochs):
        perm = torch.randperm(n_samples, generator=gen)
        mse_sum = 0.0
        l1_sum = 0.0
        l0_sum = 0.0
        batches = 0

        for start in range(0, n_samples, eff_batch):
            idx = perm[start : start + eff_batch]
            xb = x_scaled[idx].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            x_hat, z = model(xb)
            mse_loss = F.mse_loss(x_hat, xb)
            l1_loss = z.abs().sum(dim=-1).mean()
            loss = mse_loss + (0.0 if topk is not None else l1_coeff) * l1_loss
            loss.backward()

            model.remove_parallel_grad()
            optimizer.step()
            model.normalize_decoder()
            scheduler.step()

            mse_sum += float(mse_loss.item())
            l1_sum += float(l1_loss.item())
            l0_sum += float((z > 0).float().sum(dim=-1).mean().item())
            batches += 1

        epoch_stats = {
            "epoch": epoch + 1,
            "mse_loss": round(mse_sum / max(1, batches), 6),
            "l1_loss": round(l1_sum / max(1, batches), 6),
            "mean_l0": round(l0_sum / max(1, batches), 3),
        }
        history.append(epoch_stats)
        logger.info(
            "SAE epoch %d/%d | mse=%.5f | l1=%.4f | mean_L0=%.1f",
            epoch + 1,
            epochs,
            epoch_stats["mse_loss"],
            epoch_stats["l1_loss"],
            epoch_stats["mean_l0"],
        )

    # Encode full dataset in evaluation mode.
    model.eval()
    latents_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, n_samples, eff_batch):
            xb = x_scaled[start : start + eff_batch].to(device)
            z = model.encode(xb)
            latents_chunks.append(z.cpu().numpy().astype(np.float32))

    latents = np.concatenate(latents_chunks, axis=0)
    train_log = {
        "input_dim": input_dim,
        "latent_dim": latent_dim,
        "expansion_factor": expansion_factor,
        "tied": tied,
        "topk": topk,
        "l1_coeff": l1_coeff,
        "epochs": epochs,
        "rms_scale": rms_scale,
        "device": str(device),
        "history": history,
    }
    return model, latents, train_log
