from __future__ import annotations  # lets us write "str | Path" on Python < 3.10

import torch
import torch.nn as nn
import torch.nn.functional as F


def _encoder() -> nn.Sequential:
    # nn.Sequential runs each layer in order — output of one is input to the next
    return nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1),   # 3 input channels (RGB) → 16 feature maps, halves spatial size to 128×96
        nn.ReLU(inplace=True),                                   # activation function — zeroes out negatives; inplace saves memory
        nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),  # 16 → 32 feature maps, halves again to 64×48
        nn.ReLU(inplace=True),
        nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 32 → 64 feature maps, halves again to 32×24
        nn.ReLU(inplace=True),
    )


def _decoder() -> nn.Sequential:
    # ConvTranspose2d is the reverse of Conv2d — it upsamples (doubles) spatial size each step
    return nn.Sequential(
        nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),  # 64 → 32 feature maps, doubles to 64×48
        nn.ReLU(inplace=True),
        nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),  # 32 → 16 feature maps, doubles to 128×96
        nn.ReLU(inplace=True),
        nn.ConvTranspose2d(16, 3, kernel_size=4, stride=2, padding=1),   # 16 → 3 channels (RGB), doubles to 256×192
        nn.Sigmoid(),  # squashes output values to [0, 1] to match the pixel range of the input
    )


class ConvAutoencoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()  # required — initialises PyTorch's internal bookkeeping for the module
        self.encoder = _encoder()
        self.decoder = _decoder()

    def forward(self, x: torch.Tensor):
        return self.decoder(self.encoder(x))  # compress the image then reconstruct it

    def loss(self, x: torch.Tensor) -> torch.Tensor:
        return F.mse_loss(self.forward(x), x)  # mean squared error between reconstruction and original


class VAE(nn.Module):
    LATENT_DIM = 256  # size of the bottleneck vector — 64 channels × 32 × 24 spatial → compressed to 256 numbers

    def __init__(self, latent_dim: int = LATENT_DIM, beta: float = 1.0) -> None:
        super().__init__()
        self.beta = beta        # weight on the KL term in the loss — higher beta = more regularisation
        self.latent_dim = latent_dim

        self.encoder = _encoder()      # shared conv encoder, output shape: (B, 64, 32, 24)
        self._enc_flat = 64 * 32 * 24  # total number of encoder output values per image = 49 152

        # two separate linear layers that each map the flattened encoder output to the latent space
        self.fc_mu = nn.Linear(self._enc_flat, latent_dim)     # predicts the mean of the latent distribution
        self.fc_logvar = nn.Linear(self._enc_flat, latent_dim) # predicts log-variance (more numerically stable than raw variance)
        self.fc_decode = nn.Linear(latent_dim, self._enc_flat) # maps the sampled latent vector back up to encoder output size

        self.decoder = _decoder()

    def encode(self, x: torch.Tensor):
        h = self.encoder(x).flatten(1)  # flatten all dimensions except batch so we can feed into a Linear layer
        return self.fc_mu(h), self.fc_logvar(h)  # return both distribution parameters

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if self.training:
            std = (0.5 * logvar).exp()              # convert log-variance to standard deviation
            return mu + std * torch.randn_like(std)  # sample from the distribution by adding scaled noise to the mean
        return mu  # at eval time, skip the noise and just use the mean — gives deterministic output

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_decode(z).view(-1, 64, 32, 24)  # reshape flat vector back to (B, 64, 32, 24) for the conv decoder
        return self.decoder(h)

    def forward(self, x: torch.Tensor):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)  # sample a latent vector
        return self.decode(z), mu, logvar    # return reconstruction plus distribution params (needed for KL loss)

    def loss(self, x: torch.Tensor) -> torch.Tensor:
        recon, mu, logvar = self.forward(x)
        recon_loss = F.mse_loss(recon, x)
        kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).mean()  # KL divergence — penalises the latent distribution for drifting from a standard normal
        return recon_loss + self.beta * kl  # total loss: reconstruction quality + how "well-behaved" the latent space is


def anomaly_score(model: nn.Module, x: torch.Tensor, patch_size: int = 0, vertical_gamma: float = 1.0) -> float:
    """
    Reconstruction-based anomaly score for a single image (C,H,W) or batch.
    patch_size=0  → per-image mean MSE (fast, less sensitive to local anomalies)
    patch_size>0  → 95th-pct patch MSE (better for small floating obstacles)
    """
    model.eval()
    with torch.no_grad():  # disable gradient tracking — we're just doing inference, not training
        x = x.unsqueeze(0) if x.dim() == 3 else x  # if a single image (C,H,W) was passed, add a batch dimension
        if isinstance(model, VAE):
            recon, _, _ = model.forward(x)  # VAE returns (reconstruction, mu, logvar) — we only need the reconstruction
        else:
            recon = model(x)

        if patch_size <= 0:
            return F.mse_loss(recon, x).item()  # simple whole-image score; .item() converts a 1-element tensor to a Python float

        pixel_err = F.mse_loss(recon, x, reduction="none").mean(dim=1)  # per-pixel error averaged over RGB channels → (B, H, W)
        H, W = pixel_err.shape[1], pixel_err.shape[2]
        H_trim = (H // patch_size) * patch_size  # round down to the nearest multiple of patch_size so tiles fit evenly
        W_trim = (W // patch_size) * patch_size
        pixel_err = pixel_err[:, :H_trim, :W_trim]  # crop off the ragged edge that wouldn't fill a full patch
        patches = pixel_err.unfold(1, patch_size, patch_size).unfold(2, patch_size, patch_size)  # split into a grid of non-overlapping patches
        nH = patches.shape[1]  # number of patch rows
        patch_err = patches.flatten(3).mean(dim=-1)   # average pixel error within each patch → (B, nH, nW)
        row_idx = torch.arange(nH, dtype=torch.float32)
        weights = ((row_idx / max(nH - 1, 1)) ** vertical_gamma).view(1, nH, 1)  # bottom rows (close water) get weight ~1, top rows (horizon) get weight ~0
        weighted = (patch_err * weights).flatten(1)   # apply weights and flatten patches into a single list per image
        return float(torch.quantile(weighted, 0.95, dim=1).mean().item())  # 95th-percentile patch error — a spike here means a localised anomaly


def build_model(name: str) -> nn.Module:
    if name == "ae":
        return ConvAutoencoder()
    if name == "vae":
        return VAE()
    raise ValueError(f"Unknown model: {name!r}. Choose 'ae' or 'vae'.")
