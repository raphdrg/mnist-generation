import torch
import torch.nn as nn
import torch.nn.functional as F


class CVAE(nn.Module):
    """Conditional Variational Autoencoder for MNIST digit generation.

    Uses a class-conditional prior: each digit class has its own learnable
    mean in latent space, so the KL term pushes each class into its own
    cluster rather than collapsing everything to a single N(0, I).
    """

    def __init__(self, latent_dim: int = 16, num_classes: int = 10):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_classes = num_classes

        # Learnable prior means per class
        self.prior_means = nn.Embedding(num_classes, latent_dim)

        # --- Encoder ---
        # Input: 784 (flattened image) + num_classes (one-hot label)
        self.enc_fc1 = nn.Linear(784 + num_classes, 512)
        self.enc_fc2 = nn.Linear(512, 256)
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)

        # --- Decoder ---
        # Input: latent_dim + num_classes (one-hot label)
        self.dec_fc1 = nn.Linear(latent_dim + num_classes, 256)
        self.dec_fc2 = nn.Linear(256, 512)
        self.dec_fc3 = nn.Linear(512, 784)

    def encode(self, x: torch.Tensor, y: torch.Tensor):
        h = torch.cat([x, y], dim=1)
        h = F.relu(self.enc_fc1(h))
        h = F.relu(self.enc_fc2(h))
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        h = torch.cat([z, y], dim=1)
        h = F.relu(self.dec_fc1(h))
        h = F.relu(self.dec_fc2(h))
        return torch.sigmoid(self.dec_fc3(h))

    def forward(self, x: torch.Tensor, y: torch.Tensor, y_idx: torch.Tensor):
        mu, logvar = self.encode(x, y)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z, y)
        return recon, mu, logvar, self.prior_means(y_idx)


def cvae_loss(recon_x: torch.Tensor, x: torch.Tensor,
              mu: torch.Tensor, logvar: torch.Tensor,
              prior_mu: torch.Tensor) -> torch.Tensor:
    """ELBO loss with class-conditional prior.

    KL(q(z|x,y) || p(z|y)) where p(z|y) = N(prior_mu_y, I).
    """
    bce = F.binary_cross_entropy(recon_x, x, reduction="sum")
    # KL divergence against N(prior_mu, I) instead of N(0, I)
    kld = -0.5 * torch.sum(
        1 + logvar - (mu - prior_mu).pow(2) - logvar.exp()
    )
    return bce + kld
