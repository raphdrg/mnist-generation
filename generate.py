"""Generate MNIST digits from a trained CVAE.

Usage:
    python generate.py                                # 10x10 grid, all digits, scale=1.0
    python generate.py --digits 3 7 --n 8 --scale 0.5 # 8 samples of digits 3 and 7, tight style
    python generate.py --digits 0 --n 5 --scale 0 1 2  # digit 0 at three different noise scales
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from cvae import CVAE

# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Generate digits from trained CVAE")
parser.add_argument("--checkpoint", default="cvae_mnist.pt")
parser.add_argument("--latent-dim", type=int, default=16)
parser.add_argument("--digits", type=int, nargs="+", default=list(range(10)),
                    help="Which digits to generate (e.g. --digits 0 3 7)")
parser.add_argument("--n", type=int, default=10,
                    help="Number of samples per digit per scale")
parser.add_argument("--scale", type=float, nargs="+", default=[1.0],
                    help="Noise scale(s). 0=just the mean, 1=standard sampling, >1=wilder variation")
parser.add_argument("-o", "--output", default="generated.png")
parser.add_argument("--seed", type=int, default=None)
args = parser.parse_args()

if args.seed is not None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------
model = CVAE(latent_dim=args.latent_dim).to(DEVICE)
model.load_state_dict(torch.load(args.checkpoint, map_location=DEVICE, weights_only=True))
model.eval()
print(f"Loaded {args.checkpoint}")

# ---------------------------------------------------------------------------
# Generate
# ---------------------------------------------------------------------------
def generate(digit: int, n: int, scale: float) -> np.ndarray:
    """Return (n, 28, 28) array of generated images for a single digit/scale."""
    with torch.no_grad():
        prior_mu = model.prior_means(torch.tensor([digit], device=DEVICE))  # (1, D)
        prior_mu = prior_mu.expand(n, -1)                                   # (n, D)
        z = prior_mu + scale * torch.randn_like(prior_mu)
        y_oh = F.one_hot(torch.tensor([digit] * n, device=DEVICE), 10).float()
        imgs = model.decode(z, y_oh)
    return imgs.cpu().numpy().reshape(n, 28, 28)

n_scales = len(args.scale)
n_digits = len(args.digits)
n_samples = args.n

# Rows: one per (digit, scale) combo.  Cols: n samples.
n_rows = n_digits * n_scales
fig, axes = plt.subplots(n_rows, n_samples, figsize=(n_samples * 1.2, n_rows * 1.3))
if n_rows == 1:
    axes = axes[np.newaxis, :]
if n_samples == 1:
    axes = axes[:, np.newaxis]

row = 0
for digit in args.digits:
    for scale in args.scale:
        imgs = generate(digit, n_samples, scale)
        for col in range(n_samples):
            axes[row, col].imshow(imgs[col], cmap="gray")
            axes[row, col].axis("off")
        label = f"{digit} (σ={scale})" if n_scales > 1 else str(digit)
        axes[row, 0].set_ylabel(label, fontsize=10, rotation=0, labelpad=35, va="center")
        row += 1

title = "Generated digits"
if n_scales > 1:
    title += f"  |  scales: {args.scale}"
fig.suptitle(title, fontsize=13, y=1.01)
fig.tight_layout()
fig.savefig(args.output, dpi=150, bbox_inches="tight")
plt.close(fig)
print(f"Saved {args.output}  ({n_digits} digits × {n_scales} scales × {n_samples} samples)")
