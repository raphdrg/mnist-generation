"""Analyze a trained CVAE's latent space to determine optimal dimensionality.

Usage:
    python analyze_latent.py                     # uses cvae_mnist.pt with latent_dim=16
    python analyze_latent.py --checkpoint model.pt --latent-dim 32

Reports:
    1. Per-dimension KL divergence (active vs collapsed dimensions)
    2. Per-dimension variance of encoder means (does the model use this axis?)
    3. PCA explained variance across latent dims
    4. Saves a summary figure to latent_analysis.png
"""
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
import io
import gc

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.decomposition import PCA

from cvae import CVAE

# ---------------------------------------------------------------------------
# Args
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="Analyze CVAE latent space")
parser.add_argument("--checkpoint", default="cvae_mnist.pt")
parser.add_argument("--latent-dim", type=int, default=16)
args = parser.parse_args()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
def load_parquet(path: str):
    df = pd.read_parquet(path)
    labels = df["label"].values.astype(np.int64)
    raw_bytes = [r["bytes"] for r in df["image"]]
    del df; gc.collect()
    n = len(raw_bytes)
    images = np.empty((n, 784), dtype=np.float32)
    for i, b in enumerate(raw_bytes):
        img = Image.open(io.BytesIO(b))
        images[i] = np.frombuffer(img.tobytes(), dtype=np.uint8).astype(np.float32) / 255.0
        img.close()
    del raw_bytes; gc.collect()
    return images, labels

print("Loading data …")
x1, y1 = load_parquet("data/train-00000-of-00001.parquet")
x2, y2 = load_parquet("data/test-00000-of-00001.parquet")
x_all = np.concatenate([x1, x2]); y_all = np.concatenate([y1, y2])
del x1, y1, x2, y2; gc.collect()
print(f"Loaded {len(x_all)} images")

x_tensor = torch.from_numpy(x_all)
y_tensor = torch.from_numpy(y_all)

# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------
model = CVAE(latent_dim=args.latent_dim).to(DEVICE)
model.load_state_dict(torch.load(args.checkpoint, map_location=DEVICE, weights_only=True))
model.eval()
print(f"Loaded {args.checkpoint} (latent_dim={args.latent_dim})")

# ---------------------------------------------------------------------------
# Encode everything
# ---------------------------------------------------------------------------
def one_hot(labels, num_classes=10):
    return F.one_hot(labels, num_classes).float()

print("Encoding all images …")
all_mu, all_logvar = [], []
batch_size = 512
with torch.no_grad():
    for start in range(0, len(x_tensor), batch_size):
        xb = x_tensor[start:start + batch_size].to(DEVICE)
        yb = y_tensor[start:start + batch_size]
        yoh = one_hot(yb).to(DEVICE)
        mu, logvar = model.encode(xb, yoh)
        all_mu.append(mu.cpu())
        all_logvar.append(logvar.cpu())

all_mu = torch.cat(all_mu).numpy()        # (70000, latent_dim)
all_logvar = torch.cat(all_logvar).numpy()
labels = y_tensor.numpy()

D = args.latent_dim

# ---------------------------------------------------------------------------
# 1. Per-dimension KL divergence
# ---------------------------------------------------------------------------
# Get per-class prior means
prior_means = model.prior_means.weight.detach().cpu().numpy()  # (10, D)
# Build per-sample prior mean
sample_prior = prior_means[labels]  # (70000, D)

# KL(q || p) per dimension, averaged over dataset
# q = N(mu, exp(logvar)),  p = N(prior_mu, I)
kl_per_dim = 0.5 * np.mean(
    (all_mu - sample_prior) ** 2 + np.exp(all_logvar) - all_logvar - 1,
    axis=0,
)

ACTIVE_THRESHOLD = 0.1
active_mask = kl_per_dim > ACTIVE_THRESHOLD
n_active = active_mask.sum()

print(f"\n{'='*60}")
print(f"PER-DIMENSION KL DIVERGENCE  (threshold={ACTIVE_THRESHOLD})")
print(f"{'='*60}")
for d in range(D):
    status = "ACTIVE" if active_mask[d] else "dead"
    print(f"  dim {d:2d}:  KL = {kl_per_dim[d]:7.4f}  [{status}]")
print(f"\n  Active dimensions: {n_active}/{D}")

# ---------------------------------------------------------------------------
# 2. Per-dimension variance of encoder means
# ---------------------------------------------------------------------------
mu_var = np.var(all_mu, axis=0)

print(f"\n{'='*60}")
print(f"PER-DIMENSION VARIANCE OF ENCODER MEANS")
print(f"{'='*60}")
for d in range(D):
    bar = "█" * int(mu_var[d] / max(mu_var) * 30)
    print(f"  dim {d:2d}:  var = {mu_var[d]:7.4f}  {bar}")

# ---------------------------------------------------------------------------
# 3. PCA explained variance
# ---------------------------------------------------------------------------
pca = PCA(n_components=D)
pca.fit(all_mu)
cumvar = np.cumsum(pca.explained_variance_ratio_)

print(f"\n{'='*60}")
print(f"PCA EXPLAINED VARIANCE (cumulative)")
print(f"{'='*60}")
for d in range(D):
    bar = "█" * int(cumvar[d] * 40)
    print(f"  {d+1:2d} components:  {cumvar[d]*100:5.1f}%  {bar}")

# Find 95% and 99% thresholds
dim_95 = np.searchsorted(cumvar, 0.95) + 1
dim_99 = np.searchsorted(cumvar, 0.99) + 1
print(f"\n  Dimensions for 95% variance: {dim_95}")
print(f"  Dimensions for 99% variance: {dim_99}")

# ---------------------------------------------------------------------------
# 4. Summary recommendation
# ---------------------------------------------------------------------------
print(f"\n{'='*60}")
print(f"RECOMMENDATION")
print(f"{'='*60}")
print(f"  Active dims (KL > {ACTIVE_THRESHOLD}):  {n_active}")
print(f"  PCA 95% variance:             {dim_95} components")
print(f"  PCA 99% variance:             {dim_99} components")
suggested = max(n_active, dim_95)
print(f"\n  → Suggested latent_dim:  {suggested}")
if suggested < D:
    print(f"    (current {D} has {D - n_active} dead dimensions — wasted capacity)")
elif suggested == D:
    print(f"    (current {D} is well-utilized, could try {D*2} to check if more helps)")

# ---------------------------------------------------------------------------
# 5. Save figure
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# KL per dimension
colors = ["#2ecc71" if a else "#e74c3c" for a in active_mask]
axes[0].bar(range(D), kl_per_dim, color=colors)
axes[0].axhline(ACTIVE_THRESHOLD, color="gray", ls="--", lw=1, label=f"threshold={ACTIVE_THRESHOLD}")
axes[0].set_xlabel("Latent dimension")
axes[0].set_ylabel("KL divergence")
axes[0].set_title(f"Per-dim KL  ({n_active}/{D} active)")
axes[0].legend()

# Variance of means
axes[1].bar(range(D), mu_var, color="#3498db")
axes[1].set_xlabel("Latent dimension")
axes[1].set_ylabel("Variance of μ")
axes[1].set_title("Encoder mean variance per dim")

# PCA cumulative variance
axes[2].plot(range(1, D + 1), cumvar * 100, "o-", color="#9b59b6")
axes[2].axhline(95, color="gray", ls="--", lw=1, label="95%")
axes[2].axhline(99, color="gray", ls=":", lw=1, label="99%")
axes[2].set_xlabel("Number of components")
axes[2].set_ylabel("Cumulative explained variance (%)")
axes[2].set_title("PCA of latent means")
axes[2].legend()
axes[2].set_xticks(range(1, D + 1))

fig.suptitle(f"Latent Space Analysis  (latent_dim={D})", fontsize=14, y=1.02)
fig.tight_layout()
fig.savefig("latent_analysis.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("\nSaved latent_analysis.png")
