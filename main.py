import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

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
from torch.utils.data import DataLoader, TensorDataset

from cvae import CVAE, cvae_loss

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
LATENT_DIM = 13
BATCH_SIZE = 128
EPOCHS = 100
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# ---------------------------------------------------------------------------
# Data loading – combine train + test (70 000 images)
# ---------------------------------------------------------------------------
def load_parquet(path: str):
    df = pd.read_parquet(path)
    labels = df["label"].values.astype(np.int64)
    raw_bytes = [r["bytes"] for r in df["image"]]
    del df
    gc.collect()

    n = len(raw_bytes)
    images = np.empty((n, 784), dtype=np.float32)
    for i, b in enumerate(raw_bytes):
        img = Image.open(io.BytesIO(b))
        images[i] = np.frombuffer(img.tobytes(), dtype=np.uint8).astype(np.float32) / 255.0
        img.close()

    del raw_bytes
    gc.collect()
    return images, labels

print("Loading data …")
x_train, y_train = load_parquet("data/train-00000-of-00001.parquet")
print(f"  train: {x_train.shape}")
x_test, y_test = load_parquet("data/test-00000-of-00001.parquet")
print(f"  test:  {x_test.shape}")

x_all = np.concatenate([x_train, x_test])
y_all = np.concatenate([y_train, y_test])
del x_train, y_train, x_test, y_test
gc.collect()
print(f"Total images: {len(x_all)}")

x_tensor = torch.from_numpy(x_all)
y_tensor = torch.from_numpy(y_all)
del x_all, y_all
gc.collect()

dataset = TensorDataset(x_tensor, y_tensor)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

# ---------------------------------------------------------------------------
# Model, optimizer
# ---------------------------------------------------------------------------
model = CVAE(latent_dim=LATENT_DIM).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------
def one_hot(labels: torch.Tensor, num_classes: int = 10) -> torch.Tensor:
    return F.one_hot(labels, num_classes).float()

n_total = len(x_tensor)
print("Training …")
for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    for x_batch, y_batch in loader:
        x_batch = x_batch.to(DEVICE)
        y_oh = one_hot(y_batch).to(DEVICE)

        recon, mu, logvar, prior_mu = model(x_batch, y_oh, y_batch)
        loss = cvae_loss(recon, x_batch, mu, logvar, prior_mu)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    avg = total_loss / n_total
    if epoch % 5 == 0 or epoch == 1:
        print(f"  Epoch {epoch:3d}/{EPOCHS}  loss: {avg:.2f}")

torch.save(model.state_dict(), "cvae_mnist.pt")
print("Model saved to cvae_mnist.pt")

# ---------------------------------------------------------------------------
# Post-training visualisation
# ---------------------------------------------------------------------------
model.eval()

# --- 1. Originals vs reconstructions ---
n_show = 10
indices = np.random.choice(n_total, n_show, replace=False)
x_sample = x_tensor[indices].to(DEVICE)
y_sample = y_tensor[indices]
y_oh_sample = one_hot(y_sample).to(DEVICE)

with torch.no_grad():
    recon, _, _, _ = model(x_sample, y_oh_sample, y_sample)

x_np = x_sample.cpu().numpy().reshape(-1, 28, 28)
r_np = recon.cpu().numpy().reshape(-1, 28, 28)

fig, axes = plt.subplots(2, n_show, figsize=(n_show * 1.4, 3))
for i in range(n_show):
    axes[0, i].imshow(x_np[i], cmap="gray")
    axes[0, i].axis("off")
    axes[1, i].imshow(r_np[i], cmap="gray")
    axes[1, i].axis("off")
axes[0, 0].set_title("Original", fontsize=9)
axes[1, 0].set_title("Reconstructed", fontsize=9)
fig.suptitle("Original vs Reconstructed", y=1.02)
fig.tight_layout()
fig.savefig("reconstruction.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved reconstruction.png")

# --- 2. Latent-space visualisation (t-SNE of 16-D → 2-D) ---
from sklearn.manifold import TSNE

n_latent = min(10000, n_total)
idx = np.random.choice(n_total, n_latent, replace=False)
x_sub = x_tensor[idx].to(DEVICE)
y_sub = y_tensor[idx]
y_oh_sub = one_hot(y_sub).to(DEVICE)

with torch.no_grad():
    mu_all, _ = model.encode(x_sub, y_oh_sub)

mu_np = mu_all.cpu().numpy()
labels_np = y_sub.numpy()

print("Running t-SNE …")
tsne = TSNE(n_components=2, perplexity=40, random_state=42)
z_2d = tsne.fit_transform(mu_np)

fig, ax = plt.subplots(figsize=(8, 8))
scatter = ax.scatter(
    z_2d[:, 0], z_2d[:, 1],
    c=labels_np, cmap="tab10", s=3, alpha=0.5,
)
cbar = fig.colorbar(scatter, ax=ax, ticks=range(10))
cbar.set_label("Digit")
ax.set_xlabel("t-SNE 1")
ax.set_ylabel("t-SNE 2")
ax.set_title("CVAE Latent Space (μ, t-SNE projection) coloured by digit label")
fig.tight_layout()
fig.savefig("latent_space.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("Saved latent_space.png")
