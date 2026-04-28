# MNIST Digit Generation with Conditional VAE

A Conditional Variational Autoencoder (CVAE) trained on the full MNIST dataset (70k images) to generate handwritten digits with controllable style variance.

## What makes this CVAE different

The model uses a **class-conditional prior**: each digit class gets its own learnable mean in latent space (via `nn.Embedding`), so the KL term pushes each class into its own cluster rather than collapsing everything to a single N(0, I). This gives cleaner separation between digits and more control at generation time.

## Pre-trained weights

The file `cvae_mnist.pt` contains open weights for a model trained for 100 epochs with `latent_dim=13`. Load them directly:

```python
from cvae import CVAE

model = CVAE(latent_dim=13)
model.load_state_dict(torch.load("cvae_mnist.pt", weights_only=True))
model.eval()
```

## Usage

### Train from scratch

```bash
python main.py
```

Trains on train+test splits (70k images), saves weights to `cvae_mnist.pt`, and produces `reconstruction.png` and `latent_space.png`.

### Generate digits

```bash
# 10x10 grid of all digits
python generate.py

# specific digits with varying noise
python generate.py --digits 3 7 --n 8 --scale 0.5

# same digit at different variance levels
python generate.py --digits 0 --n 5 --scale 0 1 2
```

The `--scale` flag controls sampling variance: 0 gives the learned class mean (most "canonical" digit), 1 is standard sampling, and values >1 produce wilder variations.

### Analyze latent space

```bash
python analyze_latent.py
```

Reports per-dimension KL divergence, encoder mean variance, and PCA explained variance to help determine optimal latent dimensionality. Saves a summary figure to `latent_analysis.png`.

## Project structure

```
cvae.py             # model definition + loss function
main.py             # training script
generate.py         # generation with controllable variance
analyze_latent.py   # latent space diagnostics
cvae_mnist.pt       # pre-trained weights (latent_dim=13)
data/               # MNIST parquet files
```

## Requirements

- Python 3.10+
- PyTorch
- matplotlib, numpy, pandas, scikit-learn, Pillow

## License

Open weights -- use freely.
