# ACTGAN Tabular Synthesis

> Train an ACTGAN generative adversarial network on tabular data and generate synthetic rows that preserve column distributions and correlations.

## Overview

### What is this?

This workflow trains a GAN (Generative Adversarial Network) to learn the statistical patterns in a tabular dataset, then uses the trained model to generate new synthetic rows that look like real data. The synthetic data preserves column types, value ranges, category distributions, and inter-column correlations from the original dataset.

### Why use this?

Generating realistic synthetic tabular data is valuable when you need to:

- **Share data safely** -- produce shareable datasets that mirror production data without exposing real records.
- **Augment small datasets** -- create additional training examples for downstream ML models.
- **Test data pipelines** -- generate realistic input for integration tests without depending on production databases.

Without this workflow, you would need to write manual rules for every column or use simpler statistical methods (random sampling, marginal distributions) that fail to capture cross-column relationships.

### When to use this?

Use this workflow when you have a tabular dataset (CSV or DataFrame) with a mix of numeric and categorical columns and want to produce synthetic rows that faithfully reproduce the joint distribution. ACTGAN handles:

- Mixed continuous and categorical columns
- High-cardinality categoricals (via binary encoding)
- Datetime columns (optional auto-detection)

**Example use cases:**

- Generate synthetic patient records for healthcare analytics without privacy risk.
- Create test fixtures that match a production schema for CI/CD pipelines.
- Augment a small labeled dataset before training a classifier.

---

## Quick Start

### Prerequisites

- Python 3.10+
- (Optional) NVIDIA GPU with CUDA for faster training

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-gretelai-gretel-synthetics-actgan-tabular-synthesis.git
cd workflow-gretelai-gretel-synthetics-actgan-tabular-synthesis
pip install -r requirements.txt
```

### Basic Usage

```bash
# End-to-end: train on your data and generate 1000 synthetic rows
python scripts/run_pipeline.py \
    --data data/train.csv \
    --num-rows 1000 \
    --output synthetic.csv

# Or run training and sampling separately:
python scripts/train.py --data data/train.csv --config config/default.yaml
python scripts/sample.py --model models/actgan_model.pkl --num-rows 1000 --output synthetic.csv
```

---

## Project Structure

```
workflow-gretelai-gretel-synthetics-actgan-tabular-synthesis/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml              # Default hyperparameters
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── loader.py             # CSV / Parquet / DataFrame loading
│   │   ├── metadata.py           # Datetime and empty-column detection
│   │   └── transformer.py        # Column-wise data transformation (GMM + encoding)
│   ├── model/
│   │   ├── __init__.py
│   │   ├── generator.py          # Generator network (residual layers)
│   │   └── discriminator.py      # PacGAN discriminator with gradient penalty
│   ├── sampling/
│   │   ├── __init__.py
│   │   ├── data_sampler.py       # Conditional vector sampling
│   │   └── synthesizer.py        # Training loop and sample() interface
│   ├── persistence/
│   │   ├── __init__.py
│   │   └── model_io.py           # Save / load with cross-device support
│   └── utils/
│       ├── __init__.py
│       ├── config.py             # YAML config loader with defaults
│       ├── device.py             # CPU / CUDA detection and patched unpickling
│       ├── encodings.py          # Float, OneHot, Binary column encodings
│       └── structures.py         # Shared dataclasses and enums
├── scripts/
│   ├── train.py                  # Training entry point
│   ├── sample.py                 # Sampling entry point
│   └── run_pipeline.py           # End-to-end pipeline
└── tests/
    ├── __init__.py
    └── test_pipeline.py          # Smoke tests for the full workflow
```

**Why this structure?** ACTGAN is an ML training workflow with distinct phases -- data preparation, model definition, training, and inference. The `src/` tree separates these concerns so each can be understood, tested, and modified independently. The `scripts/` directory provides composable entry points: use `run_pipeline.py` for one-shot runs, or `train.py` + `sample.py` when you want to iterate on sampling without re-training.

---

## Configuration

All parameters have sensible defaults matching the upstream gretel-synthetics library. Override them via `config/default.yaml` or CLI flags.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `embedding_dim` | Random noise vector dimension fed to the generator | `128` |
| `generator_dim` | Hidden-layer widths for the generator network | `[256, 256]` |
| `discriminator_dim` | Hidden-layer widths for the discriminator network | `[256, 256]` |
| `epochs` | Number of training epochs | `300` |
| `batch_size` | Rows per training step (must be divisible by `pac`) | `500` |
| `pac` | PacGAN group size for discriminator stability | `10` |
| `generator_lr` | Generator Adam learning rate | `0.0002` |
| `discriminator_lr` | Discriminator Adam learning rate | `0.0002` |
| `binary_encoder_cutoff` | Category cardinality above which binary encoding is used | `500` |
| `cbn_sample_size` | Max rows sampled for GMM fitting on continuous columns | `250000` |
| `conditional_vector_type` | `SINGLE_DISCRETE` (classic CTGAN) or `ANYWAY` (multi-column) | `SINGLE_DISCRETE` |
| `reconstruction_loss_coef` | Weight of reconstruction loss on conditional columns | `1.0` |
| `cuda` | Use GPU if available | `true` |
| `num_rows` | Default number of synthetic rows to generate | `1000` |

---

## Detailed Usage

### Step-by-Step Guide

**1. Prepare your data.** Place a CSV or Parquet file in `data/`. The file should have column headers and rows of tabular records.

**2. (Optional) Customize configuration.** Copy `config/default.yaml` to a new file and adjust hyperparameters. For small datasets, reduce `epochs` and `batch_size`.

**3. Train the model.**

```bash
python scripts/train.py \
    --data data/my_dataset.csv \
    --config config/default.yaml \
    --discrete-columns city status category \
    --epochs 150
```

**4. Generate synthetic data.**

```bash
python scripts/sample.py \
    --model models/actgan_model.pkl \
    --num-rows 5000 \
    --output synthetic.csv
```

**5. (Optional) Inspect results.** Compare column distributions between `data/my_dataset.csv` and `synthetic.csv` to verify quality.

### Advanced Options

| Flag | Description |
|------|-------------|
| `--discrete-columns col1 col2` | Manually specify which columns are categorical |
| `--auto-transform-datetimes` | Auto-detect datetime columns and convert to Unix timestamps |
| `--no-cuda` | Force CPU training |
| `--verbose` | Print per-epoch training loss |
| `--model-path path/to/model.pkl` | Custom save location for the trained model |

### Conditional Vector Types

- **`SINGLE_DISCRETE`** (default): Classic CTGAN conditioning -- each training step focuses on one random discrete column and category. Good general-purpose choice.
- **`ANYWAY`**: ACTGAN extension that conditions on multiple columns simultaneously. Can improve generation quality when columns have strong interdependencies.

Set via config YAML:

```yaml
conditional_vector_type: "ANYWAY"
conditional_select_column_prob: 0.5
```

---

## Development

### Running Tests

```bash
pip install pytest
pytest tests/ -v
```

### Code Style

The codebase uses type hints throughout and follows standard Python conventions. All public functions and classes have docstrings.

---

## How It Works

ACTGAN (Anyway CTGAN) extends the CTGAN architecture with:

1. **Cluster-based normalization** -- Continuous columns are modeled with a Bayesian Gaussian Mixture, capturing multimodal distributions.
2. **Binary encoding** -- High-cardinality categoricals are encoded with compact binary vectors instead of one-hot, reducing memory.
3. **PacGAN discriminator** -- Multiple samples are packed per discriminator input for training stability.
4. **Residual generator** -- Skip connections in the generator improve gradient flow.
5. **Conditional training** -- The generator learns to produce rows matching specific category conditions, ensuring minority categories are well-represented.
6. **ANYWAY conditioning** -- An optional multi-column conditioning strategy for better inter-column fidelity.

---

## References

- [gretel-synthetics repository](https://github.com/gretelai/gretel-synthetics) -- original implementation
- [CTGAN paper](https://arxiv.org/abs/1907.00503) -- "Modeling Tabular data using Conditional GAN" (Xu et al., 2019)
- [SDV (Synthetic Data Vault)](https://sdv.dev/) -- metadata detection and transformer ecosystem

---

## License

This project is provided under the Apache 2.0 License, consistent with the upstream gretel-synthetics library.
