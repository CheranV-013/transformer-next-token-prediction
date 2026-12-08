
# Transformer-Based Next-Token Prediction Model

## Project Overview

Development of a character-level next-token prediction model using a decoder-only Transformer architecture built from scratch using Python and PyTorch.

The model learns language patterns from the Tiny Shakespeare dataset and generates text character by character.

## Technologies Used

- Python
- PyTorch
- NumPy
- Matplotlib
- Apple MPS GPU Acceleration

## Model Architecture

- Character-Level Tokenization
- Token Embeddings
- Positional Embeddings
- Causal Self-Attention
- Multi-Head Self-Attention
- Feed Forward Network
- Layer Normalization
- Residual Connections
- Transformer Blocks

## Model Configuration

| Parameter | Value |
|---|---:|
| Vocabulary Size | 65 |
| Embedding Dimension | 128 |
| Attention Heads | 4 |
| Transformer Blocks | 3 |
| Block Size | 128 |
| Batch Size | 64 |
| Model Parameters | 627,009 |
| Training Iterations | 3,000 |

## Training Results

| Metric | Initial | Final Logged |
|---|---:|---:|
| Training Loss | 4.3061 | 1.6666 |
| Validation Loss | 4.3099 | 1.8422 |

## Current Progress

- [x] Dataset preparation
- [x] Character tokenizer
- [x] Self-attention
- [x] Multi-head attention
- [x] Feed Forward Network
- [x] Transformer Block
- [x] Token and positional embeddings
- [x] Complete language model
- [x] Model training
- [x] Text generation
- [x] Manual prompt testing
- [ ] Checkpoint-based training
- [ ] Model optimization
- [ ] Interactive interface

## How to Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Train the model:

```bash
python train.py
```

Generate text:

```bash
python generate.py
```

## Dataset

Tiny Shakespeare dataset.

## Project Status

Working prototype – model training and autoregressive text generation successfully implemented.
