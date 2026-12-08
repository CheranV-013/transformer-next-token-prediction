
import torch
from models.language_model import EmbeddingLayer

device = "mps" if torch.backends.mps.is_available() else "cpu"

batch_size = 64
block_size = 128
vocab_size = 65
embed_size = 128

x = torch.randint(
    0,
    vocab_size,
    (batch_size, block_size)
).to(device)

model = EmbeddingLayer(
    vocab_size,
    embed_size,
    block_size
).to(device)

output = model(x)

print("Input shape:", x.shape)
print("Embedding output shape:", output.shape)
print("Device:", device)
