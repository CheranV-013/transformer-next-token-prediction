
import torch
from models.transformer import TransformerBlock

device = "mps" if torch.backends.mps.is_available() else "cpu"

batch_size = 64
block_size = 128
embed_size = 128
num_heads = 4

x = torch.randn(
    batch_size,
    block_size,
    embed_size
).to(device)

model = TransformerBlock(
    embed_size,
    num_heads,
    block_size
).to(device)

output = model(x)

print("Input shape:", x.shape)
print("Output shape:", output.shape)
print("Device:", device)
