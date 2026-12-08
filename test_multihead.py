
import torch
from models.attention import MultiHeadAttention

device = "mps" if torch.backends.mps.is_available() else "cpu"

batch_size = 64
block_size = 128
embed_size = 128
num_heads = 4
head_size = 32

x = torch.randn(
    batch_size,
    block_size,
    embed_size
).to(device)

model = MultiHeadAttention(
    embed_size,
    num_heads,
    head_size,
    block_size
).to(device)

output = model(x)

print("Input shape:", x.shape)
print("Number of heads:", num_heads)
print("Output shape:", output.shape)
print("Device:", device)

