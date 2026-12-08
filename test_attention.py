
import torch
from models.attention import SelfAttention

device = "mps" if torch.backends.mps.is_available() else "cpu"

batch_size = 64
block_size = 128
embed_size = 128
head_size = 32

x = torch.randn(batch_size, block_size, embed_size).to(device)

attention = SelfAttention(
    embed_size,
    head_size,
    block_size
).to(device)

output = attention(x)

print("Input shape:", x.shape)
print("Attention output shape:", output.shape)
print("Device:", device)
