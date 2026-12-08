
import torch
from models.language_model import LanguageModel

device = "mps" if torch.backends.mps.is_available() else "cpu"

batch_size = 64
block_size = 128
vocab_size = 65
embed_size = 128
num_heads = 4
num_layers = 3

x = torch.randint(
    0,
    vocab_size,
    (batch_size, block_size)
).to(device)

model = LanguageModel(
    vocab_size,
    embed_size,
    block_size,
    num_heads,
    num_layers
).to(device)

logits = model(x)

print("Input shape:", x.shape)
print("Logits shape:", logits.shape)
print("Model parameters:", sum(p.numel() for p in model.parameters()))
print("Device:", device)
