
import torch
import torch.nn as nn


class FeedForward(nn.Module):

    def __init__(self, embed_size):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(embed_size, 4 * embed_size),
            nn.ReLU(),
            nn.Linear(4 * embed_size, embed_size)
        )

    def forward(self, x):
        return self.network(x)

from models.attention import MultiHeadAttention


class TransformerBlock(nn.Module):

    def __init__(self, embed_size, num_heads, block_size):
        super().__init__()

        head_size = embed_size // num_heads

        self.attention = MultiHeadAttention(
            embed_size,
            num_heads,
            head_size,
            block_size
        )

        self.feed_forward = FeedForward(embed_size)

        self.ln1 = nn.LayerNorm(embed_size)
        self.ln2 = nn.LayerNorm(embed_size)

    def forward(self, x):

        x = x + self.attention(self.ln1(x))

        x = x + self.feed_forward(self.ln2(x))

        return x
