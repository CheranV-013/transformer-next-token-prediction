
import torch
import torch.nn as nn


from models.transformer import TransformerBlock


class LanguageModel(nn.Module):

    def __init__(
        self,
        vocab_size,
        embed_size,
        block_size,
        num_heads,
        num_layers
    ):
        super().__init__()

        self.embedding = EmbeddingLayer(
            vocab_size,
            embed_size,
            block_size
        )

        self.blocks = nn.Sequential(*[
            TransformerBlock(
                embed_size,
                num_heads,
                block_size
            )
            for _ in range(num_layers)
        ])

        self.ln_final = nn.LayerNorm(embed_size)

        self.lm_head = nn.Linear(
            embed_size,
            vocab_size
        )

    def forward(self, x):

        x = self.embedding(x)

        x = self.blocks(x)

        x = self.ln_final(x)

        logits = self.lm_head(x)

        return logits

class EmbeddingLayer(nn.Module):

    def __init__(self, vocab_size, embed_size, block_size):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size,
            embed_size
        )

        self.position_embedding = nn.Embedding(
            block_size,
            embed_size
        )

    def forward(self, x):

        B, T = x.shape

        token_embeddings = self.token_embedding(x)

        positions = torch.arange(T, device=x.device)

        position_embeddings = self.position_embedding(positions)

        output = token_embeddings + position_embeddings

        return output
