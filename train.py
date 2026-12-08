
import torch
import torch.nn as nn
from models.language_model import LanguageModel
from utils.tokenizer import CharTokenizer
from utils.dataset import split_data, get_batch, block_size, batch_size

with open("dataset/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

tokenizer = CharTokenizer(text)

data = torch.tensor(
    tokenizer.encode(text),
    dtype=torch.long
)

train_data, val_data = split_data(data)

device = "mps" if torch.backends.mps.is_available() else "cpu"

vocab_size = tokenizer.vocab_size
embed_size = 128
num_heads = 4
num_layers = 3
learning_rate = 3e-4
max_iters = 3000
eval_interval = 300
eval_iters = 50

model = LanguageModel(
    vocab_size,
    embed_size,
    block_size,
    num_heads,
    num_layers
).to(device)

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=learning_rate
)


@torch.no_grad()
def estimate_loss():

    model.eval()

    results = {}

    for split, dataset in [
        ("train", train_data),
        ("val", val_data)
    ]:

        losses = []

        for _ in range(eval_iters):

            x, y = get_batch(dataset, device)

            logits = model(x)

            loss = nn.functional.cross_entropy(
                logits.view(-1, vocab_size),
                y.view(-1)
            )

            losses.append(loss.item())

        results[split] = sum(losses) / len(losses)

    model.train()

    return results


for iteration in range(max_iters):

    if iteration % eval_interval == 0:

        losses = estimate_loss()

        print(
            f"Step {iteration}: "
            f"Train Loss {losses['train']:.4f}, "
            f"Validation Loss {losses['val']:.4f}"
        )

    x, y = get_batch(train_data, device)

    logits = model(x)

    loss = nn.functional.cross_entropy(
        logits.view(-1, vocab_size),
        y.view(-1)
    )

    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    optimizer.step()


torch.save(model.state_dict(), "models/model.pth")
torch.save(tokenizer.stoi, "models/tokenizer.pth")

print("\nTraining completed!")
print("Model saved successfully!")
