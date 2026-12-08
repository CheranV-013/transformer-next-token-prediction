
import torch
from models.language_model import LanguageModel
from utils.tokenizer import CharTokenizer
from utils.dataset import block_size

with open("dataset/input.txt", "r", encoding="utf-8") as f:
    text = f.read()

tokenizer = CharTokenizer(text)

device = "mps" if torch.backends.mps.is_available() else "cpu"

model = LanguageModel(
    vocab_size=tokenizer.vocab_size,
    embed_size=128,
    block_size=block_size,
    num_heads=4,
    num_layers=3
).to(device)

model.load_state_dict(
    torch.load("models/model.pth", map_location=device)
)

model.eval()

start_text = input("Enter your starting text: ")

if not start_text:
    start_text = "First Citizen:"

if any(ch not in tokenizer.stoi for ch in start_text):
    print("Error: Input contains unsupported characters.")
    exit()

context = torch.tensor(
    [tokenizer.encode(start_text)],
    dtype=torch.long,
    device=device
)

temperature = 0.8
top_k = 10
max_new_tokens = 500

with torch.no_grad():

    for _ in range(max_new_tokens):

        idx_cond = context[:, -block_size:]

        logits = model(idx_cond)

        logits = logits[:, -1, :]

        logits = logits / temperature

        values, indices = torch.topk(logits, top_k)

        filtered_logits = torch.full_like(
            logits,
            float("-inf")
        )

        filtered_logits.scatter_(
            1,
            indices,
            values
        )

        probabilities = torch.softmax(
            filtered_logits,
            dim=-1
        )

        next_token = torch.multinomial(
            probabilities,
            num_samples=1
        )

        context = torch.cat(
            (context, next_token),
            dim=1
        )

generated_text = tokenizer.decode(
    context[0].cpu().tolist()
)

print("\nGenerated Text:\n")
print(generated_text)

print("\nGeneration Settings:")
print("Temperature:", temperature)
print("Top-K:", top_k)
print("Generated characters:", max_new_tokens)
print("Device:", device)
