import os
import torch

from data import load_text, build_vocab, encode, decode, train_val_split, get_batch
from model import GPTLanguageModel

torch.manual_seed(1337)

# hyperparameters
BLOCK_SIZE = 32     # how many tokens of context the model can see
BATCH_SIZE = 16
N_EMBD = 64         # size of each token's vector representation
N_HEAD = 4          # attention heads per block
N_LAYER = 4         # number of stacked transformer blocks
DROPOUT = 0.0
MAX_STEPS = 5000
EVAL_INTERVAL = 500
EVAL_ITERS = 200
LEARNING_RATE = 3e-4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT_PATH = os.path.join(os.path.dirname(__file__), "..", "checkpoint.pt")


@torch.no_grad()
def estimate_loss(model, train_data, val_data):
    """Average loss over EVAL_ITERS batches — a single batch's loss is noisy,
    this gives a stable number to actually compare across steps."""
    out = {}
    model.eval()
    for split, data in [("train", train_data), ("val", val_data)]:
        losses = torch.zeros(EVAL_ITERS)
        for k in range(EVAL_ITERS):
            xb, yb = get_batch(data, BLOCK_SIZE, BATCH_SIZE, DEVICE)
            _, loss = model(xb, yb)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def main():
    text = load_text()
    chars, stoi, itos = build_vocab(text)
    vocab_size = len(chars)

    data = torch.tensor(encode(text, stoi), dtype=torch.long)
    train_data, val_data = train_val_split(data)

    model = GPTLanguageModel(
        vocab_size=vocab_size,
        n_embd=N_EMBD,
        n_head=N_HEAD,
        n_layer=N_LAYER,
        block_size=BLOCK_SIZE,
        dropout=DROPOUT,
    ).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    print(f"device: {DEVICE}, vocab_size: {vocab_size}, params: {sum(p.numel() for p in model.parameters()):,}")

    for step in range(MAX_STEPS):
        if step % EVAL_INTERVAL == 0 or step == MAX_STEPS - 1:
            losses = estimate_loss(model, train_data, val_data)
            print(f"step {step:5d} | train loss {losses['train']:.4f} | val loss {losses['val']:.4f}")

        xb, yb = get_batch(train_data, BLOCK_SIZE, BATCH_SIZE, DEVICE)
        _, loss = model(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    torch.save({
        "model_state_dict": model.state_dict(),
        "vocab_size": vocab_size,
        "stoi": stoi,
        "itos": itos,
        "hyperparams": {
            "n_embd": N_EMBD, "n_head": N_HEAD, "n_layer": N_LAYER,
            "block_size": BLOCK_SIZE, "dropout": DROPOUT,
        },
    }, CHECKPOINT_PATH)
    print(f"\nsaved checkpoint to {CHECKPOINT_PATH}")

    print("\n--- sample generation ---")
    context = torch.zeros((1, 1), dtype=torch.long, device=DEVICE)
    generated = model.generate(context, max_new_tokens=500)[0].tolist()
    print(decode(generated, itos))


if __name__ == "__main__":
    main()
