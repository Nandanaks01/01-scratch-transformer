import os
import torch

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "input.txt")


def load_text(path: str = DATA_PATH) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def build_vocab(text: str):
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    return chars, stoi, itos


def encode(text: str, stoi: dict) -> list[int]:
    return [stoi[ch] for ch in text]


def decode(ids: list[int], itos: dict) -> str:
    return "".join(itos[i] for i in ids)


def train_val_split(data: torch.Tensor, val_fraction: float = 0.1):
    n = int(len(data) * (1 - val_fraction))
    return data[:n], data[n:]


def get_batch(data: torch.Tensor, block_size: int, batch_size: int, device: str = "cpu"):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + 1 + block_size] for i in ix])
    return x.to(device), y.to(device)


if __name__ == "__main__":
    text = load_text()
    chars, stoi, itos = build_vocab(text)
    print(f"corpus length: {len(text):,} characters")
    print(f"vocab size: {len(chars)}")
    print(f"vocab: {''.join(chars)!r}")

    data = torch.tensor(encode(text, stoi), dtype=torch.long)
    train_data, val_data = train_val_split(data)
    print(f"train tokens: {len(train_data):,}, val tokens: {len(val_data):,}")

    xb, yb = get_batch(train_data, block_size=8, batch_size=4)
    print("\nexample batch (block_size=8, batch_size=4):")
    print("inputs:\n", xb)
    print("targets:\n", yb)
