import os
import torch

from model import GPTLanguageModel

CHECKPOINT_PATH = os.path.join(os.path.dirname(__file__), "..", "checkpoint.pt")

_model = None
_stoi = None
_itos = None
_block_size = None


def load_model(checkpoint_path: str = CHECKPOINT_PATH, device: str = "cpu"):
    """Loads the trained checkpoint once. Called lazily on first use so
    importing this module doesn't require a checkpoint to already exist."""
    global _model, _stoi, _itos, _block_size

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    hp = checkpoint["hyperparams"]

    model = GPTLanguageModel(
        vocab_size=checkpoint["vocab_size"],
        n_embd=hp["n_embd"],
        n_head=hp["n_head"],
        n_layer=hp["n_layer"],
        block_size=hp["block_size"],
        dropout=hp["dropout"],
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    _model = model
    _stoi = checkpoint["stoi"]
    _itos = checkpoint["itos"]
    _block_size = hp["block_size"]
    return model


def generate_text(prompt: str, max_new_tokens: int = 300, device: str = "cpu") -> str:
    """Continues `prompt` using the trained model. Raises ValueError if the
    prompt contains a character the model's vocabulary has never seen
    (the char-level tokenizer has no "unknown token" fallback)."""
    if _model is None:
        load_model(device=device)

    unknown = set(prompt) - set(_stoi.keys())
    if unknown:
        raise ValueError(f"prompt contains characters outside the model's vocabulary: {sorted(unknown)!r}")

    if prompt == "":
        # generate() needs at least one starting token; fall back to newline
        prompt = "\n"

    ids = [_stoi[ch] for ch in prompt]
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    out_ids = _model.generate(idx, max_new_tokens=max_new_tokens)[0].tolist()
    return "".join(_itos[i] for i in out_ids)


if __name__ == "__main__":
    load_model()
    print(generate_text("ROMEO:", max_new_tokens=200))
