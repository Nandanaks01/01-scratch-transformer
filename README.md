# Scratch Transformer

A GPT-style transformer language model implemented from scratch in PyTorch —
no `transformers` library, no pretrained weights, no `nn.MultiheadAttention`.
Every component (tokenizer, self-attention, transformer block, training
loop) is hand-implemented to demonstrate a working understanding of how
LLMs actually function internally, not just how to call one via an API.

Trained on the [tiny-shakespeare](https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt)
corpus (1.1M characters) at character level, on CPU only (no GPU used).

## Architecture

```
tokens ─▶ token embedding ─┐
                            ├─▶ add ─▶ [ Block × N_LAYER ] ─▶ LayerNorm ─▶ Linear ─▶ logits
positions ─▶ position embedding ─┘

Block:
  x = x + MultiHeadAttention(LayerNorm(x))   # gather context from other tokens
  x = x + FeedForward(LayerNorm(x))          # per-token processing

MultiHeadAttention: N_HEAD parallel Head modules, concatenated + projected
Head: causal scaled dot-product attention (Q, K, V from learned linear
      projections; lower-triangular mask blocks attending to future tokens)
```

Implemented in [`src/model.py`](src/model.py):
- `Head` — single self-attention head (Q/K/V projections, scaled dot-product,
  causal masking, softmax)
- `MultiHeadAttention` — N heads in parallel, concatenated and projected
- `FeedForward` — per-token 2-layer MLP (4x hidden expansion)
- `Block` — attention + feedforward, each wrapped in a pre-norm residual
  connection
- `GPTLanguageModel` — token + positional embeddings, N stacked blocks,
  final projection to vocabulary logits
- `BigramLanguageModel` — a zero-context baseline (predicts next character
  using only the current character), kept for comparison

## Results

| Model | Params | Context (tokens) | Final train loss | Final val loss |
|---|---|---|---|---|
| Bigram baseline (no attention) | 4,225 | 1 | 2.46 | 2.49 |
| Full GPT (4 layers, 4 heads) | 209,729 | 32 | **1.85** | **1.96** |

Random-guess loss over a 65-character vocabulary is `ln(65) ≈ 4.17`, so both
models learn real structure — but giving the model access to prior context
via attention (rather than only the current character) cuts loss by ~25%
and produces qualitatively different output.

**Bigram baseline sample** (no memory beyond 1 character):
```
LIZAntaitoupis!
BENIngt,
N tiel, serhe hill: h wous sal ayolf sthereeyowoulour: horgonof m
```

**Full GPT sample** (32-token attention context):
```
ELOND:
Tim! you anlo, host bich herrachern'bly ppearany'd in uncentaross onew,
Thy whoshal beesoon himp and a ming.

BUKE YOH:
Gig, I shall hath gows good.
```

The attention model correctly learns Shakespeare-script structure
(character names in caps followed by a colon, line breaks between speakers)
and produces plausible English word-*shapes* and contraction patterns,
despite still being character-level and too small to spell real words
reliably. This is the expected qualitative signature of attention working:
it did not just memorize likelier single-character transitions, it learned
positional/structural patterns that a 1-character-context model cannot
represent at all.

Note: at the final checkpoint, train loss (1.85) and val loss (1.96) had
started to diverge slightly — an early mild-overfitting signal. `dropout`
is currently `0.0`; the straightforward next lever is enabling dropout
and/or early stopping if training were extended further.

## What I'd change at 10x scale

- **Tokenizer:** swap character-level for byte-pair encoding (subword) —
  shorter sequences for the same text, and no out-of-vocabulary problem.
- **Positional encoding:** learned absolute position embeddings are capped
  at `block_size`; rotary embeddings (RoPE) generalize to longer sequences
  than trained on.
- **Compute:** this ran on CPU in ~8 minutes at 210K params. Scaling to
  even a small real model (tens of millions of params) requires GPU
  training — the natural next step (see the inference-optimization project
  in this portfolio) covers quantization and batching for serving models
  at that scale efficiently.
- **Attention:** at longer context lengths, naive attention's O(n²) cost
  in sequence length becomes the bottleneck — flash attention / kernel
  fusion is the standard production fix.

## Web app

A small FastAPI + browser UI sits on top of the trained checkpoint, so the
model is something you can actually type into rather than only read
terminal output from.

![Scratch Transformer web UI](docs/webapp-screenshot.png)

Type any prompt (using only characters the model's vocabulary knows —
letters, basic punctuation, space, newline) and it streams back a
continuation using the exact same `generate()` method used during
training, just conditioned on your prompt instead of a blank seed.

## Project structure

```
01-scratch-transformer/
├── data/
│   └── input.txt          # tiny-shakespeare corpus
├── static/
│   └── index.html          # browser UI (prompt box + output)
├── src/
│   ├── data.py              # tokenizer, train/val split, batching
│   ├── model.py              # Head, MultiHeadAttention, FeedForward, Block, GPTLanguageModel
│   ├── train.py              # training loop, evaluation, checkpointing, generation
│   ├── inference.py          # loads checkpoint.pt, prompt-conditioned generation
│   └── app.py                 # FastAPI backend (POST /generate, serves the UI)
├── checkpoint.pt            # trained weights (~950KB)
├── requirements.txt
└── README.md
```

## Running it

```bash
python -m venv venv
venv\Scripts\activate       # Windows
pip install -r requirements.txt
cd src
python train.py              # trains from scratch, ~8 min on CPU, saves checkpoint.pt
```

To use the already-trained checkpoint via the web app instead of retraining:

```bash
cd src
uvicorn app:app --reload
# open http://127.0.0.1:8000
```
