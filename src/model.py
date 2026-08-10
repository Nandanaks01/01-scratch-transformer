import torch
import torch.nn as nn
from torch.nn import functional as F


class Head(nn.Module):
    """One self-attention head.

    Every token produces a Query (what it's looking for), a Key (what it
    contains, for others to match against), and a Value (what it actually
    contributes if attended to). Affinity between token i and token j is
    Q_i . K_j; those affinities become attention weights via softmax, and
    the output is a weighted blend of Values — each token's new vector is
    "a mix of the tokens it decided were relevant".
    """

    def __init__(self, n_embd: int, head_size: int, block_size: int, dropout: float = 0.0):
        super().__init__()
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd, head_size, bias=False)
        self.value = nn.Linear(n_embd, head_size, bias=False)
        # not a parameter, but must move with the module (.to(device)) and
        # be saved/loaded correctly, so it's registered as a buffer
        self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        b, t, c = x.shape
        k = self.key(x)    # (b, t, head_size)
        q = self.query(x)  # (b, t, head_size)
        v = self.value(x)  # (b, t, head_size)

        # affinities, scaled so large head_size doesn't push softmax into
        # near-one-hot territory (which would kill gradients)
        wei = q @ k.transpose(-2, -1) * (k.shape[-1] ** -0.5)  # (b, t, t)
        # causal mask: token i can't attend to tokens j > i (the future) —
        # this is what makes it match the next-token training targets
        wei = wei.masked_fill(self.tril[:t, :t] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        return wei @ v  # (b, t, head_size)


class MultiHeadAttention(nn.Module):
    """Several Heads run in parallel on the same input, each learning its
    own Q/K/V weights (so each can specialize in a different kind of
    relationship). Outputs are concatenated side by side, then passed
    through one more linear layer to let the heads' findings mix together.
    """

    def __init__(self, num_heads: int, n_embd: int, head_size: int, block_size: int, dropout: float = 0.0):
        super().__init__()
        self.heads = nn.ModuleList([
            Head(n_embd, head_size, block_size, dropout) for _ in range(num_heads)
        ])
        self.proj = nn.Linear(head_size * num_heads, n_embd)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor):
        out = torch.cat([h(x) for h in self.heads], dim=-1)  # (b, t, head_size * num_heads)
        return self.dropout(self.proj(out))  # (b, t, n_embd)


class FeedForward(nn.Module):
    """Per-token MLP applied after attention.

    Attention lets tokens exchange information; this is where the model
    actually "thinks" about what it gathered — a plain 2-layer network
    applied independently to each token's vector. The 4x expansion in the
    hidden layer is the same ratio the original Transformer paper used.
    """

    def __init__(self, n_embd: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor):
        return self.net(x)


class Block(nn.Module):
    """One transformer block: attention, then feedforward, each wrapped
    in a residual connection and preceded by layer normalization
    (the "pre-norm" arrangement used by GPT-style models).
    """

    def __init__(self, n_embd: int, num_heads: int, block_size: int, dropout: float = 0.0):
        super().__init__()
        head_size = n_embd // num_heads
        self.sa = MultiHeadAttention(num_heads, n_embd, head_size, block_size, dropout)
        self.ffwd = FeedForward(n_embd, dropout)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x: torch.Tensor):
        # residual ("+x"): the layer learns a correction/update to add
        # onto x, rather than having to reconstruct all of x from scratch.
        # This is what makes stacking many blocks trainable without the
        # gradient signal vanishing on the way back through the network.
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class BigramLanguageModel(nn.Module):
    """Predicts the next token using only the current token.

    The embedding table IS the model: table[token_id] is a vector of
    logits (unnormalized scores) over what the next token should be.
    No context beyond the current token is used.
    """

    def __init__(self, vocab_size: int):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        # idx, targets: (batch, time) tensors of token ids
        logits = self.token_embedding_table(idx)  # (batch, time, vocab_size)

        loss = None
        if targets is not None:
            b, t, v = logits.shape
            loss = F.cross_entropy(logits.view(b * t, v), targets.view(b * t))

        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int):
        for _ in range(max_new_tokens):
            logits, _ = self(idx)
            logits = logits[:, -1, :]  # only the last time step matters here
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx


class GPTLanguageModel(nn.Module):
    """Token embedding + positional embedding, N stacked transformer
    Blocks, then a final linear layer projecting back to vocab-size
    logits. Structurally this is the actual GPT architecture — just
    tiny (a handful of blocks/heads instead of dozens, char-level
    instead of BPE).
    """

    def __init__(self, vocab_size: int, n_embd: int, n_head: int, n_layer: int,
                 block_size: int, dropout: float = 0.0):
        super().__init__()
        self.block_size = block_size
        self.token_embedding_table = nn.Embedding(vocab_size, n_embd)
        self.position_embedding_table = nn.Embedding(block_size, n_embd)
        self.blocks = nn.Sequential(*[
            Block(n_embd, n_head, block_size, dropout) for _ in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(n_embd)  # final norm before the output layer
        self.lm_head = nn.Linear(n_embd, vocab_size)  # projects back to vocab-size scores

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None):
        b, t = idx.shape

        tok_emb = self.token_embedding_table(idx)  # (b, t, n_embd) — "what" each token is
        pos_emb = self.position_embedding_table(torch.arange(t, device=idx.device))  # (t, n_embd) — "where" each position is
        x = tok_emb + pos_emb  # (b, t, n_embd), pos_emb broadcasts across the batch

        x = self.blocks(x)   # (b, t, n_embd)
        x = self.ln_f(x)     # (b, t, n_embd)
        logits = self.lm_head(x)  # (b, t, vocab_size)

        loss = None
        if targets is not None:
            b, t, v = logits.shape
            loss = F.cross_entropy(logits.view(b * t, v), targets.view(b * t))

        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int):
        for _ in range(max_new_tokens):
            # attention's tril mask is only block_size x block_size, so we
            # can never feed in more context than that — crop if needed
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx
