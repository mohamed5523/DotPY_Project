"""
Session 2 · DotPy LLM Track
Scaled dot-product & multi-head attention from scratch in PyTorch.
Then a minimal single-block Transformer encoder.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


# ------------------------------------------------------------------
# 1. Scaled dot-product attention
# ------------------------------------------------------------------
def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Q, K, V shapes: (batch, heads, seq, d_head)
    Returns:       (batch, heads, seq, d_head)  and the attention weights.
    """
    d_k = Q.size(-1)
    # scores[..., i, j] = how much token i attends to token j
    scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(mask == 0, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    out = torch.matmul(weights, V)
    return out, weights


# ------------------------------------------------------------------
# 2. Multi-head attention
# ------------------------------------------------------------------
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        # one projection per Q/K/V (implemented as one Linear each)
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def split_heads(self, x):
        B, T, _ = x.shape
        return x.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

    def forward(self, x, mask=None):
        B, T, _ = x.shape
        Q = self.split_heads(self.W_q(x))
        K = self.split_heads(self.W_k(x))
        V = self.split_heads(self.W_v(x))
        out, weights = scaled_dot_product_attention(Q, K, V, mask)
        # merge heads back
        out = out.transpose(1, 2).contiguous().view(B, T, self.d_model)
        return self.W_o(out), weights


# ------------------------------------------------------------------
# 3. A single Transformer encoder block
# ------------------------------------------------------------------
class EncoderBlock(nn.Module):
    def __init__(self, d_model=64, n_heads=4, d_ff=128, dropout=0.1):
        super().__init__()
        self.attn = MultiHeadAttention(d_model, n_heads)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Linear(d_ff, d_model),
        )
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        # pre-norm variant used in modern LLMs
        a, _ = self.attn(self.ln1(x), mask)
        x = x + self.drop(a)
        x = x + self.drop(self.ff(self.ln2(x)))
        return x


# ------------------------------------------------------------------
# 4. Positional encoding (sinusoidal, from the original paper)
# ------------------------------------------------------------------
def sinusoidal_positions(seq_len, d_model):
    pe = torch.zeros(seq_len, d_model)
    pos = torch.arange(seq_len).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2) * -(math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


# ------------------------------------------------------------------
# 5. Quick sanity check
# ------------------------------------------------------------------
if __name__ == "__main__":
    torch.manual_seed(0)
    B, T, D = 2, 5, 64
    x = torch.randn(B, T, D)
    x = x + sinusoidal_positions(T, D)  # add position info
    block = EncoderBlock(d_model=D, n_heads=4)
    y = block(x)
    print("input:", x.shape, "output:", y.shape)

    # Inspect an attention pattern
    attn = MultiHeadAttention(D, 4)
    _, weights = attn(x)
    print("attention weights per head:", weights.shape)  # (B, heads, T, T)
    print("attention row 0 head 0:", weights[0, 0, 0].detach().numpy())
