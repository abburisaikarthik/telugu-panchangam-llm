"""A small Llama-style decoder-only transformer, written out in full.

The parts, in the order a token goes through them:

  token embedding -> N x [ RMSNorm -> attention (+RoPE) -> add,
                           RMSNorm -> SwiGLU MLP        -> add ]
                  -> RMSNorm -> output projection (shares weights with the embedding)

Differences from GPT-2, all borrowed from Llama:
  * RMSNorm instead of LayerNorm (no mean, no bias: simpler, same quality);
  * rotary position embeddings (RoPE) instead of learned positions;
  * SwiGLU feed-forward instead of GELU;
  * grouped-query attention: fewer key/value heads than query heads, which
    makes the KV cache smaller when serving;
  * no biases anywhere.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Normalise in float32 for stability, then cast back.
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return xf.type_as(x) * self.weight


def rope_tables(head_dim: int, max_len: int, theta: float) -> tuple[torch.Tensor, torch.Tensor]:
    """cos/sin tables of shape (max_len, head_dim). Pair i of each head
    rotates at frequency theta^(-2i/head_dim)."""
    inv_freq = 1.0 / theta ** (torch.arange(0, head_dim, 2).float() / head_dim)
    angles = torch.outer(torch.arange(max_len).float(), inv_freq)   # (T, head_dim/2)
    angles = torch.cat([angles, angles], dim=-1)                     # (T, head_dim)
    return angles.cos(), angles.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: (B, heads, T, head_dim). Rotates each (x1, x2) pair by its angle."""
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return (x * cos + rotated * sin).type_as(x)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        assert cfg.dim % cfg.n_heads == 0 and cfg.n_heads % cfg.n_kv_heads == 0
        self.n_heads, self.n_kv_heads, self.head_dim = cfg.n_heads, cfg.n_kv_heads, cfg.head_dim
        self.wq = nn.Linear(cfg.dim, cfg.n_heads * cfg.head_dim, bias=False)
        self.wk = nn.Linear(cfg.dim, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.wv = nn.Linear(cfg.dim, cfg.n_kv_heads * cfg.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * cfg.head_dim, cfg.dim, bias=False)
        self.dropout = cfg.dropout

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                cache: dict | None = None) -> torch.Tensor:
        B, T, _ = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        # KV cache (generation only): keep every earlier token's keys and
        # values, so each new token costs one position, not the whole prefix.
        # Supported: a prompt into an empty cache, then one token at a time.
        if cache is not None:
            if "k" in cache:
                assert T == 1, "after the prompt, feed one token at a time"
                k = torch.cat([cache["k"], k], dim=2)
                v = torch.cat([cache["v"], v], dim=2)
            cache["k"], cache["v"] = k, v
        # Each key/value head is shared by a group of query heads.
        groups = self.n_heads // self.n_kv_heads
        if groups > 1:
            k = k.repeat_interleave(groups, dim=1)
            v = v.repeat_interleave(groups, dim=1)
        # Causal: position t attends only to positions <= t.
        # A single new token may attend to everything before it.
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=T > 1, dropout_p=self.dropout if self.training else 0.0)
        return self.wo(y.transpose(1, 2).reshape(B, T, -1))


class FeedForward(nn.Module):
    """SwiGLU: w2( silu(w1 x) * w3 x )."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.w1 = nn.Linear(cfg.dim, cfg.ffn_dim, bias=False)
        self.w3 = nn.Linear(cfg.dim, cfg.ffn_dim, bias=False)
        self.w2 = nn.Linear(cfg.ffn_dim, cfg.dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.ffn = FeedForward(cfg)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.attn(self.attn_norm(x), cos, sin, cache)
        return x + self.ffn(self.ffn_norm(x))


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight
        cos, sin = rope_tables(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)
        # GPT-2 trick: shrink the layers that write into the residual stream,
        # so the stream's variance does not grow with depth.
        for name, p in self.named_parameters():
            if name.endswith("wo.weight") or name.endswith("w2.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self, non_embedding: bool = False) -> int:
        n = sum(p.numel() for p in self.parameters())
        return n - self.tok_emb.weight.numel() if non_embedding else n

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                cache: list[dict] | None = None, start_pos: int = 0):
        B, T = idx.shape
        assert start_pos + T <= self.cfg.max_seq_len, \
            f"sequence {start_pos + T} > max_seq_len {self.cfg.max_seq_len}"
        x = self.tok_emb(idx)
        cos = self.rope_cos[start_pos:start_pos + T].to(x.dtype)
        sin = self.rope_sin[start_pos:start_pos + T].to(x.dtype)
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, cache[i] if cache is not None else None)
        logits = self.lm_head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)),
                                   targets.reshape(-1), ignore_index=-1)
        return logits, loss

    def optimizer(self, lr: float, weight_decay: float, betas=(0.9, 0.95), device_type="cpu"):
        """AdamW; weight decay only on matrices, not on norms."""
        decay = [p for p in self.parameters() if p.dim() >= 2]
        no_decay = [p for p in self.parameters() if p.dim() < 2]
        groups = [{"params": decay, "weight_decay": weight_decay},
                  {"params": no_decay, "weight_decay": 0.0}]
        return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=device_type == "cuda")

    @staticmethod
    def _sample(logits: torch.Tensor, temperature: float, top_k: int | None) -> torch.Tensor:
        if temperature <= 0:
            return logits.argmax(-1, keepdim=True)
        logits = logits / temperature
        if top_k:
            kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
            logits[logits < kth] = -float("inf")
        return torch.multinomial(F.softmax(logits, dim=-1), 1)

    @torch.no_grad()
    def stream(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.8,
               top_k: int | None = 50, stop_id: int | None = None):
        """Yield new tokens one at a time (shape (B, 1)), using the KV cache:
        the prompt is processed once, then each step feeds only the newest
        token. Stops after stop_id, max_new_tokens or max_seq_len."""
        cache = [{} for _ in self.layers]
        idx = idx[:, -self.cfg.max_seq_len:]
        pos = idx.size(1)
        logits = self(idx, cache=cache)[0][:, -1, :].float()
        for step in range(max_new_tokens):
            nxt = self._sample(logits, temperature, top_k)
            yield nxt
            if stop_id is not None and (nxt == stop_id).all():
                return
            if step == max_new_tokens - 1 or pos >= self.cfg.max_seq_len:
                return
            logits = self(nxt, cache=cache, start_pos=pos)[0][:, -1, :].float()
            pos += 1

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.8,
                 top_k: int | None = 50, stop_id: int | None = None,
                 use_cache: bool = True) -> torch.Tensor:
        """Sample tokens and return idx with them appended. With the KV cache
        (see stream) generation stops at max_seq_len; without it, the whole
        sequence is re-run every step and the oldest tokens are dropped."""
        if use_cache:
            idx = idx[:, -self.cfg.max_seq_len:]
            new = list(self.stream(idx, max_new_tokens, temperature, top_k, stop_id))
            return torch.cat([idx, *new], dim=1) if new else idx
        for _ in range(max_new_tokens):
            logits = self(idx[:, -self.cfg.max_seq_len:])[0][:, -1, :].float()
            nxt = self._sample(logits, temperature, top_k)
            idx = torch.cat([idx, nxt], dim=1)
            if stop_id is not None and (nxt == stop_id).all():
                break
        return idx
