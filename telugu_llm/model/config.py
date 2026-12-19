"""Model sizes. All are the same Llama-style architecture, only wider/deeper.

Rough parameter counts with the 16k tokenizer (embedding tied with output):

    tiny    ~10M   dim 256, 8 layers    -> trains in under an hour on a laptop GPU
    small   ~44M   dim 512, 12 layers   -> overnight
    base   ~123M   dim 768, 16 layers   -> days locally; cheap rented GPU instead

"Chinchilla" rule of thumb: about 20 training tokens per parameter.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 16384
    dim: int = 256
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 4          # grouped-query attention: fewer key/value heads
    ffn_dim: int = 704           # SwiGLU hidden size, ~8/3 * dim, multiple of 64
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0
    tie_embeddings: bool = True

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS: dict[str, ModelConfig] = {
    "tiny": ModelConfig(dim=256, n_layers=8, n_heads=8, n_kv_heads=4, ffn_dim=704,
                        max_seq_len=512),
    "small": ModelConfig(dim=512, n_layers=12, n_heads=8, n_kv_heads=4, ffn_dim=1408,
                         max_seq_len=1024),
    "base": ModelConfig(dim=768, n_layers=16, n_heads=12, n_kv_heads=4, ffn_dim=2304,
                        max_seq_len=1024),
}
