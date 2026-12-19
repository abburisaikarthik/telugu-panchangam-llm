"""The tokenizer design. Training fills in the vocabulary; everything else
(how text is split, special tokens) is fixed here.

Byte-level BPE, the same family as GPT-2/GPT-4/Llama 3:
  * Every possible byte is in the base vocabulary, so any text can be
    encoded: nothing ever becomes <unk>.
  * Merges learned from our Telugu-heavy corpus turn frequent byte
    sequences (Telugu syllables, whole words) into single tokens.

Pre-tokenization (text is cut into chunks before BPE; merges never cross a
chunk boundary). This is where Telugu needs care:
  * GPT-2's rule keeps runs of \\p{L} (letters) together. Telugu vowel signs
    and the virama (ా ి ు ్ ...) are \\p{M} (marks), so GPT-2 cuts every
    Telugu word apart at each sign. We keep letters, marks and the
    zero-width (non-)joiner together.
  * Each digit is its own chunk, so times and dates are copied digit by
    digit. That matters for an assistant whose answers are times.
"""

from __future__ import annotations

from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, models, normalizers, pre_tokenizers

SPLIT_PATTERN = (
    r" ?[\p{L}\p{M}\u200c\u200d]+"          # words, Telugu-safe
    r"| ?\p{N}"                              # one digit at a time
    r"| ?[^\s\p{L}\p{M}\p{N}\u200c\u200d]+"  # punctuation / symbols
    r"|\s+(?!\S)|\s+"                        # whitespace
)

# Fixed ids 0..15. Reserved slots let later stages add tokens without
# changing the vocabulary size (and so without resizing the model).
SPECIAL_TOKENS = [
    "<|pad|>", "<|bos|>", "<|eos|>",
    "<|system|>", "<|user|>", "<|assistant|>",
    "<|tool_call|>", "<|tool_result|>", "<|end|>",
] + [f"<|reserved_{i}|>" for i in range(7)]


def build_empty_tokenizer() -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(SPLIT_PATTERN), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    return tok


def load_tokenizer(path: str | Path) -> Tokenizer:
    return Tokenizer.from_file(str(path))
