"""The model: shapes, causality, RoPE, parameter counts, and that it can learn."""

import math

import pytest

torch = pytest.importorskip("torch")

from telugu_llm.model import PRESETS, ModelConfig, Transformer  # noqa: E402
from telugu_llm.model.model import apply_rope, rope_tables  # noqa: E402
from telugu_llm.pretrain.train import lr_at  # noqa: E402

TINY = ModelConfig(vocab_size=97, dim=32, n_layers=2, n_heads=4, n_kv_heads=2,
                   ffn_dim=64, max_seq_len=16)


def test_shapes_and_loss_at_init():
    torch.manual_seed(0)
    m = Transformer(TINY)
    x = torch.randint(0, 97, (3, 16))
    y = torch.randint(0, 97, (3, 16))
    logits, loss = m(x, y)
    assert logits.shape == (3, 16, 97)
    # An untrained model should be close to uniform: loss ~ ln(vocab).
    # (Targets must be unrelated to inputs: with tied embeddings an untrained
    # model already leans towards repeating its input token.)
    assert abs(loss.item() - math.log(97)) < 0.3


def test_causal_future_tokens_do_not_change_the_past():
    torch.manual_seed(0)
    m = Transformer(TINY).eval()
    x = torch.randint(0, 97, (1, 16))
    y = x.clone()
    y[0, 10:] = (y[0, 10:] + 1) % 97
    with torch.no_grad():
        a, b = m(x)[0], m(y)[0]
    assert torch.allclose(a[0, :10], b[0, :10], atol=1e-5)
    assert not torch.allclose(a[0, 10:], b[0, 10:], atol=1e-5)


def test_rope_preserves_length_and_is_relative():
    cos, sin = rope_tables(8, 32, 10000.0)
    q = torch.randn(1, 1, 1, 8)
    k = torch.randn(1, 1, 1, 8)
    rq = lambda p: apply_rope(q, cos[p:p + 1], sin[p:p + 1])
    rk = lambda p: apply_rope(k, cos[p:p + 1], sin[p:p + 1])
    assert torch.allclose(rq(5).norm(), q.norm(), atol=1e-5)
    # The q.k score depends only on the distance between positions.
    s1 = (rq(7) * rk(3)).sum()
    s2 = (rq(20) * rk(16)).sum()
    assert torch.allclose(s1, s2, atol=1e-4)


def test_embedding_is_tied():
    m = Transformer(TINY)
    assert m.lm_head.weight is m.tok_emb.weight


@pytest.mark.parametrize("name, low, high", [("tiny", 9e6, 12e6), ("small", 42e6, 52e6),
                                             ("base", 115e6, 135e6)])
def test_preset_sizes(name, low, high):
    with torch.device("meta"):
        n = Transformer(PRESETS[name]).num_params()
    assert low < n < high, n


def test_overfits_one_batch():
    torch.manual_seed(0)
    m = Transformer(TINY)
    opt = m.optimizer(3e-3, 0.0)
    x = torch.randint(0, 97, (4, 16))
    for _ in range(150):
        loss = m(x[:, :-1], x[:, 1:])[1]
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5


def test_generate_appends_tokens():
    torch.manual_seed(0)
    m = Transformer(TINY).eval()
    out = m.generate(torch.zeros(1, 3, dtype=torch.long), 5, temperature=0)
    assert out.shape == (1, 8)


def test_lr_schedule():
    assert lr_at(0, 1000, 1.0, 100, 0.1) == pytest.approx(0.01)
    assert lr_at(99, 1000, 1.0, 100, 0.1) == pytest.approx(1.0)
    assert lr_at(1000, 1000, 1.0, 100, 0.1) == pytest.approx(0.1)
    assert lr_at(550, 1000, 1.0, 100, 0.1) == pytest.approx(0.55)


def test_kv_cache_matches_full_recompute():
    torch.manual_seed(0)
    m = Transformer(TINY).eval()
    prompt = torch.randint(0, 97, (1, 5))
    fast = m.generate(prompt, 10, temperature=0, use_cache=True)
    slow = m.generate(prompt, 10, temperature=0, use_cache=False)
    assert torch.equal(fast, slow)
    # logits too, position by position
    cache = [{} for _ in m.layers]
    with torch.no_grad():
        full = m(fast)[0]
        step = m(fast[:, :5], cache=cache)[0]
        assert torch.allclose(step, full[:, :5], atol=1e-5)
        for t in range(5, fast.size(1)):
            one = m(fast[:, t:t + 1], cache=cache, start_pos=t)[0]
            assert torch.allclose(one[:, 0], full[:, t], atol=1e-4)
