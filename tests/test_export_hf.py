"""The Hugging Face conversion, on a small random model (no checkpoint needed)."""

import json

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from transformers import AutoModelForCausalLM, AutoTokenizer

from telugu_llm.agent.chat_format import ChatTokenizer
from telugu_llm.model.config import ModelConfig
from telugu_llm.model.model import Transformer
from telugu_llm.serve import export_hf
from telugu_llm.tokenizer.spec import load_tokenizer

TOKENIZER = "artifacts/tokenizer/telugu-bpe-16k.json"
CALL = '{"date":"tomorrow","city":"hyderabad","fields":["rahu_kalam"]}'
MESSAGES = [{"role": "system", "content": "today: 2026-12-20 (Sunday). default city: hyderabad"},
            {"role": "user", "content": "రేపు హైదరాబాద్‌లో రాహుకాలం ఎప్పుడు?"},
            {"role": "tool_call", "content": CALL},
            {"role": "tool_result", "content": '{"day_te":"సోమవారం","rahu_kalam":["08:04 AM - 09:28 AM"]}'},
            {"role": "assistant", "content": "రేపు రాహుకాలం 08:04 AM - 09:28 AM."}]


@pytest.fixture(scope="module")
def converted(tmp_path_factory):
    torch.manual_seed(0)
    cfg = ModelConfig(dim=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=128, max_seq_len=256)
    model = Transformer(cfg).eval()
    src, out = tmp_path_factory.mktemp("src"), tmp_path_factory.mktemp("hf")
    half = {k: v.half() for k, v in model.state_dict().items()}
    torch.save({"model": half, "model_config": cfg.to_dict()}, src / "model.pt")
    (src / "tokenizer.json").write_bytes(open(TOKENIZER, "rb").read())
    model.load_state_dict(half)                       # compare against the same rounded weights
    export_hf.convert(src, out, "someone/some-model")
    return model, out


def test_same_logits(converted):
    model, out = converted
    hf = AutoModelForCausalLM.from_pretrained(out).eval()
    assert hf.dtype == torch.float32
    assert sum(p.numel() for p in hf.parameters()) == model.num_params()
    x = torch.randint(0, 16384, (2, 200))
    with torch.no_grad():
        assert torch.allclose(model(x)[0], hf(x).logits, atol=1e-4)
        # the comparison would notice a wrong name: swap the two SwiGLU inputs
        mlp = hf.model.layers[0].mlp
        mlp.gate_proj, mlp.up_proj = mlp.up_proj, mlp.gate_proj
        assert not torch.allclose(model(x)[0], hf(x).logits, atol=1e-4)


@pytest.mark.parametrize("n, prompt", [(2, True), (4, True), (5, False)])
def test_chat_template_gives_the_training_tokens(converted, n, prompt):
    tok = AutoTokenizer.from_pretrained(converted[1])
    ours = ChatTokenizer(load_tokenizer(TOKENIZER)).encode(MESSAGES[:n], add_generation_prompt=prompt)[0]
    assert tok.apply_chat_template(MESSAGES[:n], add_generation_prompt=prompt,
                                   tokenize=True, return_dict=False) == ours


def test_chat_template_takes_standard_tool_calls(converted):
    tok = AutoTokenizer.from_pretrained(converted[1])
    standard = [*MESSAGES[:2],
                {"role": "assistant", "content": "", "tool_calls": [
                    {"type": "function", "function": {"name": "panchangam", "arguments": json.loads(CALL)}}]},
                {"role": "tool", "content": MESSAGES[3]["content"]}, MESSAGES[4]]
    assert (tok.apply_chat_template(standard, tokenize=False)
            == tok.apply_chat_template(MESSAGES, tokenize=False))


def test_text_survives_the_round_trip(converted):
    tok = AutoTokenizer.from_pretrained(converted[1])
    for text in ("రాహుకాలం 08:04 AM - 09:28 AM .", "repu tithi enti ?", MESSAGES[1]["content"]):
        assert tok.decode(tok(text)["input_ids"]) == text


def test_card_names_the_repo(converted):
    card = (converted[1] / "README.md").read_text(encoding="utf-8")
    assert 'name = "someone/some-model"' in card and "{repo_id}" not in card
