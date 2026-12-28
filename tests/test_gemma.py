"""Gemma 4 E2B fine-tuning helpers: the chat format trains only the tool call
and the answer, and the memory-mapped embedding reads the same rows as
safetensors does."""

import json

import pytest
import torch

from telugu_llm.agent import gemma

needs_tokenizer = pytest.mark.skipif(not (gemma.BASE / "tokenizer.json").exists(),
                                     reason="Gemma 4 E2B tokenizer not downloaded")

MSGS = [{"role": "system", "content": "today: 2026-12-27 (Sunday). default city: hyderabad"},
        {"role": "user", "content": "రేపు రాహుకాలం ఎప్పుడు?"},
        {"role": "tool_call", "content": '{"date":"tomorrow","city":"hyderabad","fields":["rahu_kalam"]}'},
        {"role": "tool_result", "content": '{"date":"2026-12-28"}'},
        {"role": "assistant", "content": "రేపు రాహుకాలం 07:30 AM - 09:00 AM."}]


@needs_tokenizer
def test_only_the_call_and_the_answer_are_trained():
    chat = gemma.GemmaChat()
    ids, mask = chat.encode(MSGS)
    trained = [t for t, m in zip(ids, mask) if m]
    i = chat.id
    expect = ([i["call"]] + chat.text(MSGS[2]["content"]) + [i["call_end"]]
              + chat.text(MSGS[4]["content"]) + [i["end"]])
    assert trained == expect
    assert ids[0] == i["bos"]


@needs_tokenizer
def test_prompt_is_a_prefix_of_the_training_conversation():
    """At inference the model sees exactly what it saw in training."""
    chat = gemma.GemmaChat()
    full, _ = chat.encode(MSGS)
    for k in (2, 4):                     # after the question, after the tool result
        prompt, _ = chat.encode(MSGS[:k])
        assert full[:len(prompt)] == prompt


def test_mapped_embedding_matches_safetensors(tmp_path):
    from safetensors.torch import load_file, save_file
    w = torch.randn(50, 12).to(torch.bfloat16)
    path = tmp_path / "m.safetensors"
    save_file({"a": torch.zeros(3), "emb": w}, str(path))
    header, start = gemma._header(path)
    emb = gemma.MappedEmbedding(path, start + header["emb"]["data_offsets"][0], header["emb"]["shape"],
                                scale=2.0, device="cpu")
    ids = torch.tensor([[3, 0, 49], [7, 7, 1]])
    assert torch.equal(emb(ids), load_file(str(path))["emb"][ids] * 2.0)
