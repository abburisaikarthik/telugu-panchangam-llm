"""Convert the release to a standard Hugging Face model folder.

    pip install safetensors transformers
    python -m telugu_llm.serve.export_hf --repo-id <user>/telugu-panchangam-44m
    python -m telugu_llm.serve.export_hf --src release/telugu-panchangam-125m --out release/hf/telugu-panchangam-125m \
        --card telugu_llm/serve/hf_125m_card.md --answers artifacts/eval/answers-base-tool-round-3.jsonl

Reads release/telugu-panchangam-44m (see export.py) and writes
release/hf/telugu-panchangam-44m. Nothing is uploaded.

Our model has the same parts as Llama, computed the same way (including the
half-split RoPE), so conversion only renames the weights. The folder then loads with
AutoModelForCausalLM, without this project's code. The chat format becomes a
chat template. Before the folder is accepted, the converted model must give:

  * the same logits as our model,
  * the same token ids for whole conversations (template vs. ChatTokenizer),
  * the same next token at every step of the saved Stage 5 answers.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import torch

SRC = Path("release/telugu-panchangam-44m")
OUT = Path("release/hf/telugu-panchangam-44m")
CARD = Path(__file__).parent / "hf_card.md"
ANSWERS = Path("artifacts/eval/answers-small-tool-round-3.jsonl")
TODAY = date(2026, 12, 20)             # the "today" of the Stage 5 questions

NAMES = {"attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm",
         "attn.wq": "self_attn.q_proj", "attn.wk": "self_attn.k_proj",
         "attn.wv": "self_attn.v_proj", "attn.wo": "self_attn.o_proj",
         "ffn.w1": "mlp.gate_proj", "ffn.w3": "mlp.up_proj", "ffn.w2": "mlp.down_proj"}

# Same layout as agent/chat_format.py. Also takes the usual Hugging Face form
# of a tool call (assistant message with tool_calls, then role "tool").
CHAT_TEMPLATE = """\
{{- '<|bos|>' -}}
{%- for m in messages -%}
{%- if m['role'] in ('system', 'user') -%}
{{- '<|' + m['role'] + '|>' + m['content'] + '<|end|>' -}}
{%- elif m['role'] in ('tool', 'tool_result') -%}
{{- '<|tool_result|>' + m['content'] + '<|end|>' -}}
{%- elif m['role'] == 'tool_call' -%}
{{- '<|assistant|><|tool_call|>' + m['content'] + '<|end|>' -}}
{%- elif m['role'] == 'assistant' and m.get('tool_calls') -%}
{%- set args = m['tool_calls'][0]['function']['arguments'] -%}
{{- '<|assistant|><|tool_call|>' -}}
{{- args if args is string else args | tojson(separators=(',', ':')) -}}
{{- '<|end|>' -}}
{%- elif m['role'] == 'assistant' -%}
{{- '<|assistant|>' + m['content'] + '<|end|>' -}}
{%- else -%}
{{- raise_exception('unknown role: ' + m['role']) -}}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|assistant|>' -}}{%- endif -%}
"""


def rename(key: str) -> str | None:
    """Our weight name -> the Llama name (None: tied, stored once)."""
    if key == "lm_head.weight":
        return None
    if key == "tok_emb.weight":
        return "model.embed_tokens.weight"
    if key == "norm.weight":
        return "model.norm.weight"
    _, layer, rest = key.split(".", 2)
    return f"model.layers.{layer}.{NAMES[rest.removesuffix('.weight')]}.weight"


def llama_config(cfg: dict, ids: dict):
    from transformers import LlamaConfig
    assert cfg["tie_embeddings"]
    return LlamaConfig(
        architectures=["LlamaForCausalLM"],
        vocab_size=cfg["vocab_size"], hidden_size=cfg["dim"], intermediate_size=cfg["ffn_dim"],
        num_hidden_layers=cfg["n_layers"], num_attention_heads=cfg["n_heads"],
        num_key_value_heads=cfg["n_kv_heads"], head_dim=cfg["dim"] // cfg["n_heads"],
        max_position_embeddings=cfg["max_seq_len"], rms_norm_eps=cfg["norm_eps"],
        rope_parameters={"rope_type": "default", "rope_theta": cfg["rope_theta"]},
        tie_word_embeddings=True, attention_bias=False, mlp_bias=False, hidden_act="silu",
        bos_token_id=ids["bos"], eos_token_id=ids["end"], pad_token_id=ids["pad"],
        dtype="float32")               # stored as float16, computed in float32


def convert(src: Path, out: Path, repo_id: str, card: Path = CARD) -> None:
    from safetensors.torch import save_file
    from tokenizers import Tokenizer
    from transformers import GenerationConfig, PreTrainedTokenizerFast

    out.mkdir(parents=True, exist_ok=True)
    ck = torch.load(src / "model.pt", map_location="cpu", weights_only=True)
    weights = {}
    for k, v in ck["model"].items():
        name = rename(k)
        if name:
            weights[name] = v.contiguous()
    save_file(weights, str(out / "model.safetensors"), metadata={"format": "pt"})

    tok = Tokenizer.from_file(str(src / "tokenizer.json"))
    ids = {n: tok.token_to_id(f"<|{n}|>") for n in ("bos", "end", "pad")}
    llama_config(ck["model_config"], ids).save_pretrained(out)
    GenerationConfig(bos_token_id=ids["bos"], eos_token_id=ids["end"], pad_token_id=ids["pad"],
                     do_sample=False, max_new_tokens=320).save_pretrained(out)
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok, bos_token="<|bos|>", eos_token="<|end|>", pad_token="<|pad|>",
        model_max_length=ck["model_config"]["max_seq_len"], clean_up_tokenization_spaces=False,
        model_input_names=["input_ids", "attention_mask"])
    fast.chat_template = CHAT_TEMPLATE
    fast.save_pretrained(out)
    (out / "README.md").write_text(card.read_text(encoding="utf-8").replace("{repo_id}", repo_id),
                                   encoding="utf-8", newline="\n")


def conversations(answers: Path = ANSWERS) -> list[list[dict]]:
    """The saved Stage 5 hand-written questions as full conversations."""
    from telugu_llm.agent import tool
    from telugu_llm.agent.chat_format import dumps, system_prompt
    out = []
    for line in open(answers, encoding="utf-8"):
        r = json.loads(line)
        if r["set"] != "handwritten":
            continue
        msgs = [{"role": "system", "content": system_prompt(TODAY)}, {"role": "user", "content": r["q"]}]
        if r["tool_call"]:
            text = r["tool_call"] if isinstance(r["tool_call"], str) else dumps(r["tool_call"])
            try:
                result = tool.run(json.loads(text), TODAY)
            except Exception:                    # same as Agent.stream
                result = {"error": "bad_tool_call"}
            msgs += [{"role": "tool_call", "content": text}, {"role": "tool_result", "content": dumps(result)}]
        out.append(msgs + [{"role": "assistant", "content": r["answer"]}])
    return out


@torch.no_grad()
def check(src: Path, out: Path, answers: Path = ANSWERS) -> list[str]:
    """Compare the converted folder with our model. Returns the problems."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from telugu_llm.agent.chat import Agent
    ours = Agent(str(src / "model.pt"), "cpu", tokenizer=str(src / "tokenizer.json"))
    hf = AutoModelForCausalLM.from_pretrained(out).eval()
    tok = AutoTokenizer.from_pretrained(out)
    problems = []
    if hf.dtype != torch.float32:
        problems.append(f"loads as {hf.dtype}, expected float32")
    n_hf = sum(p.numel() for p in hf.parameters())
    if n_hf != ours.params:
        problems.append(f"{n_hf} parameters, expected {ours.params}")

    # whole conversations in one pass each; the GPU makes this quick
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ours.model.to(device), hf.to(device)
    convs, worst, steps, wrong, ids_differ = conversations(answers), 0.0, 0, 0, 0
    for msgs in convs:
        ids, mask = ours.ct.encode(msgs)
        ids_differ += tok.apply_chat_template(msgs, tokenize=True, return_dict=False) != ids
        x = torch.tensor([ids], device=device)
        a, b = ours.model(x)[0][0].float(), hf(x).logits[0].float()
        worst = max(worst, (a - b).abs().max().item())
        # position i predicts token i+1; the mask marks the tokens the model writes
        own = torch.tensor(mask[1:], dtype=torch.bool, device=device)
        wrong += int((a[:-1].argmax(-1) != b[:-1].argmax(-1))[own].sum())
        steps += int(own.sum())
    print(f"{len(convs)} conversations: largest logit difference {worst:.1e}; "
          f"{wrong} of {steps} next-token choices differ; {ids_differ} token sequences differ")
    if worst > 1e-3:
        problems.append(f"logits differ by up to {worst}")
    if wrong:
        problems.append(f"{wrong} next-token choices differ")
    if ids_differ:
        problems.append(f"chat template differs on {ids_differ} conversations")

    # real generation on the CPU, with Hugging Face's own KV cache and stopping
    ours.model.to("cpu"), hf.to("cpu")
    differ = 0
    for msgs in convs[::12]:
        prompt = msgs[:2]
        enc = tok.apply_chat_template(prompt, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        new = hf.generate(**enc)[0, enc["input_ids"].size(1):].tolist()
        differ += [t for t in new if t != tok.eos_token_id] != list(ours._tokens(prompt, 0.0, 320))
    print(f"generate(): {differ} of {len(convs[::12])} outputs differ")
    if differ:
        problems.append(f"generate() differs on {differ} questions")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="<your-username>/telugu-panchangam-44m",
                    help="Hugging Face repo name, used in the model card's example")
    ap.add_argument("--src", type=Path, default=SRC)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--card", type=Path, default=CARD, help="model card; {repo_id} is filled in")
    ap.add_argument("--answers", type=Path, default=ANSWERS,
                    help="saved Stage 5 answers: the conversations both versions must agree on")
    a = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    convert(a.src, a.out, a.repo_id, a.card)
    problems = check(a.src, a.out, a.answers)
    for p in problems:
        print("PROBLEM:", p)
    for f in sorted(a.out.iterdir()):
        print(f"  {f.name:26s} {f.stat().st_size / 2**20:8.2f} MB")
    print("not ready to upload" if problems else f"{a.out} is ready to upload")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
