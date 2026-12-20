"""Stage 6: the HTTP server (with a stand-in agent) and streaming text."""

import json
import threading
import urllib.error
import urllib.request

import pytest

from telugu_llm.agent.chat import Turn
from telugu_llm.serve.server import App, serve


class FakeAgent:
    params, device = 123, "cpu"

    def __init__(self):
        self.calls = []

    def stream(self, question, today, city):
        self.calls.append((question, today, city))
        turn = Turn(question)
        if question == "hi":
            turn.answer = "namaskaram!"
        else:
            turn.tool_call = {"date": "today", "city": city, "fields": ["rahu_kalam"]}
            turn.tool_call_text = json.dumps(turn.tool_call)
            turn.tool_result = {"rahu_kalam": ["04:23 PM - 05:46 PM"]}
            turn.answer = "రాహుకాలం 04:23 PM - 05:46 PM."
            yield {"type": "tool_call", "text": turn.tool_call_text, "call": turn.tool_call}
            yield {"type": "tool_result", "result": turn.tool_result}
        for piece in (turn.answer[:5], turn.answer[5:]):
            yield {"type": "token", "text": piece}
        yield {"type": "done", "turn": turn}


@pytest.fixture(scope="module")
def server():
    agent = FakeAgent()
    httpd = serve(App(agent, "fake"), "127.0.0.1", 0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", agent
    httpd.shutdown()
    httpd.server_close()


def call(url, body=None, raw=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.headers.get("Content-Type"), r.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type"), e.read().decode("utf-8")


def test_page_health_and_cities(server):
    base, _ = server
    status, ctype, body = call(base + "/")
    assert status == 200 and ctype.startswith("text/html") and "పంచాంగం" in body
    status, _, body = call(base + "/health")
    assert status == 200 and json.loads(body)["status"] == "ok"
    cities = json.loads(call(base + "/api/cities")[2])
    assert {"key": "hyderabad", "en": "Hyderabad", "te": "హైదరాబాద్"} in cities and len(cities) == 15


def test_chat(server):
    base, agent = server
    status, _, body = call(base + "/api/chat", {"question": " repu rahukalam? ", "city": "Vijayawada",
                                                 "today": "2026-12-20"})
    assert status == 200
    r = json.loads(body)
    assert r["answer"] == "రాహుకాలం 04:23 PM - 05:46 PM." and r["tool_call"]["city"] == "vijayawada"
    q, today, city = agent.calls[-1]
    assert q == "repu rahukalam?" and str(today) == "2026-12-20" and city == "vijayawada"


def test_stream(server):
    base, _ = server
    status, ctype, body = call(base + "/api/chat/stream", {"question": "repu rahukalam?"})
    assert status == 200 and ctype.startswith("text/event-stream")
    events = [(c.split("\n")[0][7:], json.loads(c.split("\n")[1][6:])) for c in body.strip().split("\n\n")]
    assert [e for e, _ in events] == ["tool_call", "tool_result", "token", "token", "done"]
    assert "".join(d["text"] for e, d in events if e == "token") == events[-1][1]["answer"]


def test_chat_without_tool(server):
    r = json.loads(call(server[0] + "/api/chat", {"question": "hi"})[2])
    assert r["answer"] == "namaskaram!" and r["tool_call"] is None


@pytest.mark.parametrize("body, raw, status", [
    ({}, None, 400),                                       # no question
    ({"question": "   "}, None, 400),
    ({"question": "x" * 501}, None, 400),
    ({"question": "hi", "city": "mumbai"}, None, 400),     # default city must be one the tool has
    ({"question": "hi", "today": "20-12-2026"}, None, 400),
    (None, b"not json", 400),
    (None, b"[1, 2]", 400),
    (None, b'{"question": "' + b"x" * 5000 + b'"}', 413),
])
def test_bad_requests(server, body, raw, status):
    code, ctype, text = call(server[0] + "/api/chat", body, raw)
    assert code == status and ctype.startswith("application/json") and "error" in json.loads(text)


def test_not_found(server):
    assert call(server[0] + "/nope")[0] == 404
    assert call(server[0] + "/nope", {"question": "hi"})[0] == 404


def test_head(server):
    req = urllib.request.Request(server[0] + "/health", method="HEAD")
    with urllib.request.urlopen(req, timeout=10) as r:
        assert r.status == 200 and int(r.headers["Content-Length"]) > 0 and r.read() == b""


def test_text_deltas_never_split_a_telugu_letter():
    from telugu_llm.agent.chat import Agent
    from telugu_llm.agent.chat_format import ChatTokenizer
    from telugu_llm.tokenizer.spec import load_tokenizer
    agent = Agent.__new__(Agent)                            # just the tokenizer, no model
    agent.ct = ChatTokenizer(load_tokenizer("artifacts/tokenizer/telugu-bpe-16k.json"))
    text = "ఈరోజు (20 Dec 2026, ఆదివారం) హైదరాబాద్‌లో రాహుకాలం 04:23 PM - 05:46 PM. క్ష్మ"
    pieces = list(agent._text_deltas(iter(agent.ct.text(text))))
    assert "".join(pieces) == text
    assert not any("\ufffd" in p for p in pieces)
