#!/usr/bin/env python3
"""test_strata_e2e.py --strata DIR --mock BIN --tokenizer DIR [--port 18096] [--work DIR]: Strata's own server (serve/server.py,
taught Qwen4 by engine-q35/serve_qwen4.py) with q4e's serving side as its engine, over q4e-mock: no GPU, no model.

Run it with the Python of Strata's venv (DIR/../.venv or the one setup.sh made). The mock answers from a script made here with
Qwen4's tokenizer, and logs every prompt it reads, so the test sees what the engine got. Checked through the HTTP API:
/health, /v1/models, /slots; a chat request (reasoning and answer apart); the same streamed; a tool call (alone and streamed)
and the turn after its result (the engine reuses the conversation); reasoning_effort none / off / low / medium / high /
xhigh / max (the prompt's "Reasoning effort is set to ..." and the empty thinking for off); a streaming client that leaves
while the reply is written and one that leaves while its prompt is read (the engine gets STOP, the next request is answered).

The server runs on 127.0.0.1 only, with its own state folder (XDG_STATE_HOME) and STRATA_KEEP_LEFTOVERS=1, so it never
touches another Strata install's engines; it is stopped at the end."""
import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--strata", required=True, help="a Strata checkout patched by engine-q35/serve_qwen4.py (serve/server.py)")
ap.add_argument("--mock", required=True, help="q4e-mock (serve/build_mock.sh)")
ap.add_argument("--tokenizer", required=True, help="Qwen4's tokenizer folder (vocab.json, merges.txt, chat_template.jinja ...)")
ap.add_argument("--port", type=int, default=18096)
ap.add_argument("--work", default=str(Path(__file__).resolve().parent.parent / "build" / "e2e"))
A = ap.parse_args()

W = Path(A.work)
W.mkdir(parents=True, exist_ok=True)
BASE = f"http://127.0.0.1:{A.port}"
MODEL = "q4e-mock"
SCRIPT, MLOG, ELOG, SLOG = W / "script.txt", W / "mock.jsonl", W / "engine.log", W / "serve.log"
TOKEN_MS = 15    # a window's time in the mock: a long reply takes long enough to leave in the middle
CHUNK_MS = 60    # a prompt chunk's (64 tokens): a long prompt is read for longer than the server's 10 s heartbeat

sys.path.insert(0, str(Path(A.strata) / "tools"))
import strata_tokenizer as ST  # noqa: E402

tp = Path(A.tokenizer)
vocab = json.loads((tp / "vocab.json").read_text(encoding="utf-8"))
toks = [None] * len(vocab)
for t, i in vocab.items():
    toks[i] = t
tcfg = json.loads((tp / "tokenizer.json").read_text(encoding="utf-8"))
TOK = ST.Tokenizer(toks, (tp / "merges.txt").read_text(encoding="utf-8").split("\n"), json.loads((tp / "token_type.json").read_text()),
                   tcfg.get("pre") or "qwen35", tcfg.get("special_ids") or None)


def enc(text):
    return TOK.encode(text, parse_special=True)


GREET_R, GREET_A = "The user greets me.", "Hello from q4e-mock."
WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "The weather in a city now.",
                                            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
SUNNY = "It is sunny in Ljubljana, 21 degrees."
LONG = " ".join(f"w{i}" for i in range(1500))
RULES = [
    ("ZDRAVO-TEST", f"<think>\n{GREET_R}\n</think>\n\n{GREET_A}"),
    ("TOOL-TEST", "<think>\nI need the weather.\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nLjubljana\n"
                  "</parameter>\n</function>\n</tool_call>"),
    ("TOOL-RESULT-SUNNY", f"<think>\nThe tool answered.\n</think>\n\n{SUNNY}"),
    ("EFFORT-TEST", "<think>\nShort.\n</think>\n\nOK."),
    ("LONG-TEST", "<think>\nA long one.\n</think>\n\n" + LONG),
]


def write_script():
    with open(SCRIPT, "w") as f:
        for when, reply in RULES:
            f.write("when " + ",".join(map(str, enc(when))) + "\nreply " + ",".join(map(str, enc(reply))) + "\n")


def config():
    cfg = {
        "tokenizer": str(tp),
        "model_name": MODEL,
        "family": "qwen4",
        "port": A.port,
        "exe": str(Path(A.mock).resolve()),
        "cwd": str(W),
        "log": str(ELOG),
        "args": ["--native", str(W / "none.gguf"), "--max-context", "65536", "--spec", "4", "--lookup", "15",
                 "--conversation-cache-mib", "0", "--batch", "1", "--mtp", "nextn"],
        "env": {"Q4E_MOCK_SCRIPT": str(SCRIPT), "Q4E_MOCK_LOG": str(MLOG), "Q4E_MOCK_CKPT": "16", "Q4E_MOCK_CHUNK": "64",
                "Q4E_MOCK_CHUNK_MS": str(CHUNK_MS), "Q4E_MOCK_TOKEN_MS": str(TOKEN_MS),
                # the server samples by default (the model card's temperature): a wide margin keeps the toy's replies to the script
                "Q4E_MOCK_MARGIN": "40"},
    }
    (W / "none.gguf").write_bytes(b"")
    p = W / "q4e-mock.json"
    p.write_text(json.dumps(cfg, indent=1))
    return p


def http(method, path, body=None, timeout=60):
    req = urllib.request.Request(BASE + path, method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def chat(messages, **kw):
    code, text = http("POST", "/v1/chat/completions", {"model": MODEL, "messages": messages, "max_tokens": 400, **kw})
    assert code == 200, (code, text[:500])
    return json.loads(text)


def stream(messages, **kw):
    """-> (content, reasoning, tool call deltas, finish_reason)"""
    req = urllib.request.Request(BASE + "/v1/chat/completions", method="POST", headers={"Content-Type": "application/json"},
                                 data=json.dumps({"model": MODEL, "messages": messages, "max_tokens": 400, "stream": True, **kw}).encode())
    content, reasoning, calls, finish, done = "", "", {}, None, False
    with urllib.request.urlopen(req, timeout=60) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                done = True
                break
            ch = json.loads(data)["choices"]
            if not ch:
                continue
            d = ch[0].get("delta") or {}
            content += d.get("content") or ""
            reasoning += d.get("reasoning_content") or ""
            for tc in d.get("tool_calls") or []:
                c = calls.setdefault(tc.get("index", 0), {"name": "", "arguments": ""})
                fn = tc.get("function") or {}
                c["name"] += fn.get("name") or ""
                c["arguments"] += fn.get("arguments") or ""
            finish = ch[0].get("finish_reason") or finish
    assert done, "no [DONE]"
    return content, reasoning, calls, finish


def mock_events(kind):
    if not MLOG.exists():
        return []
    return [e for e in map(json.loads, MLOG.read_text().splitlines()) if e["ev"] == kind]


def engine_lines():
    return [x for x in ELOG.read_text(errors="replace").splitlines() if x.startswith("q4e serve:")] if ELOG.exists() else []


def wait_for(cond, seconds, what):
    t = time.time() + seconds
    while time.time() < t:
        v = cond()
        if v:
            return v
        time.sleep(0.1)
    raise AssertionError("waited " + str(seconds) + " s for " + what)


TESTS = []


def test(fn):
    TESTS.append(fn)
    return fn


@test
def endpoints():
    code, text = http("GET", "/health")
    assert code == 200 and json.loads(text).get("loaded") is True, text[:300]
    code, text = http("GET", "/v1/models")
    assert code == 200 and any(m.get("id") == MODEL for m in json.loads(text).get("data", [])), text[:300]
    code, text = http("GET", "/slots")
    assert code == 200, (code, text[:300])
    json.loads(text)


@test
def chat_reasoning_and_answer():
    r = chat([{"role": "user", "content": "ZDRAVO-TEST"}])
    m, c = r["choices"][0]["message"], r["choices"][0]
    assert m.get("content", "").strip() == GREET_A, m
    assert GREET_R in (m.get("reasoning_content") or ""), m
    assert c["finish_reason"] == "stop", c
    assert r["usage"]["completion_tokens"] == len(enc(RULES[0][1])) - 1 + 1, r["usage"]   # the reply after <think>, and <|im_end|>
    assert engine_lines()[-1].endswith(" stop"), engine_lines()[-1:]


@test
def chat_streamed():
    content, reasoning, calls, finish = stream([{"role": "user", "content": "ZDRAVO-TEST"}])
    assert content.strip() == GREET_A and GREET_R in reasoning and not calls and finish == "stop", (content, reasoning, finish)


@test
def greedy_and_sampled():
    for kw in ({"temperature": 0}, {"temperature": 1.0, "top_p": 0.9, "top_k": 20, "seed": 11}, {"temperature": 0.7, "presence_penalty": 0.5}):
        m = chat([{"role": "user", "content": "ZDRAVO-TEST"}], **kw)["choices"][0]["message"]
        assert m.get("content", "").strip() == GREET_A and GREET_R in (m.get("reasoning_content") or ""), (kw, m)
    content, _, _, finish = stream([{"role": "user", "content": "ZDRAVO-TEST"}], temperature=0)
    assert content.strip() == GREET_A and finish == "stop", content


@test
def tool_call_and_the_turn_after():
    msgs = [{"role": "user", "content": "TOOL-TEST: what is the weather in Ljubljana?"}]
    r = chat(msgs, tools=[WEATHER])
    c = r["choices"][0]
    calls = c["message"].get("tool_calls") or []
    assert c["finish_reason"] == "tool_calls" and len(calls) == 1, c
    assert calls[0]["function"]["name"] == "get_weather" and json.loads(calls[0]["function"]["arguments"]) == {"city": "Ljubljana"}, calls
    content, _, scalls, finish = stream(msgs, tools=[WEATHER])
    assert finish == "tool_calls" and len(scalls) == 1, (finish, scalls, content)
    assert scalls[0]["name"] == "get_weather" and json.loads(scalls[0]["arguments"]) == {"city": "Ljubljana"}, scalls
    # the tool's result in the next turn: the engine reads on from the conversation it holds
    read_before = len(mock_events("read"))
    msgs += [{"role": "assistant", "content": "", "reasoning_content": "I need the weather.", "tool_calls": [
        {"id": calls[0]["id"], "type": "function", "function": calls[0]["function"]}]},
        {"role": "tool", "tool_call_id": calls[0]["id"], "content": "TOOL-RESULT-SUNNY"}]
    r = chat(msgs, tools=[WEATHER])
    assert r["choices"][0]["message"]["content"].strip() == SUNNY, r["choices"][0]
    rd = mock_events("read")[read_before:]
    rw = mock_events("rewind")[-1]
    assert rd and rw["kept"] > 0 and rd[-1]["from"] == rw["kept"], (rw, rd[-1]["from"])
    whole = TOK.decode(rd[-1]["tokens"])
    assert "<tool_response>" in whole or "<|im_start|>tool\nTOOL-RESULT-SUNNY" in whole, whole[-300:]


@test
def reasoning_effort():
    want = {None: "high", "none": "off", "off": "off", "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh", "max": "xhigh"}
    for effort, level in want.items():
        kw = {} if effort is None else {"reasoning_effort": effort}
        chat([{"role": "user", "content": "EFFORT-TEST"}], **kw)
        prompt = TOK.decode(mock_events("read")[-1]["tokens"])
        assert f"Reasoning effort is set to {level}." in prompt, (effort, prompt[:200])
        tail = "<think></think>" if level == "off" else "<think>"
        assert prompt.endswith("<|im_start|>assistant\n" + tail), (effort, prompt[-80:])


def raw_stream(messages, leave):
    """a streaming request on a bare socket; leave(chunks so far, seconds) says when to close it"""
    body = json.dumps({"model": MODEL, "messages": messages, "max_tokens": 4000, "stream": True}).encode()
    s = socket.create_connection(("127.0.0.1", A.port), timeout=30)
    s.sendall(f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
              f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
    got, t0 = b"", time.time()
    s.settimeout(0.2)
    while not leave(got.count(b"data:"), time.time() - t0):
        try:
            c = s.recv(4096)
        except socket.timeout:
            continue
        if not c:
            break
        got += c
    s.close()
    return got


@test
def client_leaves_while_written():
    n = len(engine_lines())
    got = raw_stream([{"role": "user", "content": "LONG-TEST"}], lambda chunks, sec: chunks >= 12 or sec > 20)
    assert got.count(b"data:") >= 12, got[:300]
    line = wait_for(lambda: engine_lines()[n:], 10, "the engine's end of the request")[0]
    assert line.endswith(" cancel"), line
    produced = int(line.split(" generated in ")[0].split(", ")[-1])
    assert produced < len(enc(LONG)) // 2, line
    r = chat([{"role": "user", "content": "ZDRAVO-TEST"}])
    assert r["choices"][0]["message"]["content"].strip() == GREET_A, r["choices"][0]


@test
def client_leaves_while_its_prompt_is_read():
    n = len(engine_lines())
    big = "LONG-TEST " + " ".join(f"p{i}" for i in range(4000))   # ~18k tokens: ~280 chunks of 60 ms
    raw_stream([{"role": "user", "content": big}], lambda chunks, sec: sec > 1.0)
    line = wait_for(lambda: engine_lines()[n:], 30, "the engine's end of the request")[0]
    assert "prompt read stopped after" in line, line
    r = chat([{"role": "user", "content": "ZDRAVO-TEST"}])
    assert r["choices"][0]["message"]["content"].strip() == GREET_A, r["choices"][0]


def main():
    write_script()
    for p in (MLOG, ELOG):
        p.unlink(missing_ok=True)
    cfg = config()
    env = dict(os.environ, XDG_STATE_HOME=str(W / "state"), STRATA_KEEP_LEFTOVERS="1")
    env.pop("CUDA_VISIBLE_DEVICES", None)
    with open(SLOG, "w") as log:
        srv = subprocess.Popen([sys.executable, "serve/server.py", "--engine", "strata", "--config", str(cfg), "--port", str(A.port),
                                "--host", "127.0.0.1"], cwd=A.strata, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                               env=env, start_new_session=True)
    failed = 0
    try:
        def up():
            if srv.poll() is not None:
                raise AssertionError("the server ended: " + SLOG.read_text()[-2000:])
            try:
                return json.loads(http("GET", "/health", timeout=2)[1]).get("loaded") is True
            except (OSError, ValueError):
                return False
        wait_for(up, 120, "the server's /health")
        for fn in TESTS:
            t0 = time.time()
            try:
                fn()
                print(f"ok    {fn.__name__} ({time.time() - t0:.1f} s)", flush=True)
            except Exception as ex:  # noqa: BLE001
                failed += 1
                print(f"FAIL  {fn.__name__}: {type(ex).__name__}: {str(ex)[:1500]}", flush=True)
    finally:
        os.killpg(srv.pid, signal.SIGTERM)
        try:
            srv.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(srv.pid, signal.SIGKILL)
    print(f"{len(TESTS) - failed} of {len(TESTS)} passed (logs in {W})")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
