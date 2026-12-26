#!/usr/bin/env python3
"""pf_serve.py BIN MODEL PROMPTS.json [--spec S] [--max-new N] [--turns K]: q4e --serve on the real cards, Strata's line protocol.

Turn 1 sends the first prompt; each next turn sends the conversation so far (prompt + reply) and the start of the next prompt
(600 tokens), so the engine reuses what it holds (RESUME) and reads the rest from position > 0. Prints each turn's RESUME,
its PP lines, the reply's tokens and DONE (generated, total, prompt ms, decode ms, finish, drafts accepted, offered, kept),
then one line of JSON with the replies (for comparing a run with Q4E_PF=0 and one with chunks). Plain Python 3."""
import json
import os
import queue
import subprocess
import sys
import threading

args = sys.argv[1:]
BIN, MODEL, PROMPTS = args[0], args[1], args[2]
opt = {"--spec": "0", "--max-new": "32", "--turns": "2"}
for i in range(3, len(args) - 1, 2):
    opt[args[i]] = args[i + 1]
spec, max_new, turns = int(opt["--spec"]), int(opt["--max-new"]), int(opt["--turns"])
P = json.load(open(PROMPTS))

err = open(os.environ.get("PF_SERVE_ERR", "/tmp/pf_serve.err"), "w")
p = subprocess.Popen([BIN, "--serve", "--native", MODEL, "--max-context", "32768", "--spec", str(spec), "--lookup", "0"], stdin=subprocess.PIPE,
                     stdout=subprocess.PIPE, stderr=err, text=True, bufsize=1)
q = queue.Queue()


def pump():
    for line in p.stdout:
        q.put(line.rstrip("\n"))
    q.put(None)


threading.Thread(target=pump, daemon=True).start()


def line(timeout=900):
    return q.get(timeout=timeout)


print(line(600))   # INFO
print(line(600))   # READY
conv, replies = [], []
for k in range(turns):
    nxt = P[k % len(P)]
    ids = conv + (nxt if k == 0 else nxt[:600])
    p.stdin.write(f"GEN {max_new} {','.join(map(str, ids))}\n")
    p.stdin.flush()
    toks = []
    while True:
        s = line()
        if s is None:
            print("engine ended")
            sys.exit(1)
        if s.startswith("T "):
            toks.append(int(s[2:]))
        elif s.startswith("DONE") or s.startswith("ERR"):
            print(f"turn {k}: {len(ids)} tokens; reply {toks}")
            print(f"turn {k}: {s}")
            break
        elif s.startswith("PP") or s.startswith("RESUME"):
            print(f"turn {k}: {s}")
    replies.append(toks)
    conv = ids + toks
p.stdin.write("QUIT\n")
p.stdin.flush()
p.wait(timeout=120)
print(json.dumps({"replies": replies}))
