#!/usr/bin/env python3
# bgen_test.py BIN MODEL PROMPTS DA N (5 Dec 2026): q4e --serve --batch N driven like Strata's server does with BGEN: prompt i into
# slot i while the slots before it decode (64 tokens each, greedy), every slot's 64 tokens compared with DA/q.i.tok (Q4E_PF=0:
# the windows' read, the same bits as da/). Also a GEN after them (the engine's own conversation again).
import json, os, subprocess, sys, threading, time, queue

BIN, MODEL, PROMPTS, DA, N = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5])
P = json.load(open(PROMPTS))
env = dict(os.environ, Q4E_PF="0")
p = subprocess.Popen([BIN, "--serve", "--native", MODEL, "--max-context", "32768", "--batch", str(N)], stdin=subprocess.PIPE,
                     stdout=subprocess.PIPE, stderr=sys.stderr, text=True, bufsize=1, env=env)
q = queue.Queue()
threading.Thread(target=lambda: [q.put(l.rstrip("\n")) for l in p.stdout] + [q.put(None)], daemon=True).start()


def line(timeout=600):
    l = q.get(timeout=timeout)
    if l is None:
        raise SystemExit("engine ended")
    return l


def send(s):
    p.stdin.write(s + "\n")
    p.stdin.flush()


while True:
    l = line()
    if l.startswith("INFO"):
        print(l)
    if l.startswith("READY"):
        break
toks = {i: [] for i in range(N)}
done = set()
t0 = time.time()


def pump(until):
    """read lines until until(l) is true for one; BT / BDONE lines of any slot are taken as they come"""
    while True:
        l = line()
        f = l.split()
        if f[0] == "BT":
            toks[int(f[1])].append(int(f[2]))
        elif f[0] == "BDONE":
            done.add(int(f[1]))
            print(l)
        elif f[0] == "ERR":
            print(l)
        if until(l):
            return l


for i in range(N):
    send(f"BGEN {i} 64 " + ",".join(map(str, P[i])))
    first = pump(lambda l: l.startswith("T "))
    toks[i].append(int(first.split()[1]))
    pump(lambda l: l.startswith("BADM"))
pump(lambda l: len(done) == N)
dt = time.time() - t0
bad = 0
for i in range(N):
    ref = [int(x) for x in open(f"{DA}/q.{i}.tok").read().split()]
    same = toks[i] == ref
    bad += not same
    k = 0
    while k < min(len(ref), len(toks[i])) and ref[k] == toks[i][k]:
        k += 1
    print(f"slot {i}: {len(toks[i])} tokens, the same as alone: {same} (first {k} equal)")
print(f"{N} slots: answers not the same as alone: {bad} of {N}; {sum(len(v) for v in toks.values())} tokens in {dt:.1f} s")
# a GEN after them: the engine's own conversation (prompt N), against da
send(f"GEN 64 " + ",".join(map(str, P[N])))
g = []
while True:
    l = line()
    if l.startswith("T "):
        g.append(int(l.split()[1]))
    if l.startswith("DONE"):
        break
ref = [int(x) for x in open(f"{DA}/q.{N}.tok").read().split()]
print(f"GEN after the slots: the same as alone: {g == ref}")
send("QUIT")
p.wait(timeout=60)
