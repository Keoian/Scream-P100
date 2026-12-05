#!/usr/bin/env python3
"""d2_policy.py LOG [LOG..]: what each drafting policy would write per second on the text of an FNX_DFLASH2_LOG run (every position
has the draft layer's chain, the block's own walk and its walk from the draft layer's first draft; the text is the model's greedy
answer, the same under any policy). A policy is replayed over the answer: its drafts at a position, how many are the answer's next
tokens, the window's and the drafters' cost by the model below (fitted on measured rounds: 2 x P100 at 150 W, the 4-bit profile),
then on from where the window ended. Not a measurement of the engine: a way to choose rules before measuring them."""
import sys
from collections import defaultdict

import os

LOOKUP_N, LOOKUP_MIN, LK, K = 3, 3, 15, 4
# the costs in ms: a window of T rows is A + R * T up to T0 rows and R2 a row after; a draft-layer call; a block.
# D2_COST="A,R,T0,R2,MTP,BLK" for another profile (the default: the 4-bit profile on 2 x P100 at 150 W)
W_A, W_R, W_T0, W_R2, MTP_MS, BLK_MS = (float(v) for v in os.environ.get("D2_COST", "7.1,3.16,6.5,3.53,0.9,3.75").split(","))


def window_ms(T):   # rows in the window (the anchor's and the drafts')
    return W_A + W_R * T if T <= W_T0 else W_A + W_R * W_T0 + W_R2 * (T - W_T0)


def load(paths):
    reqs = []
    for path in paths:
        cur = None
        for line in open(path):
            if line.startswith("#P"):
                cur = {"prompt": [int(t) for t in line.split()[1:]], "rows": {}, "seq": None, "order": []}
                reqs.append(cur)
            elif line.startswith("#E"):
                cur["end"] = int(line.split()[1])
            elif cur is not None and "|" in line:
                parts = [x.strip() for x in line.split("|")]
                pos, anchor = (int(v) for v in parts[0].split())
                row = {"x": anchor}
                for part in parts[1:]:
                    f = part.split()
                    row[f[0]] = [(int(a.split(":")[0]), float(a.split(":")[1])) for a in f[1:]]
                cur["rows"][pos] = row
                cur["order"].append(pos)
    out = []
    for r in reqs:
        if len(r["order"]) < 8:
            continue
        p0 = r["order"][0]
        # the text: position p holds the anchor logged at p; the prompt's last token is position len(prompt) - 1
        seq = list(r["prompt"])
        base = p0 - (len(seq) - 1) if seq else 0   # positions before the prompt (a kept chat) are not in the log
        text = {}
        for p in r["order"]:
            text[p] = r["rows"][p]["x"]
        r["text"], r["p0"], r["p1"] = text, p0, r["order"][-1]
        r["ctx0"] = seq[:-1] if seq else []
        out.append(r)
    return out


def lookup(ctx, d1, want_at=False):
    n = len(ctx)
    none = ([], -1) if want_at else []
    if n <= LOOKUP_N:
        return none
    n0 = n - LOOKUP_N
    tail = ctx[n0:]
    for s in range(n0 - 1, -1, -1):
        if ctx[s] == tail[0] and ctx[s:s + LOOKUP_N] == tail:
            if s + LOOKUP_N < n and (d1 < 0 or ctx[s + LOOKUP_N] == d1):
                m = LOOKUP_N
                while m < LK and (m - LOOKUP_N) < s and ctx[s - 1 - (m - LOOKUP_N)] == ctx[n0 - 1 - (m - LOOKUP_N)]:
                    m += 1
                k = min(LK, max(LOOKUP_MIN, m))
                run = ctx[s + LOOKUP_N:min(n, s + LOOKUP_N + k)]
                return (run, s) if want_at else run
            break
    return none


def splice(ctx, d):
    """the engine's FNX_DFLASH2_SPLICE: a lookup run that the block's drafts are on goes on after them"""
    if len(d) < 2:
        return d
    c2 = list(ctx)
    for j in range(1, min(len(d), 5)):
        c2.append(d[j - 1])
        run, at = lookup(c2, d[j], True)
        if not run:
            continue
        r0, rest = at + LOOKUP_N, len(d) - j
        if r0 + rest >= len(c2) or c2[r0:r0 + rest] != d[j:]:
            continue
        out = list(d)
        for k in range(rest, rest + len(run)):
            if r0 + k >= len(c2) or len(out) >= 15:
                break
            out.append(c2[r0 + k])
        return out
    return d


def replay(r, policy, state=None):
    """-> tokens, ms, counters"""
    text, p, end = r["text"], r["p0"], r["p1"]
    ctx = r["ctx0"] + [text[p]]
    tok = ms = 0.0
    cnt = defaultdict(int)
    st = {} if state is None else state
    while p < end:
        row = r["rows"][p]
        drafts, cost, kind = policy(row, ctx, st)
        acc = 0
        while acc < len(drafts) and p + 1 + acc <= end and drafts[acc] == text.get(p + 1 + acc):
            acc += 1
        used = acc + 1
        if p + used > end:
            used = end - p
        tok += used
        ms += window_ms(1 + len(drafts)) + cost
        cnt[kind] += 1
        st["last"] = (kind, len(drafts), acc)
        st["lk"] = st.get("lk", 0.0) * 0.9 + (used if kind == "lookup" else 0)
        st["tot"] = st.get("tot", 0.0) * 0.9 + used
        if kind == "chain":
            chain_note(st, acc)
        for i in range(1, used + 1):
            ctx.append(text[p + i])
        p += used
    return tok, ms, cnt


def chain_drafts(row, st, min_p=0.7):
    """the engine's chain: its length by the planner (Session::generate's chain_len: per position how often a draft that got there
    stood, decayed 0.97, the length with the most tokens expected per ms; every 4th chain one longer), cut where a draft's share
    is under FNX_DRAFT_MIN_P"""
    m = row.get("m", [])
    pl = st.setdefault("planner", {"tried": [1.0] * 16, "stood": [0.7] * 16, "chains": 0})
    best, best_rate, expect, reach = K, -1.0, 1.0, 1.0
    for k in range(1, K + 1):
        reach *= pl["stood"][k - 1] / pl["tried"][k - 1]
        expect += reach
        rate = expect / (window_ms(1 + k) + MTP_MS * k)
        if rate > best_rate:
            best_rate, best = rate, k
    pl["chains"] += 1
    k = min(K, best + (0 if pl["chains"] % 4 else 1))
    d = []
    for j, (t, sh) in enumerate(m[:k]):
        if j > 0 and m[j - 1][1] < min_p:
            break
        d.append(t)
    st["chain_n"] = len(d)
    return d


def chain_note(st, acc):   # after a chain round: the planner's counts
    pl, n = st.get("planner"), st.get("chain_n", 0)
    if not pl:
        return
    for j in range(min(n, acc + 1)):
        pl["tried"][j] = pl["tried"][j] * 0.97 + 1.0
        pl["stood"][j] = pl["stood"][j] * 0.97 + (1.0 if j < acc else 0.0)


def block_drafts(row, qmin, pmin, surer=True):
    m, a, b = row.get("m", []), row.get("a", []), row.get("b", [])
    if not a:
        return []
    use_b = surer and m and b and m[0][1] >= a[0][1]
    w = b if use_b else a
    d, prod = [], 1.0
    for j, (t, sh) in enumerate(w):
        s = m[0][1] if (use_b and j == 0) else sh
        prod *= s
        if s < qmin or prod < pmin:
            break
        d.append(t)
    return d


def pol_chain(row, ctx, st):
    m = row.get("m", [])
    if m:
        lk = lookup(ctx, m[0][0])
        if lk:
            return lk, MTP_MS, "lookup"
    d = chain_drafts(row, st)
    return d, MTP_MS * max(1, len(d)), "chain"


def make_rule(p1=0.9, qmin=0.5, pmin=0.45, surer=True, sure=0.0, after_lookup=0, learner=None, do_splice=False, copy=9.0):
    def pol(row, ctx, st):
        m = row.get("m", [])
        if m:
            lk = lookup(ctx, m[0][0])
            if lk:
                st["since"] = 0
                return lk, MTP_MS, "lookup"
        sf = st.get("sf", 0.4) * 0.9 + (0.1 if m and m[0][1] >= p1 else 0.0)
        st["sf"] = sf
        since = st.get("since", 99)
        st["since"] = since + 1
        copying = st.get("tot", 0.0) > 0 and st.get("lk", 0.0) / st["tot"] >= copy
        ok = m and m[0][1] >= p1 and sf >= sure and since >= after_lookup and row.get("a") and not copying
        if ok and learner is not None:
            ok = learner(st)
        if ok:
            d = block_drafts(row, qmin, pmin, surer)
            st["blk"] = st.get("blk", []) + [len(d)]
            if not d:
                d = [m[0][0]]
            elif do_splice:
                d = splice(ctx, d)
            return d, MTP_MS + BLK_MS, "block"
        d = chain_drafts(row, st)
        return d, MTP_MS * max(1, len(d)), "chain"
    return pol


def keep_learner(thresh=2.5, every=12):
    """the block while its recent rounds kept at least thresh drafts on average (decayed), a trial every `every` sure rounds otherwise"""
    def f(st):
        st["n_sure"] = st.get("n_sure", 0) + 1
        b = st.get("blk", [])
        if len(b) < 2:
            return True
        ema = b[0]
        for v in b[1:]:
            ema = ema * 0.8 + v * 0.2
        return ema >= thresh or st["n_sure"] % every == 0
    return f


def pol_oracle(row, ctx, st):   # per position the better of the chain and the block, knowing what stands (an upper bound for choosing)
    return None


if __name__ == "__main__":
    reqs = load(sys.argv[1:])
    # the log this was written for (zzz's six questions, bench.py's 12 fresh prompts, its two edits three times each) by group;
    # any other log by request
    groups = [("Python", [0]), ("Rust", [1]), ("prose", [2]), ("think", [3]), ("9k", [4]), ("16k", [5]), ("fresh", list(range(6, 18))), ("edit py", [18]), ("edit md", [21])]
    if len(reqs) != 24:
        groups = [(f"r{i}", [i]) for i in range(len(reqs))]
    def show(name, pol):
        res = [replay(r, pol) for r in reqs]
        cells = []
        for n, idx in groups:
            if idx:
                cells.append(1000 * sum(res[i][0] for i in idx) / sum(res[i][1] for i in idx))
        six = sum(cells[:6]) / max(1, min(6, len(cells)))
        blk = sum(res[i][2].get("block", 0) for i in range(len(reqs)))
        print(f"{name:44s} " + " ".join(f"{v:7.1f}" for v in cells) + f"  six {six:5.1f}  blocks {blk}")
        return six, cells
    print(f"{len(reqs)} requests, {sum(r['p1'] - r['p0'] for r in reqs)} tokens; tok/s by the cost model")
    print(f"{'policy':44s} " + " ".join(f"{n:>7s}" for n, _ in groups))
    base, bcells = show("the chain (as served)", pol_chain)
    show("block, share >= 0.9", make_rule(0.9))
    show("  + splice", make_rule(0.9, do_splice=True))
    show("  + splice, kept >= 2.5", make_rule(0.9, do_splice=True, learner=keep_learner(2.5)))
    show("  + splice, kept >= 2.5, copy 0.5", make_rule(0.9, do_splice=True, learner=keep_learner(2.5), copy=0.5))
    show("  + kept >= 2.5, copy 0.5 (no splice)", make_rule(0.9, learner=keep_learner(2.5), copy=0.5))
    show("  + splice, kept >= 2.5, copy 0.3", make_rule(0.9, do_splice=True, learner=keep_learner(2.5), copy=0.3))
    show("  + splice, kept >= 2.5, after lookup 2", make_rule(0.9, do_splice=True, learner=keep_learner(2.5), after_lookup=2))
    show("share >= 0.95, splice, kept >= 2.5, copy 0.5", make_rule(0.95, do_splice=True, learner=keep_learner(2.5), copy=0.5))
    show("share >= 0.99, splice, kept >= 2.5, copy 0.5", make_rule(0.99, do_splice=True, learner=keep_learner(2.5), copy=0.5))
    show("share >= 0.8, splice, kept >= 2.5, copy 0.5", make_rule(0.8, do_splice=True, learner=keep_learner(2.5), copy=0.5))
    # the settings: the mean of the groups' gains over the chain, none of them losing more than half a percent
    best = []
    for p1 in (0.8, 0.9, 0.95, 0.99):
        for q in (0.4, 0.5, 0.6):
            for pm in (0.35, 0.45, 0.55):
                for th in (2.0, 2.5, 3.0):
                    for ev in (8, 12, 24):
                        pol = make_rule(p1, q, pm, do_splice=True, learner=keep_learner(th, ev), copy=0.5)
                        res = [replay(r, pol) for r in reqs]
                        cells = [1000 * sum(res[i][0] for i in idx) / sum(res[i][1] for i in idx) for n, idx in groups if idx]
                        gains = [c / b - 1 for c, b in zip(cells, bcells)]
                        best.append((sum(gains) / len(gains), min(gains), p1, q, pm, th, ev))
    best.sort(reverse=True)
    print("the rule with the splice, the learner and the copy guard: the best settings by the mean gain of the nine groups (mean, worst group; share, qmin, pmin, kept, trial every)")
    for b in best[:8]:
        print(f"  {100 * b[0]:+.2f} %  {100 * b[1]:+.2f} %   {b[2]} {b[3]} {b[4]} {b[5]} {b[6]}")
    ok = [b for b in best if b[1] >= -0.005]
    print("  with no group losing more than 0.5 %:", "; ".join(f"{100 * b[0]:+.2f} % ({b[2]} {b[3]} {b[4]} {b[5]} {b[6]})" for b in ok[:4]) or "none")
