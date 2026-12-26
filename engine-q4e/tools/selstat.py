#!/usr/bin/env python3
# selstat.py DUMP [NL]: Q4E_SELDUMP's records (T, then NL x T x 8 picks) -> how many distinct experts a window has, a layer.
# Windows of one token (plain decode) are also cut into sliding windows of 2..5 consecutive tokens.
import struct, sys
from collections import defaultdict

NL = int(sys.argv[2]) if len(sys.argv) > 2 else 40
data = open(sys.argv[1], "rb").read()
o = 0
wins = []          # (T, [layer][t] -> tuple of 8 picks)
singles = []       # [layer] -> picks of single-token windows, in order
while o < len(data):
    (T,) = struct.unpack_from("<i", data, o)
    o += 4
    lay = []
    for _ in range(NL):
        v = struct.unpack_from("<%di" % (T * 8), data, o)
        o += 4 * T * 8
        lay.append([tuple(v[8 * t:8 * t + 8]) for t in range(T)])
    wins.append((T, lay))
    if T == 1:
        singles.append([lay[l][0] for l in range(NL)])

def report(name, groups):
    by = defaultdict(lambda: [0, 0, 0])   # T -> windows*layers, entries, distinct
    for T, lay in groups:
        for l in range(NL):
            ent = [e for t in range(T) for e in lay[l][t]]
            b = by[T]
            b[0] += 1
            b[1] += len(ent)
            b[2] += len(set(ent))
    for T in sorted(by):
        n, e, d = by[T]
        print(f"{name} T {T}: {n // NL} windows, entries {e / n:.1f} a layer, distinct {d / n:.2f} ({100 * (1 - d / e):.1f} % shared)")

report("windows", [w for w in wins if w[0] > 1])
if singles:
    for T in range(2, 6):
        g = []
        for i in range(0, len(singles) - T + 1):
            g.append((T, [[singles[i + t][l] for t in range(T)] for l in range(NL)]))
        report("sliding", g)
