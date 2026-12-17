"""Zero-parameter baseline: read the rules and facts out of the prompt text, then walk the chain."""
import json
import re

import numpy as np


def solve(prompt):
    rules, body = prompt.split("Facts:\n")
    sign_of = {}
    for line in rules.split("\n"):
        s = -1 if re.search(r"\bFLIPS?\b", line) else 1
        for a, words, b in re.findall(r'"([XY]) ([^"]+) ([XY])"', line):
            sign_of[words] = (s, a == "X")  # which side of the sentence the source sits on
    nxt = {}
    for line in re.findall(r"^- (.+?)\.$", body, re.M):
        m = re.match(r"(\w+) ends (positive|negative)$", line)
        if m:
            nxt[m[1]] = (None, 1 if m[2] == "positive" else -1)
            continue
        a, words, b = re.match(r"(\w+) (.+) (\w+)$", line).groups()
        s, forward = sign_of[words]
        nxt[a if forward else b] = (b if forward else a, s)
    cur, sign = re.search(r"Start at (\w+)\.", body)[1], 1
    while cur:
        cur, s = nxt[cur]
        sign *= s
    return sign


if __name__ == "__main__":
    out = {}
    for name, rows in json.load(open("cache/puzzles.json"))["sets"].items():
        ok = []
        for r in rows:
            try:
                ok.append(int(solve(r["prompt"]) == r["gold_sign"]))
            except Exception as e:
                ok.append(0)
                err = repr(e)
        out[name] = ok
        print(f"{name:10s} n={len(ok):3d}  {np.mean(ok):.3f}", "" if all(ok) else err if "err" in dir() else "")
    json.dump(out, open("results/plain_python.json", "w"))
