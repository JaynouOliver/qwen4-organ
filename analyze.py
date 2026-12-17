"""Score every run and every prediction in BRIEF.md. Written before any Qwen 4 result existed.

Intervals: bootstrap over puzzles (and over seeds where there are several), 95%.
"Unseen wording" in P5 and P6 = passive + synonyms + nonsense pooled; each is also shown alone.
"""
import glob
import json
from collections import defaultdict

import numpy as np

rng = np.random.default_rng(0)
PUZ = json.load(open("cache/puzzles.json"))["sets"]
WORDING = ["passive", "synonyms", "nonsense"]
SETS = ["deep", "new_nouns", "passive", "synonyms", "nonsense", "rule_swap", "long", "deep_rules", "long_rules"]


def load():
    arms = defaultdict(dict)  # (host, core) -> set -> seeds x items
    kl = defaultdict(list)
    tmp = defaultdict(lambda: defaultdict(list))
    for f in sorted(glob.glob("results/*_s[0-9].json")):
        r = json.load(open(f))
        for s, v in r["sets"].items():
            tmp[(r["host"], r["core"])][s].append(v["ok"])
            if len(v["base_ok"]):
                new = np.array([v["base_ok"]], float)
                old = arms[(r["host"], "one-word guess")].setdefault(s, new)
                assert r["host"].startswith("noise") or (old != new).mean() < 0.02, (f, s, "host-alone score changed between runs")
        if r.get("chat_kl_bits") is not None:
            kl[(r["host"], r["core"])].append(r["chat_kl_bits"])
    for k, v in tmp.items():
        for s, x in v.items():
            arms[k][s] = np.array(x, float)
    return arms, kl


def boot(x, B=4000):
    """x: seeds x items. Resample seeds and items."""
    S, N = x.shape
    out = np.empty(B)
    for b in range(B):
        out[b] = x[rng.integers(S, size=S)][:, rng.integers(N, size=N)].mean()
    return x.mean(), *np.percentile(out, [2.5, 97.5])


def diff(x, y, B=4000):
    """Paired over items, seeds resampled separately."""
    N = x.shape[1]
    out = np.empty(B)
    for b in range(B):
        j = rng.integers(N, size=N)
        out[b] = x[rng.integers(len(x), size=len(x))][:, j].mean() - y[rng.integers(len(y), size=len(y))][:, j].mean()
    return x.mean() - y.mean(), *np.percentile(out, [2.5, 97.5])


def hosted():
    res = {}
    for mode in ("think", "nothink"):
        try:
            rows = [json.loads(l) for l in open(f"results/local_{mode}.jsonl")]
        except FileNotFoundError:
            continue
        for s in SETS:
            x = [r for r in rows if r["set"] == s]
            if x:
                res[(mode, s)] = ([r["i"] for r in x], np.array([[r["ok"] for r in x]], float))
    return res


f3 = lambda t: f"{100 * t[0]:5.1f} [{100 * t[1]:.1f}, {100 * t[2]:.1f}]"


def main():
    arms, kl = load()
    def pool(k, ss):
        n = min(len(arms[k][s]) for s in ss)  # some extra seeds ran only some sets
        return np.concatenate([arms[k][s][:n] for s in ss], 1)
    table = {}
    for k in arms:
        print(f"\n{k[0]} / {k[1]}   seeds {len(next(iter(arms[k].values())))}" + (f"   chat KL {np.mean(kl[k]):.2g} bits" if kl[k] else ""))
        for s in SETS + ["wording"]:
            if s == "wording":
                if not all(w in arms[k] for w in WORDING):
                    continue
                x = pool(k, WORDING)
            elif s in arms[k]:
                x = arms[k][s]
            else:
                continue
            t = boot(x)
            table["/".join(k) + "/" + s] = t
            print(f"   {s:10s} n={x.shape[1]:3d}  {f3(t)}")
    H = hosted()
    for (m, s), (_, x) in H.items():
        t = boot(x)
        table[f"qwen4/{m}/{s}"] = t
        print(f"Qwen 4 {m:8s}{s:10s} n={x.shape[1]:3d}  {f3(t)}")

    print("\nPREDICTIONS")
    # "The organ with no LLM" = the same trained core, fed random token vectors. The first version of this file said
    # ("noise", "random"); changed before any no-LLM run, after the random core failed on SmolLM2. Both are reported.
    D, R, N, B = ("qwen4", "donor"), ("qwen4", "random"), ("noise", "donor"), ("qwen4", "one-word guess")
    def p(name, need, fn):
        try:
            v, ok = fn()
            print(f"  {name}  {'HIT ' if ok else 'MISS'}  {need}:  {v}")
        except KeyError as e:
            print(f"  {name}  no data yet ({e})")
    m = lambda k, s: arms[k][s].mean()
    p("P1", "transplanted core on Qwen 4 >= 95%", lambda: (f3(boot(arms[D]["deep"])), m(D, "deep") >= .95))
    p("P2", "random core on Qwen 4 >= 90%", lambda: (f3(boot(arms[R]["deep"])), m(R, "deep") >= .90))
    p("P3", "no LLM at all >= 95%", lambda: (f3(boot(arms[N]["deep"])), m(N, "deep") >= .95))
    p("P4", "Qwen 4 thinking >= 95%", lambda: (f3(boot(H[("think", "deep")][1])), H[("think", "deep")][1].mean() >= .95))
    def p5():
        t = diff(pool(D, WORDING), pool(N, WORDING))
        return f3(t), t[0] >= .15
    p("P5", "unseen wording, Qwen 4 organ minus no-LLM organ >= 15 points", p5)
    p("P6", "unseen wording, Qwen 4 organ < 90%", lambda: (f3(boot(pool(D, WORDING))), pool(D, WORDING).mean() < .90))
    p("P7a", "rule swap, organ <= 20%", lambda: (f3(boot(arms[D]["rule_swap"])), m(D, "rule_swap") <= .20))
    p("P7b", "rule swap, Qwen 4 thinking >= 90%", lambda: (f3(boot(H[("think", "rule_swap")][1])), H[("think", "rule_swap")][1].mean() >= .90))
    p("P8a", "long chains, organ > 80%", lambda: (f3(boot(arms[D]["long"])), m(D, "long") > .80))
    p("P8b", "long chains, Qwen 4 with thinking off < 65% (free-form answer)", lambda: (f3(boot(H[("nothink", "long")][1])), H[("nothink", "long")][1].mean() < .65))
    p("", "    same, forced one-word answer", lambda: (f3(boot(arms[B]["long"])), m(B, "long") < .65))
    print("\nORGAN MINUS QWEN 4 THINKING, same puzzles (points)")
    for s in ("deep", "nonsense", "rule_swap", "long"):
        if ("think", s) in H:
            i, x = H[("think", s)]
            for k in (D, ("qwen4", "donor_big")):
                print(f"   {s:10s}{k[1]:10s} {f3(diff(arms[k][s][:, i], x))}")
    V2, V3 = ("qwen4", "donor_rules"), ("qwen4", "donor_big")
    both = lambda k: f"made-up verbs {f3(boot(arms[k]['nonsense']))}   rule swap {f3(boot(arms[k]['rule_swap']))}"
    p("P9", "rule-following organ: made-up >= 95 and swap >= 90", lambda: (both(V2), m(V2, "nonsense") >= .95 and m(V2, "rule_swap") >= .90))
    n2, n3 = ("noise_order", "donor_rules"), ("noise_order", "donor_big")
    p("P10", "same with no LLM: both <= 60", lambda: (both(n2), m(n2, "nonsense") <= .60 and m(n2, "rule_swap") <= .60))
    def p11():
        t = diff(arms[V2]["nonsense"], arms[("smol", "donor_rules")]["nonsense"])
        return f3(t), t[0] >= .10
    p("P11", "Qwen 4 beats SmolLM2 by >= 10 on made-up verbs", p11)
    p("P12", "round three: made-up >= 95 and swap >= 90", lambda: (both(V3), m(V3, "nonsense") >= .95 and m(V3, "rule_swap") >= .90))
    p("P13", "round three, no LLM: both <= 60", lambda: (both(n3), m(n3, "nonsense") <= .60 and m(n3, "rule_swap") <= .60))
    json.dump(table, open("results/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
