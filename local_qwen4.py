"""The baseline the original left out: Qwen 4 itself on the same puzzles, with thinking on and off.

Talks to a llama-server on this Mac. Resumable. Takes N items of each set, spread over chain lengths; the organ is compared on the same items.
"""
import argparse, json, re, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["think", "nothink"])
ap.add_argument("--sets", nargs="+", default=["rule_swap", "deep", "nonsense", "long"])
ap.add_argument("-n", type=int, default=40)
ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--max-tokens", type=int, default=6000)
ap.add_argument("--port", type=int, default=8091)
a = ap.parse_args()
data = json.load(open("cache/puzzles.json"))["sets"]
out = Path(f"results/local_{a.mode}.jsonl")
done = {(r["set"], r["i"]) for r in map(json.loads, open(out))} if out.exists() else set()


def read(txt):
    """The stated answer: the opening word if the reply opens with it (the prompt asks for one word), else the last one mentioned."""
    t = re.sub(r"[*_#\s]+", " ", txt.lower()).strip()
    m = re.match(r"(?:final answer:? |answer:? )?(positive|negative)\b", t)
    hits = re.findall(r"\b(positive|negative)\b", t)
    return m[1] if m else hits[-1] if hits else None


def ask(job):
    s, i = job
    body = {"messages": [{"role": "user", "content": data[s][i]["prompt"]}], "temperature": 0, "seed": 0,
            "max_tokens": a.max_tokens,
            "chat_template_kwargs": {"enable_thinking": a.mode == "think"}}
    t = time.time()
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=3600))
    c = r["choices"][0]
    txt = c["message"].get("content") or ""  # the answer only; the thinking is in a separate field
    ans = read(txt) if c["finish_reason"] == "stop" else None  # an unfinished reply counts as wrong
    gold = data[s][i]["gold_sign"]
    return {"set": s, "i": i, "gold": gold, "answer": ans, "text": txt[:1500], "thinking_chars": len(c["message"].get("reasoning_content") or ""), "finish": c["finish_reason"],
            "ok": int(ans is not None and (ans == "positive") == (gold > 0)), "out": r["usage"]["completion_tokens"], "sec": round(time.time() - t, 1)}




def balanced(s):
    """Item order that cycles through the chain lengths, so any first-N cut has every length."""
    by = {}
    for i, r in enumerate(data[s]):
        by.setdefault(r["length"], []).append(i)
    return [i for tup in zip(*by.values()) for i in tup]


order = {s: balanced(s)[:a.n] for s in a.sets}
jobs = [(s, order[s][k]) for k in range(a.n) for s in a.sets if k < len(order[s]) and (s, order[s][k]) not in done]
with open(out, "a") as f, ThreadPoolExecutor(a.workers) as ex:
    for r in ex.map(ask, jobs):
        f.write(json.dumps(r) + "\n")
        f.flush()
rows = [json.loads(l) for l in open(out)]
for s in data:
    x = [r for r in rows if r["set"] == s]
    if x:
        print(f"{a.mode:8s}{s:10s} n={len(x):3d}  acc {sum(r['ok'] for r in x) / len(x):.3f}  mean tokens {sum(r['out'] for r in x) / len(x):.0f}"
              f"  mean sec {sum(r['sec'] for r in x) / len(x):.0f}  cut off {sum(r['finish'] == 'length' for r in x)}")
