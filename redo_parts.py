"""Recompute the per-skill diagnosis from the saved organs (the first version sampled only puzzles whose answer is Positive)."""
import json, sys, torch
import organ as O
hosts = {}
for f in sys.argv[1:]:
    r = json.load(open(f)); h = hosts.setdefault(r["host"], None) or O.Host(r["host"]); hosts = {r["host"]: h}
    o = O.make(h); o.load_state_dict(torch.load(f"cache/organs/{r['host']}_{r['core']}_s{r['seed']}.pt", weights_only=True))
    r["parts"] = O.parts(o, h); json.dump(r, open(f, "w"))
    print(f"{f:50s}", {k: round(v, 3) for k, v in r["parts"].items()}, flush=True)
