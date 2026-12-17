"""Train and test the organ on a frozen host, with the controls the original left out.

Host  = where token vectors come from: smol | qwen25 | qwen4 | qwen4_embed (embedding table only, no layers run)
        | noise (one random vector per token id: no language model at all)
        | noise_order (the same plus a random marker for the word's place in its sentence; still no language model)
Core  = the 43,031 "reasoning" weights: donor (trained in Qwen2.5-7B, frozen) | random (never trained, frozen)
"""
import argparse
import copy
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from extract import HOSTS
from third_party.cortex_graft_o2 import CortexGraftO2Organ, build_punctuation_delim_ids, split_clause_spans
from third_party.cortex_puzzles import compute_perception_aux_loss

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
PUZ = json.load(open("cache/puzzles.json"))
if Path("cache/puzzles_rules.json").exists():  # round two: the rules change in every prompt
    PUZ["sets"].update(json.load(open("cache/puzzles_rules.json"))["sets"])
TESTS = ["deep", "new_nouns", "passive", "synonyms", "nonsense", "rule_swap", "long", "deep_rules", "long_rules"]
SCALARS = ["id_log_gain", "head_log_gain", "log_temp", "null_logit"]  # 1 + 2 + 1 + 1 = 5 numbers
# Pieces of the 43,031-number core, for the "which piece matters" test.
PIECES = {
    "reader": ("clause_qkv", "clause_out", "clause_ln", "pool_proj", "wedge_q", "wedge_k", "ptr_single", "clause_role",
               "clause_op_head", "clause_stop_vec"),
    "routing": ("id_log_gain", "w_metric_heads", "head_log_gain", "log_temp", "null_logit"),
    "stopping": ("ent_gate", "stop_head"),
    "output": ("inject_mlp", "inject_gate"),
}
K = 20  # tokens per clause, as in the original


class Head:
    """The host's own frozen output layers: final state -> logits."""

    def __init__(self, kind, path, pos, neg, d):
        self.kind = kind
        f = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device=DEV)
        if kind == "noise":
            g = torch.Generator().manual_seed(5)
            self.pos, self.neg = (torch.randn(2, d, generator=g).to(DEV) for _ in range(2))
            self.w, self.eps = torch.ones(d, device=DEV), 1e-6
            return
        lm = np.load(path / "lm_head.npy", mmap_mode="r")
        self.lm = lm
        self.pos, self.neg = f(lm[pos]), f(lm[neg])
        if kind == "qwen4":
            m = np.load(path / "mixer.npz")
            self.norm, self.down, self.up = f(m["norm"]).view(4, d), f(m["down"]), f(m["up"])
        else:
            m = np.load(path / "norm.npz")
            self.w, self.eps = f(m["w"]), float(m["eps"])

    def final(self, h, delta=None):
        if self.kind == "qwen4":  # the organ's push is added to all four residual streams, before the frozen mixer
            s = h.view(h.shape[0], 4, -1)
            if delta is not None:
                s = s + delta[:, None]
            s = s * torch.rsqrt(s.pow(2).mean(-1, keepdim=True) + 1e-6) * (1 + self.norm)
            mix = F.silu(s.flatten(1) @ self.down.T / 4) @ self.up.T
            return (torch.sigmoid(mix).view_as(s) * s).mean(1)
        if delta is not None:
            h = h + delta
        return h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + self.eps) * self.w

    def margin(self, h, delta=None):
        x = self.final(h, delta)
        return torch.logsumexp(x @ self.pos.T, -1) - torch.logsumexp(x @ self.neg.T, -1)

    def topk(self, h, ids, delta=None):
        if self.kind == "noise":
            return None
        w = torch.tensor(np.asarray(self.lm[ids.cpu().numpy()]), dtype=torch.float32, device=DEV)
        return torch.einsum("bd,bkd->bk", self.final(h, delta), w)


class Host:
    def __init__(self, name, big=False):
        from transformers import AutoTokenizer
        self.name = name
        base = {"qwen4_embed": "qwen4", "noise": "qwen4", "noise_order": "qwen4"}.get(name, name)
        self.random = name.startswith("noise")
        self.path = Path("cache") / (base + ("_big" if big else ""))
        mid = "hmid.npy"
        if base == "qwen4":  # all rounds in one folder; round three reads layer 20, picked by the probe
            self.path, mid = Path("cache/qwen4_all"), "layer_20.npy" if big else "hmid.npy"
        self.tok = AutoTokenizer.from_pretrained(HOSTS[base][0])
        self.ids = np.load(self.path / "ids.npy")
        self.off = np.load(self.path / "offsets.npy")
        self.rows = [tuple(r) for r in json.load(open(self.path / "rows.json"))]
        self.embed = np.load(self.path / "embed.npy", mmap_mode="r")
        self.hmid = np.load(self.path / mid, mmap_mode="r")
        hl = np.load(self.path / "hlast.npy")
        self.hmid2, self.cut = None, len(self.ids)
        two = Path(str(self.path) + "_rules")
        if (two / "rows.json").exists():
            self.hmid2 = np.load(two / "hmid.npy", mmap_mode="r")
            self.off = np.concatenate([self.off, np.load(two / "offsets.npy")[1:] + self.cut])
            self.ids = np.concatenate([self.ids, np.load(two / "ids.npy")])
            self.rows += [tuple(r) for r in json.load(open(two / "rows.json"))]
            hl = np.concatenate([hl, np.load(two / "hlast.npy")])
        self.d = self.embed.shape[1]
        if self.random:
            rng = np.random.default_rng(99)
            self.table = rng.standard_normal((self.embed.shape[0], self.d)).astype(np.float16)
            self.place = rng.standard_normal((K, self.d)).astype(np.float16)
            hl = np.repeat(rng.standard_normal((1, self.d)).astype(np.float16), len(hl), 0)
        self.hl = hl
        one = lambda w: [t[0] for t in (self.tok.encode(x, add_special_tokens=False) for x in (w, " " + w)) if len(t) == 1]
        kind = "noise" if self.random else ("qwen4" if base == "qwen4" else "std")
        self.head = Head(kind, self.path, one("Positive"), one("Negative"), self.d)
        self.delims = build_punctuation_delim_ids(self.tok)
        self.nouns = {self.tok.encode(" " + w, add_special_tokens=False)[0] for w in PUZ["train_nouns"]}
        self.index = {}
        for r, (s, i) in enumerate(self.rows):
            self.index.setdefault(s, []).append(r)

    def vectors(self, r):
        a, b = self.off[r], self.off[r + 1]
        ids = self.ids[a:b]
        if self.random:
            v = self.table[ids]
            return ids, v, v
        e = np.asarray(self.embed[ids])
        if self.name == "qwen4_embed":
            return ids, e, e
        return ids, e, np.asarray(self.hmid[a:b] if a < self.cut else self.hmid2[a - self.cut:b - self.cut])

    def item(self, r, labels=False):
        ids, h0, hm = self.vectors(r)
        tids = ids.tolist()
        spans = split_clause_spans(tids, self.delims, min_tokens=2, max_clauses=400, max_tok_per_clause=K)
        M, kk = len(spans), min(K, max(e - s for s, e in spans))
        c0, cm = np.zeros((M, kk, self.d), np.float16), np.zeros((M, kk, self.d), np.float16)
        mask = np.zeros((M, kk), bool)
        for m, (s, e) in enumerate(spans):
            n = min(e - s, kk)
            c0[m, :n], cm[m, :n], mask[m, :n] = h0[s:s + n], hm[s:s + n], True
            if self.name == "noise_order":
                cm[m, :n] += self.place[:n]
        it = {"c_h0": torch.from_numpy(c0), "c_hm": torch.from_numpy(cm), "c_tmask": torch.from_numpy(mask),
              "h_last": torch.from_numpy(self.hl[r].astype(np.float32))}
        if labels:
            s, i = self.rows[r]
            it.update(self.labels(tids, spans, PUZ["sets"][s][i].get("flip") or ["opposes", "inverts", "reversed"]))
        return it

    def labels(self, tids, spans, flip):
        """The original's training labels: a text parser marks source, target, flip/keep and end sign per sentence."""
        M = len(spans)
        t = dict(tgt_query_clause=-1, tgt_roles=[2] * M, tgt_single=[-1] * M, tgt_w_src=[-1] * M, tgt_w_dst=[-1] * M,
                 tgt_ops=[-100] * M, tgt_stop_vec=[[0.0, 0.0] for _ in range(M)], tgt_stop_mask=[0] * M)
        for m, (s, e) in enumerate(spans):
            st = tids[s:s + min(e - s, K)]
            txt = self.tok.decode(st).strip()
            pos = [k for k, x in enumerate(st) if x in self.nouns]
            if txt.startswith("Start at ") and len(pos) == 1:
                t["tgt_query_clause"], t["tgt_single"][m] = m, pos[0]
            elif txt.startswith("-") and " ends " in txt and len(pos) == 1:
                t["tgt_roles"][m], t["tgt_single"][m], t["tgt_stop_mask"][m] = 1, pos[0], 1
                t["tgt_stop_vec"][m] = [0.95, 0.0] if " ends positive" in txt.lower() else [-0.95, 0.0]
            elif txt.startswith("-") and len(pos) == 2:
                t["tgt_roles"][m], t["tgt_w_src"][m], t["tgt_w_dst"][m] = 0, pos[0], pos[1]
                t["tgt_ops"][m] = int(any(f" {v} " in txt.lower() for v in flip))
        assert t["tgt_query_clause"] >= 0 and t["tgt_roles"].count(1) == 4
        return t


def collate(items):
    B, M, k, d = len(items), max(i["c_h0"].shape[0] for i in items), max(i["c_h0"].shape[1] for i in items), items[0]["c_h0"].shape[2]
    a, b = torch.zeros(B, M, k, d), torch.zeros(B, M, k, d)
    t, c = torch.zeros(B, M, k, dtype=torch.bool), torch.zeros(B, M, dtype=torch.bool)
    for n, i in enumerate(items):
        m, kk = i["c_tmask"].shape
        a[n, :m, :kk], b[n, :m, :kk], t[n, :m, :kk], c[n, :m] = i["c_h0"].float(), i["c_hm"].float(), i["c_tmask"], True
    return {"c_h0": a.to(DEV), "c_hm": b.to(DEV), "c_tmask": t.to(DEV), "c_mask": c.to(DEV),
            "h_last": torch.stack([i["h_last"] for i in items]).to(DEV)}


def run(organ, host, batch, **kw):
    # The organ scales its push by the size of the final state. Qwen 4 has four streams, so use their mean.
    full = batch["h_last"]
    b = dict(batch, h_last=full.view(full.shape[0], -1, host.d).mean(1))
    return organ(b, **kw)


@torch.no_grad()
def evaluate(organ, host, name, bs=8):
    organ.eval()
    rs, gold = host.index[name], [r["gold_sign"] for r in PUZ["sets"][name]]
    steps = 12 if not name.startswith("long") else 40  # the original uses 12; a 32-link chain needs more
    ok, base = [], []
    if name.startswith("long"):
        bs = 2
    for i in range(0, len(rs), bs):
        b = collate([host.item(r) for r in rs[i:i + bs]])
        out = run(organ, host, b, max_steps_override=steps)
        m, m0 = host.head.margin(b["h_last"], out["delta_h"]).tolist(), host.head.margin(b["h_last"]).tolist()
        ok += [int((x > 0) == (g > 0)) for x, g in zip(m, gold[i:i + bs])]
        base += [int((x > 0) == (g > 0)) for x, g in zip(m0, gold[i:i + bs])]
    return ok, base


@torch.no_grad()
def parts(organ, host, name="deep", n=150):
    """Where does it break? Share of lines read correctly, per skill, then the walk, then the spoken answer."""
    organ.eval()
    hit = {k: [] for k in ("start line", "line type", "source+target", "keep/flip", "ending sign", "walk result")}
    pick = [i for i in range(len(host.index[name])) if (i // 2) % 2 == 0][:n]  # even and odd items: answers alternate in pairs
    rs, gold = [host.index[name][i] for i in pick], [PUZ["sets"][name][i]["gold_sign"] for i in pick]
    assert abs(np.mean(gold)) < 0.05
    for r, g in zip(rs, gold):
        it = host.item(r, labels=True)
        b = collate([it])
        o = run(organ, host, b, max_steps_override=12)
        k = b["c_h0"].shape[2]
        role, op = o["fact_role_logits"][0].argmax(-1).tolist(), o["op_logits"][0].argmax(-1)
        M = organ.d4_basis[op]  # the fixed 2x2 matrix picked for each line
        flips = (M[:, 0, 0] < 0).tolist()
        pair, sv = o["wedge_masked"][0].argmax(-1).tolist(), o["v_stop_clauses"][0, :, 0].tolist()
        hit["start line"].append(int(o["q_clause_logits"][0].argmax()) == it["tgt_query_clause"])
        hit["walk result"].append((float(o["u_final"][0, 0]) > 0) == (g > 0))
        for m, t in enumerate(it["tgt_roles"]):
            hit["line type"].append(role[m] == t)
            if t == 0:
                hit["source+target"].append(pair[m] == it["tgt_w_src"][m] * k + it["tgt_w_dst"][m])
                hit["keep/flip"].append(flips[m] == bool(it["tgt_ops"][m]))
            elif t == 1:
                hit["ending sign"].append((sv[m] > 0) == (it["tgt_stop_vec"][m][0] > 0))
    return {k: float(np.mean(v)) for k, v in hit.items()}


@torch.no_grad()
def chat_kl(organ, host):
    if host.random:
        return None
    W = np.asarray(host.head.lm).astype(np.float32)
    kl = []
    for r in host.index["chat_test"]:
        b = collate([host.item(r)])
        dl = run(organ, host, b, max_steps_override=12)["delta_h"]
        lp = [torch.log_softmax(torch.from_numpy(W @ host.head.final(b["h_last"], x)[0].cpu().numpy()).double(), -1) for x in (None, dl)]
        kl.append(float((lp[0].exp() * (lp[0] - lp[1])).sum() / np.log(2)))
    return float(np.mean(kl))


def train(organ, host, *, donor, steps, lr, seed, log=True, rules=""):
    """Same losses and schedule as the original (run_v45b for the donor, run_v47 for the socket)."""
    rng = random.Random(seed)
    torch.manual_seed(seed)
    tr = {L: [] for L in range(4)}
    for r, p in zip(host.index["train" + rules], PUZ["sets"]["train" + rules]):
        tr[p["length"]].append((host.item(r, labels=True), p["gold_sign"]))
    chat = [host.item(r) for r in host.index["chat_train"]]
    if not host.random:
        W = np.asarray(host.head.lm).astype(np.float32)
        for it in chat:
            x = host.head.final(it["h_last"][None].to(DEV))[0].cpu().numpy()
            it["top"] = torch.from_numpy(np.argsort(-(W @ x))[:64].copy())
        del W
    params = [p for p in organ.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.08)
    warm = int(steps * (0.34 if donor else 0.20))
    best, best_state, t0 = -1, None, time.time()
    for step in range(1, steps + 1):
        organ.train()
        if step <= warm:
            w, horizon = ([0.40, 0.60, 0, 0] if donor else [0.35, 0.65, 0, 0]), 4
        else:
            w, horizon = [0.14, 0.24, 0.30, 0.32], rng.choice([6, 7, 8, 9])
        pick = [rng.choice(tr[L]) for L in rng.choices(range(4), w, k=16)]
        items, gold = [p[0] for p in pick], [p[1] for p in pick]
        b = collate(items)
        out = run(organ, host, b, max_steps_override=horizon)
        m = host.head.margin(b["h_last"], out["delta_h"])
        dm = m - host.head.margin(b["h_last"]).detach()
        y = torch.tensor([0.995 if g > 0 else 0.005 for g in gold], device=DEV)
        loss = F.binary_cross_entropy_with_logits(m, y) + 0.75 * F.binary_cross_entropy_with_logits(dm / 2.2, y)
        loss = loss + 0.90 * compute_perception_aux_loss(out, items, b["c_mask"], b["c_h0"].shape[2], DEV)
        loss = loss + 0.25 * (1 - out["conf_gate"]).pow(2).mean() + 0.0005 * out["delta_h"].pow(2).mean()
        if donor:
            ramp = min(1.0, max(0.0, (step - 0.55 * steps) / (0.30 * steps)))
            loss = loss + 0.05 * ramp * out["stiefel_loss"] + 0.06 * ramp * out["involutory_loss"]
        cs = rng.sample(chat, 4)
        cb = collate(cs)
        co = run(organ, host, cb, max_steps_override=6)
        tgt = torch.full_like(cb["c_mask"], 2, dtype=torch.long).masked_fill(~cb["c_mask"], -100)
        lc = 2.0 * co["delta_h"].pow(2).mean() + 0.8 * co["conf_gate"].pow(2).mean() + 0.5 * F.cross_entropy(
            co["fact_role_logits"].reshape(-1, 3), tgt.reshape(-1), ignore_index=-100)
        if not host.random:
            top = torch.stack([c["top"] for c in cs])
            lc = lc + 1.5 * F.mse_loss(host.head.topk(cb["h_last"], top, co["delta_h"]), host.head.topk(cb["h_last"], top).detach())
        opt.zero_grad(set_to_none=True)
        (loss + lc).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.5)
        opt.step()
        sched.step()
        if step % 100 == 0 or step == steps:
            acc = float(np.mean(evaluate(organ, host, "dev" + rules, bs=16)[0]))
            if log:
                print(f"    step {step:4d}  loss {loss.item():.3f}  dev {acc:.3f}  {time.time() - t0:.0f}s", flush=True)
            if acc >= best and step >= 0.6 * steps:
                best, best_state = acc, copy.deepcopy({k: v.detach().cpu() for k, v in organ.state_dict().items()})
    organ.load_state_dict({k: v.to(DEV) for k, v in best_state.items()})
    return best


def make(host):
    return CortexGraftO2Organ(d_llm=host.d, d_id=128, d_sem=64, n_heads=2, d_head=32, max_steps=10).to(DEV)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("host")
    ap.add_argument("core", help="only:PIECE+PIECE = random core with just those pieces taken from the donor; train = make the donor core in this host; random5 = random core, only its 5 routing scalars are trained")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--lr", type=float, help="default: the author's rate")
    ap.add_argument("--tests", nargs="*", default=TESTS)
    ap.add_argument("--big", action="store_true", help="round three: 1,500 rule-changing puzzles, layer picked by the probe")
    ap.add_argument("--rules", action="store_true", help="round two: train on puzzles whose rules change in every prompt")
    a = ap.parse_args()
    host = Host(a.host, a.big)
    torch.manual_seed(1000 + a.seed)
    organ = make(host)
    donor = a.core == "train"
    if a.core == "donor":
        info = organ.load_geometric_core_from(torch.load("cache/donor_core.pt", weights_only=True))
        print("loaded core", info)
    if a.core.startswith("only:"):
        pre = tuple(x for p in a.core[5:].split("+") for x in PIECES[p])
        don, own = torch.load("cache/donor_core.pt", weights_only=True), organ.state_dict()
        took = [k for k in own if k.startswith(pre) and not organ.is_socket_param(k)]
        organ.load_state_dict({**own, **{k: don[k].to(DEV) for k in took}})
        print("trained numbers taken from the donor:", sum(own[k].numel() for k in took))
    else:
        assert a.core in ("train", "donor", "random", "random5"), a.core
    counts = organ.freeze_geometric_core(not donor)
    if a.core == "random5":
        for n in SCALARS:
            getattr(organ, n).requires_grad = True
    core = {n: p.detach().clone() for n, p in organ.named_parameters() if not p.requires_grad}
    steps = a.steps or (1600 if donor else 700)
    print(f"{a.host} / core={a.core} / seed {a.seed} / {counts}", flush=True)
    dev = train(organ, host, donor=donor, steps=steps, lr=a.lr or (2.6e-3 if donor else 3.2e-3), seed=a.seed,
                rules="_rules_big" if a.big else "_rules" if a.rules else "")
    a.core += ("_big" if a.big else "_rules" if a.rules else "") + (f"_lr{a.lr:g}" if a.lr else "")
    state = {k: v.cpu() for k, v in organ.state_dict().items()}
    Path("cache/organs").mkdir(exist_ok=True)
    torch.save(state, f"cache/organs/{a.host}_{a.core}_s{a.seed}.pt")
    if donor and a.host == "qwen25":  # `noise_order train` = the whole organ trained with no language model anywhere
        torch.save(state, "cache/donor_core.pt")
    else:
        assert all(torch.equal(core[n], p) for n, p in organ.named_parameters() if n in core), "frozen core changed"
    res = {"host": a.host, "core": a.core, "seed": a.seed, "steps": steps, "params": counts, "dev": dev, "sets": {}}
    for t in a.tests:
        if t not in host.index:
            continue
        ok, base = evaluate(organ, host, t)
        res["sets"][t] = {"ok": ok, "base_ok": base}
        print(f"  {t:10s} organ {np.mean(ok):.3f}   host alone, one-word guess {np.mean(base):.3f}", flush=True)
    if "deep" in host.index:
        res["parts"] = parts(organ, host)
        print("  parts on deep:", {k: round(v, 3) for k, v in res["parts"].items()}, flush=True)
    res["chat_kl_bits"] = chat_kl(organ, host)
    print("  chat KL bits", res["chat_kl_bits"], flush=True)
    json.dump(res, open(f"results/{a.host}_{a.core}_s{a.seed}.json", "w"))


if __name__ == "__main__":
    main()
