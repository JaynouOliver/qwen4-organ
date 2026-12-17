"""Run a frozen host model over every prompt, one layer at a time, and save what the organ reads.

Only one layer is in memory at once, so a 31 GB Qwen 4 runs on a 24 GB Mac.
Saves per host: token ids, the static embedding of each token, the middle-layer state of each token,
the final state of the last token, and the frozen output head.
"""
import argparse
import gc
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from transformers import AutoTokenizer

import sets

HOSTS = {  # repo, middle layer (about 65% depth, like the original's 18/28, 16/24, 11/16)
    "smol": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", 16),
    "qwen25": ("mlx-community/Qwen2.5-7B-Instruct-8bit", 18),
    "qwen4": ("mlx-community/Qwen4-35B-A3B-4bit-text", 26),
}
CHUNK_TOKENS = {"smol": 120_000, "qwen25": 60_000, "qwen4": 45_000}


def np16(a):
    return np.array(a.astype(mx.float16))


def shared_nouns(toks):
    ok = lambda w: all(len(t.encode(" " + w, add_special_tokens=False)) == 1 for t in toks)
    seen, bank = set(), []
    for w in sets.CANDIDATE_NOUNS:
        if w not in seen and ok(w):
            seen.add(w)
            bank.append(w)
    assert len(bank) >= 52, len(bank)
    extra = [w for w in dict.fromkeys(sets.MORE_NOUNS) if w not in seen and ok(w)]
    return bank[:32], bank[32:52], bank + extra


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("host", choices=HOSTS)
    ap.add_argument("--only", nargs="*", help="limit to these sets")
    ap.add_argument("--rules", action="store_true", help="round two: puzzles whose rules change in every prompt")
    ap.add_argument("--layers", type=int, nargs="*", default=[], help="also save the states after these layers, as layer_N.npy")
    ap.add_argument("--out", help="other output folder")
    ap.add_argument("--big", action="store_true", help="round three: 1,500 rule-changing training puzzles plus every test set")
    ap.add_argument("--all", action="store_true", help="every set of every round in one go")
    ap.add_argument("--mid", type=int, help="layer the organ reads")
    args = ap.parse_args()
    repo, mid = HOSTS[args.host]
    mid = args.mid or mid
    args.rules = args.rules or args.big or args.all
    if args.all:
        args.out = args.host + "_all"
    if args.big:
        args.out = args.host + "_big"
    out = Path("cache") / (args.out or args.host + ("_rules" if args.rules else ""))
    out.mkdir(parents=True, exist_ok=True)

    toks = {h: AutoTokenizer.from_pretrained(r) for h, (r, _) in HOSTS.items()}
    tok = toks[args.host]
    train_nouns, unseen_nouns, all_nouns = shared_nouns(list(toks.values()))
    data = sets.build_rules(train_nouns, all_nouns) if args.rules else sets.build(train_nouns, unseen_nouns, all_nouns)
    json.dump({"train_nouns": train_nouns, "unseen_nouns": unseen_nouns, "n_all_nouns": len(all_nouns), "sets": data},
              open("cache/puzzles_rules.json" if args.rules else "cache/puzzles.json", "w"))

    def chat(p):
        kw = {"enable_thinking": False} if args.host == "qwen4" else {}
        return tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True, **kw)

    rows = [(s, i, chat(r["prompt"])) for s, rs in data.items() for i, r in enumerate(rs)]
    if args.big or args.all:
        skip = () if args.all else ("train", "dev", "train_rules", "dev_rules")
        rows = [(s, i, chat(r["prompt"])) for s, rs in {**sets.build(train_nouns, unseen_nouns, all_nouns), **data}.items()
                if s not in skip for i, r in enumerate(rs)]
    if args.big or args.all or not args.rules:
        rows += [("chat_train", i, chat(p)) for i, p in enumerate(sets.CHAT_TRAIN)]
        rows += [("chat_train", len(sets.CHAT_TRAIN) + i, p) for i, p in enumerate(sets.CHAT_TRAIN_RAW)]
        rows += [("chat_test", i, p) for i, p in enumerate(sets.CHAT_TEST)]
    if args.only:
        rows = [r for r in rows if r[0] in args.only]
    ids = [tok.encode(t, add_special_tokens=False) for _, _, t in rows]
    n_tok = sum(map(len, ids))
    print(f"{args.host}: {len(rows)} prompts, {n_tok} tokens, longest {max(map(len, ids))}", flush=True)

    is4 = args.host == "qwen4"
    if is4:
        from mlx_vlm import load as vload
        load = lambda: vload(repo, lazy=True)[0].language_model
    else:
        from mlx_lm import load as lload
        load = lambda: lload(repo, lazy=True)[0]

    model = load()
    d = model.args.hidden_size
    n_layers = len(model.model.layers)

    # Frozen output head, saved once.
    lin = lambda m: m.weight if not hasattr(m, "scales") else mx.dequantize(
        m.weight, m.scales, m.biases, m.group_size, m.bits)
    tied = not hasattr(model, "lm_head")
    head = lin(model.model.embed_tokens if tied else model.lm_head)
    np.save(out / "lm_head.npy", np16(head))
    np.save(out / "embed.npy", np16(lin(model.model.embed_tokens)))
    if is4:
        m = model.model.hyper_connection_mixer
        np.savez(out / "mixer.npz", norm=np16(m.hc_norm.weight), down=np16(lin(m.input_mix_weight_down)),
                 up=np16(lin(m.input_mix_weight_up)))
    else:
        np.savez(out / "norm.npz", w=np.array(model.model.norm.weight.astype(mx.float32)), eps=model.model.norm.eps)
    del head
    mx.clear_cache()

    # Longest first, padded on the right. Every layer is causal, so right padding cannot change earlier tokens.
    order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
    chunks, cur, size = [], [], 0
    for i in order:
        if cur and size + len(ids[i]) > CHUNK_TOKENS[args.host]:
            chunks.append(cur)
            cur, size = [], 0
        cur.append(i)
        size += len(ids[i])
    chunks.append(cur)
    offsets = np.concatenate([[0], np.cumsum([len(x) for x in ids])])
    hmid = np.lib.format.open_memmap(out / "hmid.npy", mode="w+", dtype=np.float16, shape=(n_tok, d))
    extra = {li: np.lib.format.open_memmap(out / f"layer_{li}.npy", mode="w+", dtype=np.float16, shape=(n_tok, d)) for li in args.layers}
    width = d * 4 if is4 else d
    hlast = np.zeros((len(ids), width), dtype=np.float16)

    t0 = time.time()
    for c, chunk in enumerate(chunks):
        model = load()  # lazy: weights are read from disk only when a layer runs
        bs = 1 if is4 else 16  # Qwen 4's states depend on the batch (batch_test.py), so one prompt at a time, like the library
        batches = [chunk[i:i + bs] for i in range(0, len(chunk), bs)]
        states, inputs = [], []
        for b in batches:
            L = max(len(ids[i]) for i in b)
            x = mx.array([ids[i] + [0] * (L - len(ids[i])) for i in b])
            h = model.model.embed_tokens(x)
            if is4:
                h = mx.tile(h, (1, 1, 4))
            mx.eval(h)
            states.append(h)
            inputs.append(x)
        for li in range(n_layers):
            layer = model.model.layers[li]
            for j, b in enumerate(batches):
                if is4:
                    pos = mx.tile(mx.arange(inputs[j].shape[1])[None, None], (3, 1, 1))  # what the library builds itself when a cache exists
                    h = layer(states[j], inputs[j], mask=None if layer.is_linear else "causal", cache=None, position_ids=pos)
                else:
                    h = layer(states[j], mask="causal", cache=None)
                mx.eval(h)
                states[j] = h
                if li == mid or li in extra:
                    hm = h.reshape(*h.shape[:-1], 4, d).mean(axis=-2) if is4 else h
                    hm = np16(hm)
                    for k, i in enumerate(b):
                        if li == mid:
                            hmid[offsets[i]:offsets[i + 1]] = hm[k, :len(ids[i])]
                        if li in extra:
                            extra[li][offsets[i]:offsets[i + 1]] = hm[k, :len(ids[i])]
                if li == n_layers - 1:
                    for k, i in enumerate(b):
                        hlast[i] = np16(h[k, len(ids[i]) - 1])
            model.model.layers[li] = None
            del layer
            gc.collect()
            mx.clear_cache()
        print(f"  chunk {c + 1}/{len(chunks)}  {time.time() - t0:.0f}s  peak {mx.get_peak_memory() / 1e9:.1f} GB", flush=True)
        del model, states, inputs
        gc.collect()
        mx.clear_cache()

    hmid.flush()
    for e in extra.values():
        e.flush()
    np.save(out / "hlast.npy", hlast)
    np.save(out / "offsets.npy", offsets)
    np.save(out / "ids.npy", np.concatenate([np.array(x, dtype=np.int32) for x in ids]))
    json.dump([(s, i) for s, i, _ in rows], open(out / "rows.json", "w"))
    print(f"done in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
