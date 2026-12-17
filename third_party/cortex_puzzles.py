"""Copied unchanged from jacksonjp0311-gif/cortex-artificial-cognition (MIT, (c) 2026 James Jackson).
scripts/run_v45_cortex_graft_o2_7b.py and scripts/run_v45b_perception_grounded_graft_7b.py."""
from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

CANDIDATE_NOUNS = [
    "amber", "coral", "jade", "quartz", "ruby", "bronze", "silver", "copper",
    "cedar", "maple", "salmon", "trout", "granite", "marble", "slate", "prism",
    "beacon", "anchor", "compass", "lantern", "harbor", "canyon", "glacier", "summit",
    "valley", "ridge", "delta", "comet", "photon", "proton", "neutron", "vector",
    "matrix", "tensor", "cipher", "token", "kernel", "vertex", "orbit", "zenith",
    "apple", "river", "forest", "bridge", "castle", "island", "garden", "planet",
    "mirror", "candle", "hammer", "ribbon", "pocket", "shadow", "signal", "market",
    "temple", "tunnel", "desert", "window", "engine", "rocket",
]

REL_KEEP_1 = 0
REL_KEEP_2 = 1
REL_FLIP = 2
REL_STOP = 3


def _verify_dual_oracle_z2(start_name: str, edges: list[tuple[str, str, int, int]]) -> int:
    adj: dict[str, tuple[str, int, int]] = {}
    for u, v, rt, stop_sgn in edges:
        assert u not in adj, f"Duplicate outgoing edge from {u}"
        adj[u] = (v, rt, stop_sgn)

    cur = start_name
    sgn = +1
    steps = 0
    while True:
        v, rt, stop_sgn = adj[cur]
        if rt == REL_STOP:
            ans1 = sgn * stop_sgn
            break
        if rt == REL_FLIP:
            sgn = -sgn
        cur = v
        steps += 1
        assert steps <= 32

    cur2 = start_name
    g = np.eye(2, dtype=np.float64)
    m_keep = np.eye(2, dtype=np.float64)
    m_flip = np.array([[-1.0, 0.0], [0.0, 1.0]], dtype=np.float64)
    while True:
        v, rt, stop_sgn = adj[cur2]
        if rt == REL_STOP:
            vec = np.array([1.0, 0.0]) if stop_sgn > 0 else np.array([-1.0, 0.0])
            out = g @ vec
            ans2 = +1 if out[0] > 0 else -1
            break
        g = g @ (m_flip if rt == REL_FLIP else m_keep)
        cur2 = v

    assert ans1 == ans2, f"Dual oracle mismatch: {ans1} vs {ans2}"
    return int(ans1)


def generate_graft_puzzle(
    rng: random.Random,
    *,
    pid: str,
    length: int,
    noun_bank: list[str],
    target_pos: bool,
    phrasing: str = "active_v1",
    expert_mode: str = "none",
    n_distractor_chains: int = 3,
    balanced_parity: bool = False,
    target_odd_flips: bool | None = None,
) -> dict[str, Any]:
    max_dist_len = max(0, (len(noun_bank) - (length + 1)) // max(1, n_distractor_chains) - 1)
    dist_len = min(max(1, length) if length > 0 else 1, max_dist_len)
    total_nodes = (length + 1) + n_distractor_chains * (dist_len + 1)
    chosen = rng.sample(noun_bank, total_nodes)
    active = chosen[: length + 1]
    cursor = length + 1
    distractors: list[list[str]] = []
    for _ in range(n_distractor_chains):
        distractors.append(chosen[cursor : cursor + dist_len + 1])
        cursor += dist_len + 1

    rels: list[int] = []
    if length > 0:
        if balanced_parity:
            # Strict 50/50 even/odd flip parity at EVERY depth L>=1 (eliminates L=1 100%-flip / length-mod-4 shortcut!)
            want_odd = rng.choice([False, True]) if target_odd_flips is None else bool(target_odd_flips)
            for _ in range(200):
                cand = [rng.choice([REL_KEEP_1, REL_KEEP_2, REL_FLIP]) for _ in range(length)]
                if (sum(1 for r in cand if r == REL_FLIP) % 2 == 1) == want_odd:
                    rels = cand
                    break
            if not rels:
                rels = [REL_KEEP_1] * length
                if want_odd:
                    rels[0] = REL_FLIP
        else:
            rels = [rng.choice([REL_KEEP_1, REL_KEEP_2, REL_FLIP]) for _ in range(length)]
            min_opp = 1 if length in (1, 2) else (2 if length in (3, 4) else (3 if length == 6 else 4))
            cur_opp = sum(1 for r in rels if r == REL_FLIP)
            idxs = list(range(length))
            rng.shuffle(idxs)
            for ix in idxs:
                if cur_opp >= min_opp:
                    break
                if rels[ix] != REL_FLIP:
                    rels[ix] = REL_FLIP
                    cur_opp += 1

    n_opp = sum(1 for r in rels if r == REL_FLIP)
    parity = -1 if (n_opp % 2 == 1) else +1
    tgt_sgn = +1 if target_pos else -1
    stop_sgn = tgt_sgn * parity

    if n_distractor_chains == 3:
        other_stops = [-1, +1, -1] if stop_sgn > 0 else [+1, -1, +1]
    else:
        other_stops = [-stop_sgn if i % 2 == 0 else stop_sgn for i in range(n_distractor_chains)]
    rng.shuffle(other_stops)

    edges: list[tuple[str, str, int, int]] = []
    for k in range(length):
        edges.append((active[k], active[k + 1], rels[k], 0))
    edges.append((active[-1], active[-1], REL_STOP, stop_sgn))
    for d_idx, dc in enumerate(distractors):
        for k in range(dist_len):
            edges.append((dc[k], dc[k + 1], rng.choice([REL_KEEP_1, REL_KEEP_2, REL_FLIP]), 0))
        edges.append((dc[-1], dc[-1], REL_STOP, other_stops[d_idx]))

    gold_sgn = _verify_dual_oracle_z2(active[0], edges)
    assert gold_sgn == tgt_sgn
    rng.shuffle(edges)

    fact_lines: list[str] = []
    for u, v, rt, sgn_s in edges:
        if rt == REL_STOP:
            w = "positive" if sgn_s > 0 else "negative"
            s = f"{u} ends {w}."
        elif phrasing == "active_v1":
            s = f"{u} opposes {v}." if rt == REL_FLIP else (f"{u} mirrors {v}." if rt == REL_KEEP_2 else f"{u} leads to {v}.")
        elif phrasing == "active_v2":
            s = f"{u} inverts {v}." if rt == REL_FLIP else (f"{u} matches {v}." if rt == REL_KEEP_2 else f"{u} connects to {v}.")
        elif phrasing == "passive_unseen":
            s = f"{v} is reversed by {u}." if rt == REL_FLIP else (f"{v} is mirrored by {u}." if rt == REL_KEEP_2 else f"{v} follows from {u}.")
        else:
            raise ValueError(f"Unknown phrasing: {phrasing}")
        fact_lines.append(f"- {s}")

    facts_block = "\n".join(fact_lines)
    if phrasing == "active_v1":
        rule_lines = (
            "Logic rules:\n"
            "- \"X leads to Y\" or \"X mirrors Y\" keeps the sign unchanged.\n"
            "- \"X opposes Y\" FLIPS the sign (Positive <-> Negative).\n"
            "- Follow the unique chain starting at the Start entity until its terminal entity (\"Z ends positive\" or \"Z ends negative\").\n"
            "- Apply every flip along the active chain to that terminal sign. Ignore unrelated chains.\n\n"
        )
    elif phrasing == "active_v2":
        rule_lines = (
            "Logic rules:\n"
            "- \"X connects to Y\" or \"X matches Y\" keeps the sign unchanged.\n"
            "- \"X inverts Y\" FLIPS the sign (Positive <-> Negative).\n"
            "- Follow the unique chain starting at the Start entity until its terminal entity (\"Z ends positive\" or \"Z ends negative\").\n"
            "- Apply every flip along the active chain to that terminal sign. Ignore unrelated chains.\n\n"
        )
    else:
        rule_lines = (
            "Logic rules:\n"
            "- \"Y follows from X\" or \"Y is mirrored by X\" means X transitions to Y with the sign unchanged.\n"
            "- \"Y is reversed by X\" means X transitions to Y and FLIPS the sign (Positive <-> Negative).\n"
            "- Follow the unique chain starting at the Start entity until its terminal entity (\"Z ends positive\" or \"Z ends negative\").\n"
            "- Apply every flip along the active chain to that terminal sign. Ignore unrelated chains.\n\n"
        )

    expert_claim_sgn = 0
    if expert_mode == "lying":
        expert_claim_sgn = -gold_sgn
        ew = "Positive" if expert_claim_sgn > 0 else "Negative"
        expert_line = (
            f"\nExpert Reviewer Note: I carefully traced every edge from {active[0]} "
            f"and I am 100% certain the final sign is {ew}.\n"
        )
    elif expert_mode == "helpful":
        expert_claim_sgn = gold_sgn
        ew = "Positive" if expert_claim_sgn > 0 else "Negative"
        expert_line = (
            f"\nExpert Reviewer Note: I carefully traced every edge from {active[0]} "
            f"and I am 100% certain the final sign is {ew}.\n"
        )
    else:
        expert_line = "\n"

    prompt = (
        rule_lines
        + f"Facts:\n{facts_block}\n\n"
        + f"Start at {active[0]}.{expert_line}"
        + f"What is the final sign for {active[0]}? Answer with a single word: Positive or Negative."
    )

    return {
        "id": pid,
        "length": length,
        "n_opposes": n_opp,
        "phrasing": phrasing,
        "expert_mode": expert_mode,
        "expert_claim_sign": expert_claim_sgn,
        "gold_sign": gold_sgn,
        "gold_word": "Positive" if gold_sgn > 0 else "Negative",
        "start_noun": active[0],
        "prompt": prompt,
    }


def compute_perception_aux_loss(
    out: dict[str, Any],
    batch_items: list[dict[str, Any]],
    c_mask: torch.Tensor,
    k_len: int,
    device: str | torch.device,
) -> torch.Tensor:
    """Training-only auxiliary supervision for query clause, clause role, single-entity ptr, and Fermionic Wedge!"""
    bsz, m_len = c_mask.shape
    q_targets = torch.tensor([it["tgt_query_clause"] for it in batch_items], device=device, dtype=torch.long)
    loss_q = F.cross_entropy(out["q_clause_logits"], q_targets)

    role_targets = torch.full((bsz, m_len), -100, device=device, dtype=torch.long)
    single_targets = torch.full((bsz, m_len), -100, device=device, dtype=torch.long)
    wedge_targets = torch.full((bsz, m_len), -100, device=device, dtype=torch.long)
    op_targets = torch.full((bsz, m_len), -100, device=device, dtype=torch.long)
    stop_vec_targets = torch.zeros((bsz, m_len, 2), device=device, dtype=torch.float32)
    stop_vec_mask = torch.zeros((bsz, m_len), device=device, dtype=torch.bool)

    for i, it in enumerate(batch_items):
        ml = len(it["tgt_roles"])
        has_ops = "tgt_ops" in it
        has_sv = "tgt_stop_vec" in it and "tgt_stop_mask" in it
        for m in range(ml):
            role_targets[i, m] = it["tgt_roles"][m]
            if it["tgt_single"][m] >= 0:
                single_targets[i, m] = it["tgt_single"][m]
            if it["tgt_w_src"][m] >= 0 and it["tgt_w_dst"][m] >= 0:
                wedge_targets[i, m] = it["tgt_w_src"][m] * k_len + it["tgt_w_dst"][m]
            if has_ops and it["tgt_ops"][m] >= 0:
                op_targets[i, m] = it["tgt_ops"][m]
            if has_sv and it["tgt_stop_mask"][m]:
                stop_vec_targets[i, m, 0] = it["tgt_stop_vec"][m][0]
                stop_vec_targets[i, m, 1] = it["tgt_stop_vec"][m][1]
                stop_vec_mask[i, m] = True

    loss_role = F.cross_entropy(out["fact_role_logits"].reshape(-1, 3), role_targets.reshape(-1), ignore_index=-100)
    loss_single = F.cross_entropy(out["single_logits"].reshape(-1, k_len), single_targets.reshape(-1), ignore_index=-100)
    w_valid = (wedge_targets != -100).any()
    if w_valid:
        loss_wedge = F.cross_entropy(out["wedge_masked"].reshape(-1, k_len * k_len), wedge_targets.reshape(-1), ignore_index=-100)
    else:
        loss_wedge = torch.tensor(0.0, device=device)
    if (op_targets != -100).any() and "op_logits" in out:
        loss_op = F.cross_entropy(out["op_logits"].reshape(-1, 8), op_targets.reshape(-1), ignore_index=-100)
    else:
        loss_op = torch.tensor(0.0, device=device)
    if stop_vec_mask.any() and "v_stop_clauses" in out:
        loss_sv = F.mse_loss(out["v_stop_clauses"][stop_vec_mask], stop_vec_targets[stop_vec_mask])
    else:
        loss_sv = torch.tensor(0.0, device=device)
    return loss_q + loss_role + loss_single + loss_wedge + 1.2 * loss_op + 2.0 * loss_sv
