"""Puzzle sets. Every host model sees exactly the same prompts, so all comparisons are paired."""
import random

from third_party.cortex_puzzles import CANDIDATE_NOUNS, generate_graft_puzzle

SEED = 20261217

# Extra nouns, only for the long-chain test (a 32-link puzzle needs 132 different entities).
MORE_NOUNS = """tiger rabbit eagle turtle horse monkey dragon lion wolf bear fish bird mouse sheep goat whale
table chair bottle basket carpet pillow blanket drawer ladder bucket needle button jacket shirt boot hat
bread butter cheese pepper sugar honey lemon orange banana cherry grape peach onion potato tomato carrot
doctor lawyer farmer sailor soldier artist writer singer dancer driver pilot captain king queen prince knight
piano guitar violin drum trumpet flute bell whistle camera radio phone laptop printer screen keyboard cable
train truck bicycle boat ship plane wagon tractor wheel pedal brake saddle road street avenue highway
mountain ocean lake beach cave cliff meadow swamp jungle prairie storm thunder rain snow wind cloud
pencil paper book letter envelope stamp journal novel poem story map chart ticket coin wallet purse
hospital school church library museum theater stadium airport station hotel kitchen bathroom bedroom garage attic cellar
iron steel wood stone glass plastic rubber leather cotton silk wool paint brick cement sand clay""".split()

# Verbs the organ never sees in training. Their meaning is spelled out in the prompt, as in the original.
SYNONYMS = [("supports", "echoes", "contradicts"), ("aligns with", "copies", "reverses")]
NONSENSE = ["blicks", "daxes", "zorps", "wugs", "feps", "toves", "gorps", "snarfs"]
KNOWN = [("leads to", "mirrors", "opposes"), ("connects to", "matches", "inverts")]


def custom_puzzle(rng, *, pid, length, nouns, target_pos, keep, flip, keep_bias=0.5, flip_first=False):
    """Same layout as the original generator; `keep`/`flip` are lists of verbs with that meaning."""
    dist = min(length, (len(nouns) - (length + 1)) // 3 - 1)
    chosen = rng.sample(nouns, (length + 1) + 3 * (dist + 1))
    active, rest = chosen[: length + 1], chosen[length + 1:]
    chains = [rest[i * (dist + 1):(i + 1) * (dist + 1)] for i in range(3)]
    rels = [rng.random() < keep_bias for _ in range(length)]  # True = keep
    sign = -1 if sum(not r for r in rels) % 2 else 1
    gold = 1 if target_pos else -1
    stop = gold * sign
    others = [-1, 1, -1] if stop > 0 else [1, -1, 1]
    rng.shuffle(others)
    verb = lambda k: rng.choice(keep if k else flip)
    facts = [f"{a} {verb(k)} {b}." for a, b, k in zip(active, active[1:], rels)]
    facts.append(f"{active[-1]} ends {'positive' if stop > 0 else 'negative'}.")
    for c, s in zip(chains, others):
        facts += [f"{a} {verb(rng.random() < keep_bias)} {b}." for a, b in zip(c, c[1:])]
        facts.append(f"{c[-1]} ends {'positive' if s > 0 else 'negative'}.")
    rng.shuffle(facts)
    quote = lambda vs: " or ".join(f'"X {v} Y"' for v in vs)
    rules = [f"- {quote(keep)} {'keeps' if len(keep) < 3 else 'keep'} the sign unchanged.\n",
             f"- {quote(flip)} FLIPS the sign (Positive <-> Negative).\n"]
    prompt = (
        "Logic rules:\n" + "".join(rules[::-1] if flip_first else rules) +
        "- Follow the unique chain starting at the Start entity until its terminal entity (\"Z ends positive\" or \"Z ends negative\").\n"
        "- Apply every flip along the active chain to that terminal sign. Ignore unrelated chains.\n\n"
        "Facts:\n" + "\n".join("- " + f for f in facts) + "\n\n"
        f"Start at {active[0]}.\n"
        f"What is the final sign for {active[0]}? Answer with a single word: Positive or Negative."
    )
    return {"id": pid, "length": length, "gold_sign": gold, "prompt": prompt, "start": active[0], "flip": flip}


def solve(prompt, keep, flip):
    """Independent solver: reads the finished text and works the answer out again."""
    import re
    facts = dict()
    body = prompt.split("Facts:\n")[1].split("\n\nStart at ")[0]
    for line in body.split("\n"):
        m = re.match(r"- (\w+) ends (positive|negative)\.$", line)
        if m:
            facts[m[1]] = (None, 1 if m[2] == "positive" else -1)
            continue
        for v, s in [(v, 1) for v in keep] + [(v, -1) for v in flip]:
            m = re.match(rf"- (\w+) {re.escape(v)} (\w+)\.$", line)
            if m:
                facts[m[1]] = (m[2], s)
    cur, sign = re.search(r"\nStart at (\w+)\.", prompt)[1], 1
    while True:
        nxt, s = facts[cur]
        sign *= s
        if nxt is None:
            return sign
        cur = nxt


def build(train_nouns, unseen_nouns, all_nouns):
    rng = random.Random(SEED)
    out = {}

    def author(name, lengths, n, nouns, phrasing=None, **kw):
        out[name] = [
            generate_graft_puzzle(
                rng, pid=f"{name}_L{L}_{k:03d}", length=L, noun_bank=nouns, target_pos=(k % 2 == 0),
                phrasing=phrasing or ("active_v1" if (k // 2) % 2 == 0 else "active_v2"),
                **({"balanced_parity": True, "target_odd_flips": (k // 4) % 2 == 1} if kw.get("balanced") else {}))
            for L, cnt in zip(lengths, n) for k in range(cnt)
        ]

    # Same sizes as the original for training; larger test sets than its 96.
    author("train", (0, 1, 2, 3), (64, 84, 96, 96), train_nouns, balanced=True)
    author("dev", (0, 1, 2, 3), (12,) * 4, train_nouns, balanced=True)
    author("deep", (4, 6, 8), (100,) * 3, train_nouns)
    author("new_nouns", (4, 6), (50,) * 2, unseen_nouns)
    author("passive", (4, 6), (100,) * 2, train_nouns, phrasing="passive_unseen")

    def custom(name, lengths, n, nouns, words):
        rows = []
        for L in lengths:
            for k in range(n):
                keep, flip = words(k)
                r = custom_puzzle(rng, pid=f"{name}_L{L}_{k:03d}", length=L, nouns=nouns,
                                  target_pos=(k % 2 == 0), keep=keep, flip=flip)
                assert solve(r["prompt"], keep, flip) == r["gold_sign"]
                rows.append(r)
        out[name] = rows

    custom("synonyms", (2, 4, 6), 66, train_nouns,
           lambda k: (list(SYNONYMS[(k // 2) % 2][:2]), [SYNONYMS[(k // 2) % 2][2]]))

    def nonsense(_):
        a, b, c = rng.sample(NONSENSE, 3)
        return [a, b], [c]
    custom("nonsense", (2, 4, 6), 66, train_nouns, nonsense)
    # Rule swap: familiar verbs, opposite meaning, stated in the prompt. Odd lengths only: at even
    # lengths swapping every verb cancels out and gives the same answer, which would hide the failure.
    custom("rule_swap", (3, 5, 7), 66, train_nouns,
           lambda k: ([KNOWN[(k // 2) % 2][2]], list(KNOWN[(k // 2) % 2][:2])))
    custom("long", (16, 32), 60, all_nouns,
           lambda k: (list(KNOWN[(k // 2) % 2][:2]), [KNOWN[(k // 2) % 2][2]]))
    return out


# Round two: the rules change in every prompt. These made-up verbs are for training only; NONSENSE stays test-only.
TRAIN_MADEUP = ["mips", "tazes", "lorks", "brims", "glorps", "quibs", "dreps", "wotes", "yunks", "fleems", "narps", "vints",
                "plods", "skrives", "chubs", "hozes"]


def build_rules(train_nouns, all_nouns):
    rng = random.Random(SEED + 1)
    out = {}

    def add(name, lengths, n, nouns, verbs):
        rows = []
        for L, cnt in zip(lengths, n):
            for k in range(cnt):
                keep, flip = verbs(k)
                r = custom_puzzle(rng, pid=f"{name}_L{L}_{k:03d}", length=L, nouns=nouns, target_pos=(k % 2 == 0),
                                  keep=keep, flip=flip, flip_first=rng.random() < 0.5)
                assert solve(r["prompt"], keep, flip) == r["gold_sign"]
                rows.append(r)
        out[name] = rows

    def mixed(k):
        if (k // 2) % 2:  # familiar verbs, meaning drawn at random
            v = rng.sample([x for g in KNOWN for x in g], 3)
        else:
            v = rng.sample(TRAIN_MADEUP, 3)
        c = rng.choice([1, 2])
        return v[:c], v[c:]

    def unseen(_):
        v = rng.sample(NONSENSE, 3)
        c = rng.choice([1, 2])
        return v[:c], v[c:]

    add("train_rules", (0, 1, 2, 3), (64, 84, 96, 96), train_nouns, mixed)  # same sizes as `train`
    add("dev_rules", (0, 1, 2, 3), (12,) * 4, train_nouns, mixed)
    add("deep_rules", (4, 6, 8), (66,) * 3, train_nouns, unseen)  # verbs never trained on, rule order shuffled
    add("long_rules", (16,), (60,), all_nouns, unseen)
    add("train_rules_big", (0, 1, 2, 3), (280, 370, 425, 425), train_nouns, mixed)  # round three
    add("dev_rules_big", (0, 1, 2, 3), (50,) * 4, train_nouns, mixed)
    return out


CHAT_TRAIN = [
    "What is the capital city of Japan?", "Explain in one sentence why the daytime sky appears blue.",
    "Name the largest planet in our solar system.", "What is 17 multiplied by 6?",
    "Who wrote the play Hamlet?", "What gas do plants primarily absorb during photosynthesis?",
    "Give a one-sentence definition of gravity.", "How many continents are there on Earth?",
    "What is the chemical symbol for gold?", "Name two primary colors of light.",
    "What is the boiling point of water at sea level in Celsius?",
    "Summarize what a compiler does in software engineering.",
    "Which ocean lies between Europe and North America?", "What is the square root of 144?",
    "Briefly describe how a compass works.", "What organ pumps blood through the human body?",
]
CHAT_TRAIN_RAW = [
    "The train to Osaka leaves every morning at six, and the platform is usually crowded.",
    "Bake the bread for forty minutes. Let it cool on a rack before slicing.",
    "Rust prevents data races at compile time by tracking ownership and borrowing.",
    "The committee approved the budget on Tuesday. Two members abstained.",
    "Penguins huddle together to keep warm during the Antarctic winter.",
    "Interest compounds monthly, so small differences in rate matter over decades.",
    "She tuned the guitar, tested the microphone, and waited for the lights to dim.",
    "Most errors in the report came from a single mislabeled spreadsheet column.",
    "The old bridge was closed for repairs after the flood in March.",
    "A good summary states the result first and the method second.",
    "Octopuses have three hearts and blue blood.",
    "The library extends its opening hours during the exam season.",
]
# The original's held-out chat sentences. The original also trained on 16 of these 32; here none are trained on.
CHAT_TEST = [l.strip() for l in open("third_party/chat_test.txt") if l.strip()]
