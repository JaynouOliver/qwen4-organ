# The 43K "reasoning organ" on Qwen 4

A [viral post](https://x.com/unifiedenergy11/status/2133262519238005196) said a 43,000-parameter "reasoning organ", trained in
one model and plugged into another, takes it to 100% on multi-step reasoning. This repo does it on **Qwen4-35B-A3B**, on a 24 GB Mac,
and then checks what the 100% means.

![chart](results/chart.png)

## Results

Share of puzzles solved. 50% is a coin flip. Mean of 3 training runs for organ rows unless marked.

| | Longer chains (the viral test, n=300) | Made-up verbs (n=198) | Rules swapped (n=198) | 16–32 link chains (n=120) |
|---|---|---|---|---|
| Qwen 4, thinking off | 56.7 | 56.6 | 49.0 | 53.3 |
| Qwen 4, thinking on | 97.0 | 96.5 | 98.0 | 86.7 |
| **Original organ** on Qwen 4 | **100.0** | 87.4 | 26.9 | 91.4 |
| Original organ, random core, on Qwen 4 | 52.6 | 50.7 | 52.0 | 51.1 |
| @@LLMFREE@@
| **Rule-following organ** on Qwen 4 (new) | 98.3 | **98.8** | **97.8** | 72.2 |
| @@SMOLBIG@@
| @@NOISEBIG@@
| 21 lines of Python, nothing trained | 100 | 100 | 100 | 100 |

1. **The claim replicates.** 900 of 900 on Qwen 4, with no Qwen 4 weight changed.
2. **It does not show the LLM reasoning.** The same organ, trained with no language model anywhere (one random vector per word plus
   a marker for word order), gets the same 100%. The steps are done by a hand-written loop. What gets trained is a reader for one sentence format.
3. **It ignores the prompt.** Tell it that "opposes" now means "keep" and it drops to 27% on Qwen 4 and 0% on SmolLM2.
4. **One change fixes that.** Train on puzzles whose rules are different every time. Same frozen core, same size. Now it needs the
   LLM: 98–99% on Qwen 4, coin flip on SmolLM2 and with no LLM. That matches Qwen 4 with thinking on, without writing any scratch work
   (thinking wrote 191 tokens per puzzle on average).
5. **Why it works.** By layer 20 of 40, Qwen 4 has attached the prompt's definition to each use of the verb: a linear read-out of one line is
   right 99.7% of the time. SmolLM2 peaks at 74.4%.

## Where it breaks

- The rule-following organ is worse on 16–32 link chains (72%) than the original organ (91%) or Qwen 4 thinking (87%).
- Both organs fail on passive sentences ("silver is mirrored by harbor"): about 53%. They read the direction backwards and were never trained on it.
- The original organ's 87% on made-up verbs falls to 65% when the order of the two rules is shuffled. The rule-following organ stays at 97.5%.
- This is one family of synthetic yes/no puzzles. Nothing here says the organ helps with any other task.

## Predictions

Written and committed before the runs ([BRIEF.md](BRIEF.md)): 9 right, 2 wrong, 2 half right.

Wrong: P2 (I expected a random core to work; it does not, so the author's trained core matters) and P3 (I expected random vectors with no word
order to be enough). Half right: P7 (the original organ scored 27% on swapped rules, I said at most 20%) and P9 (the first version of the new
organ reached 82% on swapped rules, I said at least 90%). The no-LLM arms *with* word order were designed after P3 failed.

## Things to know before quoting this

- **317,559 numbers, not 43,000.** The core has 43,031. Each new model also needs 274,528 newly trained "socket" numbers. The paper says so; the post does not.
- The author's trained core is not in their repo, so it was retrained here in Qwen2.5-7B (8-bit) with their code and settings. OLMo-2 was not repeated.
- Qwen 4 ran in 4-bit for the organ and in 2-bit for the thinking on/off rows. A fuller build should do at least as well.
- The organ was applied to saved Qwen 4 states and scored on the next word (Positive or Negative). It is not wired into a live chat.
- Training uses step-by-step labels from a text parser, as in the original.
- The fully LLM-free organ needed a lower learning rate (8e-4). At the author's rate it did not train (50%).
- Early Qwen 4 runs were thrown out and redone: Qwen 4's states change slightly when prompts are batched (`batch_test.py`). Old numbers are in `results/superseded_batched/`.
- A test on SmolLM2 (one run) shows which part of the core matters: the trained line reader alone, everything else random, gets 96.7%.

## Run it

```bash
python extract.py qwen25 --only train dev deep chat_train chat_test
python organ.py qwen25 train
python extract.py qwen4 --all --layers 20
python extract.py smol && python extract.py smol --rules && python extract.py smol --big --mid 16
./run_all.sh first && ./run_all.sh main && ./run_all.sh rest
python plain_python.py && python analyze.py && python chart.py
```

Needs an Apple Silicon Mac, `mlx-lm`, `mlx-vlm`, `torch`, `transformers`, and about 60 GB of disk. `local_qwen4.py` (thinking on/off) needs a llama-server.

Organ and puzzle generator by James Jackson ([repo](https://github.com/jacksonjp0311-gif/cortex-artificial-cognition), MIT), copied unchanged in `third_party/`.
The control method follows Hewitt & Liang 2019, [Designing and Interpreting Probes with Control Tasks](https://arxiv.org/abs/1909.03368).
