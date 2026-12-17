# Brief: the "43K reasoning organ", done properly on Qwen 4

Written 2026-12-17, before any Qwen 4 result existed.

## 1. What a top professional would do here that you did not ask for

You asked for the same result on a bigger model. A specialist in this field (interpretability and
model evaluation) would do five other things first.

1. **Ask who is doing the work.** 100% after plugging in a module means either the LLM reasons better,
   or the module solves the puzzle and the LLM just prints the answer. The original never tests this.
   The standard test is a control: swap the part you credit for noise and see if the score drops
   (Hewitt & Liang 2019, control tasks; random-model baselines).
2. **Count every trained parameter.** The post says 43,000. The evidence file says 43,031 frozen plus
   274,528 newly trained "socket" parameters in each recipient model.
3. **Give the baseline the same help.** The organ was trained with step-by-step labels made by a text
   parser (which word is the source, which is the target, flip or keep). The baseline adapter only
   saw the final answer.
4. **Compare against the real model.** The original "base" score is one forced next-word guess. Nobody
   uses Qwen 4 like that. The fair opponent is Qwen 4 allowed to think.
5. **Write predictions down first,** then publish whatever happens.

## 2. Raw material used

- The post, its evidence file `data/v47_cross_arch_organ_transfer.json`, and the author's MIT code.
- This Mac: M5 Pro, 24 GB. Qwen 4 does not fit in memory, so it is streamed one layer at a time.
- `oss-contribs/samewise` in your own folder: paired comparison, same items for both arms, error bars,
  pre-registration file. The same rules are used here.

## 3. Your prompt, rewritten

> Reproduce the "43K reasoning organ" claim on Qwen4-35B-A3B, then find out what it really shows.
>
> 1. Rebuild the organ from the author's code. Train its core inside Qwen2.5-7B, freeze it, and
>    transplant it into Qwen4-35B-A3B. Train only the socket. Change no Qwen 4 weight.
> 2. Run the same puzzles through these arms, paired item by item:
>    Qwen 4 alone; Qwen 4 + transplanted core; Qwen 4 + **random** frozen core;
>    the organ with **no LLM** (token vectors replaced by random numbers);
>    Qwen 4 thinking normally.
> 3. Report all trained parameters, n, chance level and 95% intervals for every number.
> 4. Then look for what the LLM does add: wording never seen in training, and chains far longer than
>    training. Report where the organ breaks, not only where it works.
> 5. Predictions are committed before the Qwen 4 runs. Publish misses next to hits.
> 6. Deliver: runnable code, raw results, one chart, and a post that is true in every sentence.
>    Do not post it. I will.

## 4. Predictions (committed before the Qwen 4 runs)

Test = author's own generator, unseen chain lengths 4, 6, 8. Chance = 50%.

| # | Prediction |
|---|---|
| P1 | Qwen 4 + transplanted core scores at least 95%. The headline replicates. |
| P2 | Qwen 4 + random frozen core also scores at least 90%. The transplanted core is not what matters. |
| P3 | Organ with no LLM at all scores at least 95%. |
| P4 | Qwen 4 alone, thinking on, scores at least 95% with no organ. |
| P5 | On wording never seen in training, the organ on Qwen 4 beats the organ with no LLM by at least 15 points. This is the LLM's real contribution. |
| P6 | On that unseen wording the organ on Qwen 4 stays below 90%. |
| P7 | Rule swap. Same words, but the prompt now says "opposes" keeps the sign and "leads to" / "mirrors" flip it (chain lengths 3, 5, 7). The organ ignores the written rules and scores at most 20%. Qwen 4 with thinking on scores at least 90%. |
| P8 | Very long chains (16 and 32 links). The organ stays above 80%. Qwen 4 with thinking off is below 65%. This is the organ's best honest selling point. |

P7 and P8 were added after reading the original code and before any model was run.

If P2 or P3 is wrong, the original claim is stronger than I think and the write-up must say so.

## 5. Second round (added 2026-12-17 after the first Qwen 4 run, before any run described here)

What round one showed (seed 0): the organ on Qwen 4 scored 88.9% on made-up verbs that are defined only in
the prompt; the same organ on SmolLM2 scored 49.5%. The organ reads one sentence at a time, so it cannot see
the definition. The meaning must already be inside Qwen 4's middle layer.

So: an organ that uses this on purpose. Same frozen core, same 274,528 socket numbers, same number of steps. The only
change is the training puzzles: the rules are different in every prompt (made-up verbs, or familiar verbs
with the normal or the opposite meaning). Test verbs are never used in training.

| # | Prediction |
|---|---|
| P9 | Rule-following organ on Qwen 4: at least 95% on made-up verbs and at least 90% on the rule swap. |
| P10 | The same organ with no LLM (random token vectors): at most 60% on both. This time the LLM is needed. |
| P11 | The same organ on SmolLM2: at least 10 points below Qwen 4 on made-up verbs. |

## 6. Third round (added 2026-12-17 after round two, seed 0; before any run described here)

Round two, seed 0: made-up verbs 95.5%, rule swap 82.8% on Qwen 4 (P9 half missed); no LLM 48.0%; SmolLM2 56.6%.
A linear probe on practice data only shows the meaning of a made-up verb is readable from about layer 16 on and
peaks at layer 20 (97.6% of lines). The author's 65% depth was layer 26.

Changes: read layer 20 instead of 26 on Qwen 4, the probe's best layer on SmolLM2, and 1,500 rule-changing training
puzzles instead of 340. Same organ, same frozen core, same number of steps. Test sets untouched.

| # | Prediction |
|---|---|
| P12 | On Qwen 4, mean of 3 seeds: at least 95% on made-up verbs and at least 90% on the rule swap. |
| P13 | The same with no LLM: at most 60% on both. |

## 7. Correction (2026-12-17, during round three)

All Qwen 4 states up to this point were computed 8 prompts at a time. Two extractions of the same prompts disagreed, and
`batch_test.py` showed why: Qwen 4's attention layers give slightly different numbers when prompts are batched. Every
Qwen 4 result was set aside (`results/superseded_batched/`) and rerun one prompt at a time. The predictions are unchanged
and are scored on the rerun only. Before the correction, on seed 0: P9 made-up 95.5%, swap 82.8%; P12 made-up 99.5%, swap 96.5%.
SmolLM2, Qwen2.5 and the no-LLM arms are not affected (same states in any batch).

## 8. Fourth round: a 7B host (added 2026-12-18, before any run described here)

Same as round three (new training, frozen donor core, 3 seeds), on Qwen2.5-7B, reading the layer the probe picks on practice data.

| # | Prediction |
|---|---|
| P14 | Qwen2.5-7B, mean of 3 seeds: between SmolLM2 and Qwen 4 on the rule swap, that is above 60% and below 97%. |
