# Draft post (not posted)

**1/**
I put the viral 43K-parameter "reasoning organ" into Qwen 4 35B, on a 24 GB Mac.

It scored 100%. 900 out of 900.

Then I trained the same organ with no language model at all. Random numbers where the LLM should be.

Also 100%.

Then I changed one thing, and it got interesting.

[chart.png]

**2/**
Why it works without an LLM: the puzzles always use the same few verbs with the same meanings. The organ learns to read that sentence format. A hand-written loop does the steps.

21 lines of plain Python also get 100%.

Tell the organ the rules are swapped and it falls to 27% on Qwen 4, and 0% on SmolLM2.

**3/**
The one change: train it on puzzles where the prompt redefines every verb, including made-up ones.

Same frozen core. Same size. Scores on swapped rules:

Qwen 4, thinking off: 49%
Qwen 4, thinking off + organ: 98%
Qwen 4, thinking on: 98%

With no LLM, or on SmolLM2: a coin flip. Now it really needs the model.

**4/**
Why Qwen 4 and not SmolLM2? Halfway through Qwen 4, the meaning the prompt gave a verb is already attached to each use of it. You can read it off one line 99.7% of the time.

In SmolLM2, 74% at best.

**5/**
Limits: one family of synthetic puzzles. The new organ is worse on 16–32 step chains (72%, vs 87% for Qwen 4 thinking). It can't read passive sentences.

I wrote 13 predictions before the runs. 9 right, 2 wrong, 2 half right. One I got wrong: a random core fails, so @unifiedenergy11's trained core does matter.

Code, raw results and every miss: [link]
