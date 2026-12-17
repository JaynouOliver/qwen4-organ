# The thread, as posted on 2026-12-18

**1/** (attach results/hero.png)

I plugged a tiny 43,000-parameter reasoning "organ" into Qwen 4 35B, on a 24 GB Mac.

Logic puzzles, one-word answer, no thinking:

Qwen 4 alone: 49%
Qwen 4 + organ: 98%

Not a single Qwen 4 weight changed.

And it follows rules you make up in the prompt. How it works + where it fails 🧵👇

**2/**
What it does, in plain words:

"A opposes B. B mirrors C. C is positive. What is A?"

The organ reads each line from inside Qwen 4, follows the chain, and pushes Qwen 4 to the right answer.

The idea and the original organ are from @unifiedenergy11. I rebuilt it for Qwen 4.

**3/**
The original organ also got 100% on Qwen 4.

Then I tried something it was never trained for: rules that change in the prompt. There it scored 27%.

So I trained it on puzzles where the rules change every time.

Rules swapped: 27% to 98%.

**4/**
The smarter organ needs a strong model. Same test, rules swapped:

SmolLM2 1.7B: 52%
Qwen2.5 7B: 76%
Qwen 4 35B: 98%
No LLM at all: 48%

**5/** (attach results/chart.png)
The honest part:

• Qwen 4 with thinking on also gets 97–98%. The organ skips the ~190 tokens of writing.
• On Qwen 4 it also needs 274,528 trained connector numbers.
• Only this type of puzzle, tested offline, not in live chat.
• Very long chains drop to 72%.
• On the original puzzles, the organ can reach 100% without an LLM. The new puzzles need one.

Code and raw results: https://github.com/JaynouOliver/qwen4-organ
