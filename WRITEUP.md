# 243rd Place Solution: Raising Throughput for Franzen's Milestone 2 Agent

**Private 35.17 (243rd of 4,923, silver medal zone) · Public 31.35 (565th)**

- Competition: [ARC Prize 2026 – ARC-AGI-3](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3)
- Best private notebook: [B13](https://www.kaggle.com/code/ctdthanh/arc-prize-2026-0d78-b13-nfio-sub?scriptVersionId=364302738)
- Based on: [Daniel Franzen's Milestone 2 solution](https://www.kaggle.com/code/dfranzen/arc-agi-3-milestone-2-solution), itself built on Tufa Labs' Duck harness

## Overview

We kept the public Milestone 2 agent and its model, Qwen3.8-Flash-Next, and worked on the system around it:

- **More games at once:** a 4-bit KV cache lets 13 games run concurrently instead of 10.
- **Less waiting:** slow state writes were removed, and stuck levels lose priority.
- **No lost runs:** a keepalive and crash recovery protect the 9-hour run.

The final version, B13, scored 35.17 and 33.30 private in two submissions. Submissions of the public agent and light variants of it (f01–f05) averaged 29.93. Changes to how the agent thinks (memory, hints, world models) showed no clear benefit.

![System architecture](images/fig1_architecture.png)
*Figure 1. The base system (blue) and what we added to each part (orange).*

## 1. Why throughput matters

The agent plays 110 hidden games on grids of up to 64×64 with 16 colors and no instructions. Each level scores `min(human steps / agent steps, 1)²`, later levels weigh more, and an unsolved level scores 0. Two things follow:

- **Thinking is free, actions are not.** The agent should analyze before it acts.
- **All 110 games share one GPU for 9 hours.** More tokens per second means more levels solved.

## 2. Base agent

- Each game is one conversation: an image of the current grid, a diff image and a Python tool. The model writes code to analyze the grid and find paths, then calls `action([...])`. Functions it defines persist for the whole game.
- The scheduler favors games with the highest expected score gain. A game gives up its slot only when its history is trimmed, from about 116k down to about 58k tokens.
- Futile action sequences are blocked, and UNDO is allowed.
- The model is Qwen3.8-Flash-Next W4A16 with MTP speculative decoding, served by SGLang (Pennyroyal 2.5.3) on one RTX PRO 6000 (96 GB).

## 3. What we added

| Change | Details | Why |
|---|---|---|
| 4-bit KV cache | FP8 → NVFP4 (Lesilva's patch), about 1.4M tokens on the GPU | Room for 13 concurrent games instead of 10 |
| CUDA graphs per batch size | Prebuilt for every size from 7 to 13 | No padding up to the maximum batch |
| Two tokenizer processes | Falls back to one on failure | Relieves the CPU bottleneck on images |
| Fast state I/O | Compact JSON plus a copy in RAM | The original rewrote the **whole** history after every step, about 1 s per step by frame 600 † |
| Stuck-level decay | Priority falls after 85k tokens on a level, down to 5% at 100k | Levels past 70k tokens were solved only about 30% of the time † |
| Original priority formula | Reverted from the D′ variant | The three D′ versions scored 26.99, 29.80 and 27.67 private |
| Keepalive | Sends RESET every 7 minutes while the model loads | The gateway closes a session after 15 minutes without an action |
| Crash recovery | Reopens a failed game up to 3 times, drops only that game, reserves the last 2 minutes | One bad game could previously ruin the whole run |

![Throughput](images/fig2_throughput.png)
*Figure 2. Load tests on Kaggle. Total throughput rose 17% from a04 to B13, while single-stream speed fell 12%.*

## 4. Results

![Scores over 17 submissions](images/fig3_progress.png)
*Figure 3. Public and private scores in submission order. "(rerun)" means the same code submitted again.*

### What worked

- **Throughput (B13):** the only version with two submissions above 33 private. The two runs average 34.2, against 29.93 for the seven scored f01–f05 submissions. With so few runs, this is a good sign rather than proof.
- **Keepalive:** loading the model on Kaggle slowed to 35–63 minutes in late October †, well past the 15-minute gateway timeout. One f01 rerun scored 0.00 with code that had reached 32.01, most likely for this reason. No submission with the keepalive scored 0.

### What did not help

| Idea | Public | Private |
|---|---:|---:|
| Rulebook rewritten after each level (s03) | 24.72 | 29.80 |
| Memory of solved levels, persistent variables, hints when stuck (A11) | 25.91 | 29.34 |
| History replaced by a handover summary (B09) | 19.57 | 28.48 |
| World-model tool with BFS search when stuck (B12) | 27.98 | 26.81 |

Each idea had a single submission, so the fair conclusion is "no visible benefit", not "harmful".

### Reasoning effort

![Runs on the 25 public games](images/fig4_dev_runs.png)
*Figure 4. Mean score on the 25 public games, one 6,400-second run per setting.*

Low effort lost almost two thirds of the score and solved 62 of 183 levels, against 94 for the baseline. Medium effort matched the default `xhigh`, but we measured it only once. In the baseline run, 54% of model calls produced no action: most of the time goes into thinking and analysis code.

## 5. Noise

![Public vs private](images/fig5_public_private.png)
*Figure 5. The 15 scored submissions, without the 0.00 run. Correlation: 0.17.*

- **Public scores say almost nothing about private ones.** f05 had 23.38 public and 35.05 private.
- **Identical code moves by several points.** f01 scored 28.45 and 32.01 private, and B13 scored 35.17 and 33.30.
- **The 25-game test is noisy too.** The baseline run scored 42.70, while a04, which behaves the same, was recorded at 50.85 †. One run cannot resolve improvements below about 8 points.

## 6. Limitations and next steps

- **Expert pruning is the missing step.** The [winning solution](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/757506) (72.56) uses the same base model and harness family. It prunes 512 experts per layer to an average of 205, runs up to 80 games at once and sustains about 3,200 tokens/s, against 1,078 in our load test. [15th place](https://www.kaggle.com/competitions/arc-prize-2026-arc-agi-3/discussion/766620) (48.66) pruned to 384 experts to run 32 games.
- **Test under real conditions.** 25 games in 1.8 hours do not saturate the GPU the way 110 games in 9 hours do, so gains from extra slots are easy to miss.
- **Summarize instead of trimming.** The winners let the agent summarize its own history when it fills up. Our B09 tried something similar, but only once and without a local test.

## Appendix: all submissions

"Dev" is the score on the 25 public games †.

| Version | Main change | Dev | Public | Private |
|---|---|---:|---:|---:|
| [f01](https://www.kaggle.com/code/ctdthanh/arc3-f01-m2-franzen?scriptVersionId=358434416) | Franzen's solution, unchanged | – | 29.40 | 28.45 |
| [f02](https://www.kaggle.com/code/ctdthanh/arc3-f02-dprime?scriptVersionId=358522324) | D′ priority formula (shiiin9) | – | 23.97 | 26.99 |
| [f03](https://www.kaggle.com/code/ctdthanh/arc3-f03-v4-ctxtrim?scriptVersionId=358611093) | Context cleared when a level passes 98k tokens | – | 26.70 | 27.72 |
| [f04](https://www.kaggle.com/code/phanhuuannguyen/arc3-f04-pace?scriptVersionId=359225710) | Pace-based priority option enabled | – | 22.89 | 30.47 |
| f01 (rerun) | Same code | – | error | error |
| f01 (rerun) | Same code | – | 25.59 | 32.01 |
| [s03](https://www.kaggle.com/code/ctdthanh/arc-prize-2026-0d78-s03?scriptVersionId=361402113) | D′ + keepalive + rulebook after each level | – | 24.72 | 29.80 |
| [a04](https://www.kaggle.com/code/genti1206/arc-prize-2026-0d78-a04?scriptVersionId=361479940) | D′ + keepalive, more reliable model loading | 50.85 | 21.47 | 27.67 |
| f01 (rerun) | Same code | – | 0.00 | 0.00 |
| f03 (rerun) | Same code | – | 29.22 | 28.79 |
| [f05](https://www.kaggle.com/code/ctdthanh/arc3-f05-keepalive?scriptVersionId=362687941) | f01 + keepalive | – | 23.38 | 35.05 |
| [A11](https://www.kaggle.com/code/chelseathng/arc-prize-2026-0d78-a11-bh-sub?scriptVersionId=363082664) | D′ removed; level memory, persistent variables, hints when stuck | 46.53 | 25.91 | 29.34 |
| [B06b](https://www.kaggle.com/code/chelseathng/arc-prize-2026-0d78-b06b-sub?scriptVersionId=363379793) | NVFP4 KV, 12 concurrent games, stuck-level decay | 48.25 | **31.35** | 30.39 |
| [B09](https://www.kaggle.com/code/chelseathng/arc-prize-2026-0d78-b09-ao-sub?scriptVersionId=363560664) | B06b + handover summary instead of history | not measured | 19.57 | 28.48 |
| [B12](https://www.kaggle.com/code/chelseathng/arc-prize-2026-0d78-b12-swfio-sub?scriptVersionId=364053555) | B06b + world-model tool when stuck + fast state I/O | 40.91 | 27.98 | 26.81 |
| [B13](https://www.kaggle.com/code/ctdthanh/arc-prize-2026-0d78-b13-nfio-sub?scriptVersionId=364302738) | B06b + 13 concurrent games + fast state I/O | **54.64** | 29.65 | **35.17** |
| [B13 (rerun)](https://www.kaggle.com/code/chelseathng/arc-prize-2026-0d78-b13-nfio-sub-r2?scriptVersionId=364347348) | B13 saved again, second submission | 54.64 | 28.06 | 33.30 |

† Taken from code comments or submission descriptions; the original logs are no longer available to verify it.

## Credits

- Base solution: Daniel Franzen (Milestone 2). Duck harness: Jeroen Cottaar and Tufa Labs. Forked notebook: jingshuifu.
- Model and serving: Qwen3.8-Flash-Next, quantized by Intel; MTP draft by Albucino; Pennyroyal server by John Pezzulli, built on SGLang.
- Other ideas and code: shiiin9 (D′), heliosli (context clearing), Lesilva (NVFP4 KV), vickyfym and rellik13 (level memory).
