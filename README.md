# EdgeLayer K4 · Rotate, then round

Code and figures for the EdgeLayer post **"Rotate, then round: what TurboQuant means on your laptop"**, part 4 of the *Long context on a budget* series on KV-cache quantization.

Post: LINK-K4

## What's here

| File | What it does |
|---|---|
| `k4_rotation_qjl_demo.py` | Synthetic NumPy demo: rounds keys five ways at the same bit budget and measures how far the attention output drifts from exact attention |
| `sweep.py` | Runs the demo at 2, 3 and 4 bits over 3 random seeds |
| `sweep_results.txt` | Output of `sweep.py` (used by the figures) |
| `make_figures.py` | Draws every figure and table in the post (F1, F3, E1, T0–T4) |
| `make_tq_steps_gif.py` | Draws the F2 animation, "TurboQuant, step by step" |
| `figures/` | All rendered PNGs and the GIF |

## Quick start

```bash
pip install numpy matplotlib pillow
python sweep.py > sweep_results.txt   # demo results (about a minute on a laptop)
python make_figures.py                # figures and tables into figures/
python make_tq_steps_gif.py           # F2 GIF + still frame
```

## The demo in one table

Error in the attention output, as % of the output's size (lower is better). Average of 3 seeds; every row uses the same total bits per number.

| Method | 2-bit | 3-bit | 4-bit |
|---|---|---|---|
| Plain rounding, no rotation | 391% | 55% | 20% |
| Hadamard rotation + plain rounding | 39% | 15% | 7% |
| Rotation + Lloyd-Max grid (TurboQuant stage 1) | 26% | 14% | 8% |
| Stage 1 + norm correction (what vLLM ships) | 24% | 14% | 8% |
| Stage 1 at one bit less + 1-bit QJL (both stages) | 68% | 33% | 19% |

**Takeaway:** rotation does most of the work. QJL removes the bias but roughly doubles the error after softmax, which is why vLLM dropped it.

**Setup:** 2,048 keys of 128 numbers, 4 outlier channels at 12× scale, 256 random queries, softmax over scores ÷ √128.

## The QJL score estimate (text version of E1)

```
k = k_hat + r                         # stage-1 rounding + leftover r
store: sign(S @ r) and norm(r)        # S: random Gaussian matrix with m rows
score = q @ k_hat + sqrt(pi/2) / m * norm(r) * (S @ q) @ sign(S @ r)
```

## Notes

- The demo uses made-up vectors. It shows how each stage behaves, not how a real model behaves. Measurements on a real model come in the last post of the series.
- Tables T1–T4 use cited numbers, not runs from this repo: vLLM docs and the vLLM TurboQuant study (T1, T2), llama.cpp PR #21038 (T3), and the sources listed in the post (T4).
- Method: Zandieh et al., "TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate", ICLR 2026 (https://arxiv.org/abs/2504.19874).

## Series

1. [The memory that grows](https://edgelayer.substack.com/p/the-memory-that-grows-why-long-context)
2. [The easy wins: FP8 and q8_0](https://edgelayer.substack.com/p/the-easy-wins-fp8-and-q8_0-for-the)
3. [Keys are not values](https://edgelayer.substack.com/p/keys-are-not-values-why-4-bit-kv)
4. Rotate, then round (this post)

## Licence

MIT for code · CC BY 4.0 for figures and tables
