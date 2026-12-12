# edgelayer-k4-rotate-then-round

Code behind EdgeLayer K4, "Rotate, then round: what TurboQuant means on your laptop".

- `k4_rotation_qjl_demo.py`: synthetic NumPy demo (2,048 keys of 128 numbers, 4 outlier channels at 12x, 256 queries). Compares plain rounding, Hadamard rotation, Lloyd-Max (TurboQuant stage 1), norm correction, and stage 1 + 1-bit QJL (both stages) at the same total bits. Illustration only, not a model result.
- `sweep.py`: runs the demo at 2, 3 and 4 bits over 3 seeds; output in `sweep_results.txt`.
- `make_figures.py`: draws every figure, table and equation in the post into `figures/`.

Run: `python sweep.py > sweep_results.txt && python make_figures.py` (NumPy + Matplotlib).

Licence: MIT for code, CC BY 4.0 for figures and tables.

## The QJL score estimate (text version of E1)

```
k = k_hat + r                         # stage-1 rounding + leftover r
store: sign(S @ r) and norm(r)        # S: random Gaussian matrix with m rows
score = q @ k_hat + sqrt(pi/2) / m * norm(r) * (S @ q) @ sign(S @ r)
```

## Animation

- `make_tq_steps_gif.py`: the F2 GIF, "TurboQuant, step by step" (block diagram: rotate, round, 1-bit QJL sketch, attention). Run `python make_tq_steps_gif.py`.

