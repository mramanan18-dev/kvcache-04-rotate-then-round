"""Draw every figure, table and equation for EdgeLayer K4 ("Rotate, then round").

Outputs PNGs into ./figures/. F1 and F3 use the synthetic demo in
k4_rotation_qjl_demo.py (made-up keys, not a model). Tables are cited numbers.
Run: python make_figures.py
"""
import pathlib, re, textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT = pathlib.Path(__file__).with_name("figures"); OUT.mkdir(exist_ok=True)
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9a9a9a"
BLUE_LIGHT, ORANGE_LIGHT, GRAY_LIGHT = "#e3effc", "#fde9de", "#f2f2f2"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.dpi": 200,
})


def save(fig, name):
    fig.savefig(OUT / name, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print("wrote", name)


# ---------------------------------------------------------------- F1
def f1_rotation():
    import k4_rotation_qjl_demo as d
    K, R = d.K, d.R
    k = K[0]; kr = R @ k
    Kr = K @ R.T
    fig, ax = plt.subplots(2, 2, figsize=(10, 6.2),
                           gridspec_kw={"height_ratios": [1, 1.1]})
    ch = np.arange(d.d)
    lim = max(abs(k).max(), abs(kr).max()) * 1.1
    for a, v, title in [(ax[0, 0], k, "Before rotation: one key"),
                        (ax[0, 1], kr, "After rotation: the same key")]:
        a.bar(ch, v, width=0.8, color=GRAY if a is ax[0, 0] else BLUE)
        a.set_ylim(-lim, lim); a.set_xlim(-1, d.d)
        a.set_title(title, loc="left", fontsize=12, color=INK)
        a.set_xlabel("channel (0 to 127)"); a.axhline(0, color=GRID, lw=1)
        a.grid(axis="y", color=GRID, lw=0.6); a.set_axisbelow(True)
    ax[0, 0].set_ylabel("value")
    # annotate outliers
    big = np.argsort(-abs(k))[:1][0]
    ax[0, 0].annotate("outlier channel", xy=(big, k[big]),
                      xytext=(big + (18 if big < 90 else -45), k[big] * 0.85),
                      color=INK2, fontsize=10,
                      arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    bins = np.linspace(-lim, lim, 81)
    for a, v, c, title in [(ax[1, 0], K.ravel(), GRAY, "Before: all 2,048 keys"),
                           (ax[1, 1], Kr.ravel(), BLUE, "After: all 2,048 keys")]:
        a.hist(v, bins=bins, color=c, edgecolor=SURF, linewidth=0.4)
        a.set_yscale("log"); a.set_xlim(-lim, lim)
        a.set_title(title, loc="left", fontsize=12, color=INK)
        a.set_xlabel("value"); a.grid(axis="y", color=GRID, lw=0.6); a.set_axisbelow(True)
    ax[1, 0].set_ylabel("count (log scale)")
    fig.text(0.0, -0.03, "Synthetic keys (128 channels, 4 outlier channels at 12x), "
             "illustration only. Random-sign Hadamard rotation.", color=INK2, fontsize=9)
    fig.tight_layout()
    save(fig, "f1_rotation_histogram.png")


# ---------------------------------------------------------------- F2
def box(ax, x, y, w, h, text, fc, ec, fs=10.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            color=INK, fontweight="bold" if bold else "normal", wrap=True)


def arrow(ax, x0, y0, x1, y1, c=INK2):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                 mutation_scale=14, color=c, lw=1.3))


def f2_stages():
    fig, ax = plt.subplots(figsize=(11, 5.4)); ax.set_xlim(0, 11); ax.set_ylim(0, 5.4)
    ax.axis("off")
    # stage 1 band
    ax.add_patch(FancyBboxPatch((0.1, 2.85), 10.8, 2.3, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="#f7fbff", ec=BLUE, lw=1, ls="--"))
    ax.text(0.3, 4.85, "Stage 1  ·  rotate, then round", fontsize=12.5, color=BLUE, fontweight="bold")
    ax.text(10.7, 4.85, "kept by vLLM and llama.cpp", fontsize=10, color=INK2, ha="right")
    box(ax, 0.35, 3.15, 1.6, 1.2, "key k\n(128 numbers)", "white", GRAY)
    box(ax, 2.45, 3.15, 1.9, 1.2, "store length ‖k‖\nscale k to length 1", BLUE_LIGHT, BLUE)
    box(ax, 4.85, 3.15, 1.9, 1.2, "rotate\n(Hadamard,\nrandom signs)", BLUE_LIGHT, BLUE)
    box(ax, 7.25, 3.15, 1.9, 1.2, "round each number\nto a fixed grid\n(Lloyd-Max)", BLUE_LIGHT, BLUE)
    box(ax, 9.55, 3.15, 1.2, 1.2, "stored\nkey", "white", GRAY)
    for x0, x1 in [(1.95, 2.45), (4.35, 4.85), (6.75, 7.25), (9.15, 9.55)]:
        arrow(ax, x0, 3.75, x1, 3.75)
    # stage 2 band
    ax.add_patch(FancyBboxPatch((0.1, 0.2), 10.8, 2.3, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc="#fffaf6", ec=ORANGE, lw=1, ls="--"))
    ax.text(0.55, 2.2, "Stage 2  ·  QJL: fix the bias with 1 bit", fontsize=12.5, color=ORANGE, fontweight="bold")
    ax.text(10.7, 2.2, "in the paper; dropped by vLLM", fontsize=10, color=INK2, ha="right")
    box(ax, 0.55, 0.5, 2.0, 1.2, "leftover r\n(what stage 1\nmissed)", ORANGE_LIGHT, ORANGE)
    box(ax, 3.05, 0.5, 2.0, 1.2, "multiply by a\nrandom matrix S", ORANGE_LIGHT, ORANGE)
    box(ax, 5.55, 0.5, 2.1, 1.2, "keep only the signs\n(1 bit each) + ‖r‖", ORANGE_LIGHT, ORANGE)
    box(ax, 8.15, 0.5, 2.6, 1.2, "query uses the signs to\ncorrect its score:\nright on average, noisier", "white", ORANGE, fs=10)
    for x0, x1 in [(2.55, 3.05), (5.05, 5.55), (7.65, 8.15)]:
        arrow(ax, x0, 1.1, x1, 1.1)
    # elbow: rounding box -> down -> left margin -> leftover box
    ax.plot([8.2, 8.2, 0.3, 0.3], [3.15, 2.68, 2.68, 1.1], color=ORANGE, lw=1.3)
    arrow(ax, 0.3, 1.1, 0.55, 1.1, c=ORANGE)
    save(fig, "f2_two_stages.png")


# ---------------------------------------------------------------- F3
def f3_demo():
    txt = (pathlib.Path(__file__).with_name("sweep_results.txt")).read_text()
    res = {}
    for b, m, e in re.findall(r"(\d)-bit (\w): slope [\d.]+\s+attn err\s+([\d.]+)%", txt):
        res[(int(b), m)] = float(e)
    labels = {"A": "No rotation", "B": "Rotation + plain rounding",
              "C": "Rotation + Lloyd-Max (stage 1)", "D": "Stage 1 + norm correction (vLLM)",
              "E": "Stage 1 at 1 bit less + QJL (both stages)"}
    colors = {"A": GRAY, "B": BLUE, "C": BLUE, "D": BLUE, "E": ORANGE}
    order = ["A", "B", "C", "D", "E"]
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 5.0), sharey=True)
    for a, b in zip(axes, (2, 3, 4)):
        vals = [res[(b, m)] for m in order]
        y = np.arange(len(order))[::-1]
        a.barh(y, vals, height=0.62, color=[colors[m] for m in order])
        for yi, v in zip(y, vals):
            a.text(v + max(vals) * 0.02, yi, f"{int(v + 0.5)}%", va="center", fontsize=10, color=INK)
        top = max(vals) * 1.25
        a.set_xlim(0, top)
        a.set_title(f"{b}-bit", loc="left", fontsize=13, color=INK, fontweight="bold")
        a.text(1.0, 1.02, f"own scale: 0 to {int(round(top, -1))}%", transform=a.transAxes,
               ha="right", va="bottom", fontsize=8.8, color=INK2)
        a.grid(axis="x", color=GRID, lw=0.6); a.set_axisbelow(True)
        a.set_xlabel("error, as % of the output's size")
        a.spines["left"].set_visible(False); a.tick_params(axis="y", length=0)
        if b == 2:
            a.text(res[(2, "A")] * 0.5, 4, "error bigger than\nthe output itself", ha="center",
                   va="center", fontsize=8.8, color="white", fontweight="bold")
    axes[0].set_yticks(np.arange(len(order))[::-1])
    axes[0].set_yticklabels([labels[m] for m in order], fontsize=10.5)
    fig.suptitle("How far the attention output drifts from the exact answer (lower is better)",
                 x=0.0, ha="left", fontsize=14, fontweight="bold", color=INK, y=1.07)
    fig.text(0.0, 1.005, "0% = same as exact attention  ·  15% = off by about 15% of its size  ·  "
             "over 100% = the error is bigger than the output", fontsize=10.5, color=INK2)
    fig.text(0.0, -0.05, "Synthetic keys (2,048 x 128, 4 outlier channels), 256 queries, mean of 3 seeds. "
             "Same total bits per number in every row. Each panel has its own scale: compare bars within a panel. "
             "Illustration, not a model result.", color=INK2, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    save(fig, "f3_demo_bars.png")


# ---------------------------------------------------------------- E1
def e1_equation():
    fig = plt.figure(figsize=(9, 1.9)); fig.patch.set_facecolor(SURF)
    fig.text(0.02, 0.72, r"$k = \hat{k} + r$", fontsize=19, color=INK)
    fig.text(0.30, 0.72, r"stage-1 rounding $\hat{k}$ plus leftover $r$", fontsize=12, color=INK2)
    fig.text(0.02, 0.22,
             r"$q \cdot k \;\approx\; q \cdot \hat{k} \;+\; \frac{\sqrt{\pi/2}}{m}\,\|r\|\;(S q)\cdot\mathrm{sign}(S r)$",
             fontsize=19, color=INK)
    fig.text(0.02, -0.12, r"$S$: random Gaussian matrix with $m$ rows. Only $\mathrm{sign}(Sr)$ and $\|r\|$ are stored.",
             fontsize=11, color=INK2)
    save(fig, "e1_qjl_estimate.png")


# ---------------------------------------------------------------- tables
def table_png(name, header, rows, col_w, note=None, highlight=None, wrap=None, cells=None):
    wrap = wrap or [40] * len(header)
    groups = {i: r[1] for i, r in enumerate(rows) if r[0] == "__group__"}
    rows_w = [([r[1]] + [""] * (len(header) - 1)) if i in groups else
              [textwrap.fill(str(c), w) for c, w in zip(r, wrap)] for i, r in enumerate(rows)]
    head_w = [textwrap.fill(h, w) for h, w in zip(header, wrap)]
    nlines = [max(c.count("\n") + 1 for c in r) for r in rows_w]
    hl = max(h.count("\n") + 1 for h in head_w)
    lh = 0.30
    H = (hl + sum(nlines)) * lh + 0.25 * (len(rows) + 1) + (0.5 if note else 0.1)
    col_w = [max(max(len(l) for l in t.split("\n")) for t in [h] + [r[j] for i, r in enumerate(rows_w) if i not in groups]) * 0.107 + 0.4
             for j, h in enumerate(head_w)]
    W = sum(col_w)
    if note:
        note_w = textwrap.fill(note, int(W / 0.088))
        H += note_w.count("\n") * 0.2
    fig, ax = plt.subplots(figsize=(W, H)); ax.axis("off")
    ax.set_xlim(0, W); ax.set_ylim(0, H)
    xs = np.cumsum([0] + col_w)
    y = H
    hh = hl * lh + 0.25
    ax.add_patch(plt.Rectangle((0, y - hh), W, hh, fc="#f4f4f4", ec="none"))
    for x, t in zip(xs, head_w):
        ax.text(x + 0.12, y - hh / 2, t, va="center", ha="left", fontsize=10.5, fontweight="bold", color=INK)
    y -= hh
    for i, (r, n) in enumerate(zip(rows_w, nlines)):
        rh = n * lh + 0.25
        if i in groups:
            ax.add_patch(plt.Rectangle((0, y - rh), W, rh, fc="#fafafa", ec="none"))
            ax.text(0.12, y - rh / 2, groups[i], va="center", ha="left", fontsize=10, color=BLUE,
                    fontweight="bold")
            y -= rh
            ax.plot([0, W], [y, y], color=GRID, lw=0.8)
            continue
        if highlight and i in highlight:
            ax.add_patch(plt.Rectangle((0, y - rh), W, rh, fc=BLUE_LIGHT, ec="none"))
        for j, (x, t) in enumerate(zip(xs, r)):
            hot = cells is not None and (i, j) in cells
            if hot:
                ax.add_patch(plt.Rectangle((x + 0.04, y - rh + 0.06), col_w[j] - 0.08, rh - 0.12,
                                           fc=BLUE_LIGHT, ec="none", zorder=0))
            fam = "DejaVu Sans Mono" if t.startswith("turboquant") or t in ("BF16", "FP8") and j == 0 else "DejaVu Sans"
            ax.text(x + 0.12, y - rh / 2, t, va="center", ha="left", fontsize=10.5, color=INK, family=fam,
                    fontweight="bold" if hot else "normal")
        y -= rh
        ax.plot([0, W], [y, y], color=GRID, lw=0.8)
    if note:
        ax.text(0.05, y - 0.12, note_w, va="top", fontsize=8.8, color=INK2)
    save(fig, name)


def tables():
    table_png("t0_demo_results.png",
              ["Method (error, as % of the output's size)", "2-bit", "3-bit", "4-bit"],
              [["Plain rounding, no rotation", "391%", "55%", "20%"],
               ["Hadamard rotation + plain rounding", "39%", "15%", "7%"],
               ["Rotation + Lloyd-Max grid (stage 1)", "26%", "14%", "8%"],
               ["Stage 1 + norm correction (what vLLM ships)", "24%", "14%", "8%"],
               ["Stage 1 at one bit less + 1-bit QJL (both stages)", "68%", "33%", "19%"]],
              None, wrap=[44, 8, 8, 8],
              cells={(3, 1), (1, 2), (2, 2), (3, 2), (1, 3), (2, 3), (3, 3)},
              note="How far the attention output drifts from the exact answer, as % of the output's size (lower is better): 0% = same as exact attention, over 100% = the error is bigger than the output. Shaded = best in that column, or within 1 point of it (inside the seed-to-seed noise). Average of 3 random seeds. "
                   "Every row uses the same total bits per number. Synthetic keys with 4 outlier channels; "
                   "an illustration, not a model result.")
    table_png("t1_vllm_presets.png",
              ["Preset (--kv-cache-dtype)", "Keys", "Values", "How the keys are stored", "Compression", "Perplexity cost"],
              [["turboquant_k8v4", "8-bit (FP8)", "4-bit", "Plain FP8, no rotation", "2.6×", "+1.17%"],
               ["turboquant_4bit_nc", "4-bit", "4-bit", "Rotated + Lloyd-Max grid + norm correction", "3.8×", "+2.71%"],
               ["turboquant_k3v4_nc", "3-bit", "4-bit", "Same, with one bit less on the keys", "~3.5× †", "+10.63%"],
               ["turboquant_3bit_nc", "3-bit", "3-bit", "Same, with values cut to 3 bits too", "4.9×", "+20.59%"]],
              None, wrap=[26, 12, 7, 24, 11, 15],
              note="k = keys, v = values; nc = norm correction. Values are always stored as plain uniform numbers "
                   "with a scale and zero point. Compression per stored token vs a 16-bit cache. "
                   "† The docs list ~3.5×; their own byte layout works out to about 4.3×. "
                   "Source: vLLM API docs (not my runs).")
    table_png("t2_claims_vs_measured.png",
              ["KV cache", "MRCR score", "Capacity vs BF16", "Throughput vs BF16"],
              [["BF16", "45.8", "1×", "100%"],
               ["FP8", "43.1", "2×", "about 100%"],
               ["turboquant_k8v4", "43.0", "~2.4×", "80%"],
               ["turboquant_4bit_nc", "42.3", "up to ~3.4×", "n/a"],
               ["turboquant_k3v4_nc", "33.5", "n/a", "n/a"],
               ["turboquant_3bit_nc", "31.2", "n/a", "73%"]],
              [2.6, 1.4, 1.8, 1.9],
              note="Qwen3-30B-A3B-Instruct-2507, MRCR long-context retrieval (higher is better), H100s. "
                   "n/a = not reported per setting: TurboQuant settings got 2.3× to 3.7× capacity as a group. "
                   "Source: vLLM TurboQuant study, May 2026 (not my runs).")
    table_png("t3_size_trend.png",
              ["Model", "f16", "q4_0, no rotation", "q4_0, rotated", "Damage removed"],
              [["Qwen3-0.6B", "13.6711", "62.0161 (+354%)", "46.2503 (+238%)", "33%"],
               ["Gemma3 4B", "7.6905", "7.8535 (+2.1%)", "7.7928 (+1.3%)", "37%"],
               ["Qwen3-8B", "7.3203", "7.6451 (+4.4%)", "7.5012 (+2.5%)", "44%"],
               ["Qwen3.5-35B-A3B", "6.5788", "6.6148 (+0.5%)", "6.5962 (+0.3%)", "52%"]],
              [2.0, 1.1, 2.0, 2.0, 1.5],
              note="Perplexity on WikiText-2, q4_0 keys and values (lower is better). Source: llama.cpp PR #21038. "
                   "Percentages are my arithmetic. Damage removed = (no rotation minus rotated) divided by "
                   "(no rotation minus f16).")
    table_png("t4_compare.png",
              ["Setting", "Cache size (FP16 = 100%)", "Quality risk", "Speed effect", "Calibration?", "Where"],
              [("__group__", "llama.cpp / Ollama  (laptop, CPU or GPU)  ·  speed: Qwen3-8B on A100, vs f16"),
               ["q8_0, rotated", "53%", "Very low", "Slower than f16 at long context on GPU", "No", "llama.cpp, Ollama"],
               ["q4_0, rotated", "28%", "Low on 4B+, high on 0.6B", "No faster than q8_0", "No", "llama.cpp, Ollama"],
               ("__group__", "vLLM  (GPU server)  ·  speed vs BF16, Qwen3-30B on H100s"),
               ["vLLM FP8", "50%", "Low", "About the same as BF16", "Optional", "vLLM, GPU"],
               ["vLLM turboquant_4bit_nc", "~26%", "Low to medium, test it", "73–80% (range for all TurboQuant settings)", "No", "vLLM, GPU"],
               ["vLLM turboquant_3bit_nc", "~20%", "High on reasoning", "73% of BF16", "No", "vLLM, GPU"]],
              None, wrap=[23, 12, 16, 22, 12, 10],
              note="Compare speed within a group, not across: the two groups come from different tests. "
                   "llama.cpp quality is from the T3 models; its speed test used a September 2026 build, after rotation was added. "
                   "TurboQuant cache sizes are per stored token; measured capacity is lower (see T2). "
                   "On Llama-3.3-70B, TurboQuant ran at 66% to 75% of BF16. Sources: llama.cpp #21038, "
                   "vLLM TurboQuant study, and the FP8 post of this series.")


if __name__ == "__main__":
    f1_rotation(); f3_demo(); e1_equation(); tables()
