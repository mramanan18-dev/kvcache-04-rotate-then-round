"""K4 F2 (animated): TurboQuant, step by step — how one key is stored at b = 3 bits and read by attention.

Block diagram, 4 stages + memory strip. Output: f2_turboquant_steps.gif + f2_turboquant_steps_still.png
Method: Zandieh et al., ICLR 2026 (rotation -> Lloyd-Max at b-1 bits -> 1-bit QJL of the leftover).
"""
import io
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Polygon
from PIL import Image

INK, INK2, GRID, SURF = "#191919", "#666666", "#d9d9d9", "#ffffff"
BLUE, ORANGE, RED, GREEN = "#257de0", "#f47230", "#d03b3b", "#1f9e6e"
BLUE_L, ORANGE_L, GREEN_L = "#e3effc", "#fde9de", "#e2f4ec"
PANEL = "#f6f8fb"
plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK})

FPS = 12
STEP_START = [12, 30, 50, 74, 98]         # steps 1..5
END = 110
HOLD = FPS * 2
CAPTIONS = ["", "Step 1 of 4 · rotate the key", "Step 2 of 4 · round it with a fixed grid",
            "Step 3 of 4 · sketch what rounding missed", "Step 4 of 4 · attention reads it back",
            "What gets stored"]

rng = np.random.default_rng(3)
KEY = rng.standard_normal(16) * 0.16; KEY[5] = 1.0          # one outlier (icon only)
ROT = rng.uniform(-0.45, 0.45, 16)
SIGNS = rng.choice([1, -1], 16)


def step_of(f):
    s = 0
    for i, st in enumerate(STEP_START):
        if f >= st: s = i + 1
    return s


def A(cur, s):          # alpha for an element that belongs to step s
    return 1.0 if cur >= s else 0.18


def block(ax, x, y, w, h, text, cur, s, fc, ec, fs=9.6, bold=False):
    a = A(cur, s)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15,rounding_size=0.9",
                                fc=fc, ec=ec, lw=1.6 if cur == s else 1.1, alpha=a, zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, alpha=a,
            fontweight="bold" if bold else "normal", zorder=4, linespacing=1.25)


def strip(ax, x, y, w, h, vals, color, cur, s, cells=None, label=None, lab_dy=-1.6):
    a = A(cur, s)
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=color, lw=1.1, alpha=a, zorder=3))
    n = len(vals)
    cw = w / n
    for i, v in enumerate(vals):
        if cells is not None:            # filled cells (bits)
            c = cells[i]
            ax.add_patch(Rectangle((x + i * cw + 0.12, y + 0.25), cw - 0.24, h - 0.5,
                                   fc=c, ec="none", alpha=a, zorder=4))
        else:                            # mini bars around the middle line
            mid = y + h / 2
            hh = v * (h / 2 - 0.25)
            ax.add_patch(Rectangle((x + i * cw + 0.18, min(mid, mid + hh)), cw - 0.36, abs(hh),
                                   fc=color, ec="none", alpha=a, zorder=4))
    if label:
        ax.text(x + w / 2, y + lab_dy, label, ha="center", va="center", fontsize=8.6,
                color=INK2, alpha=a, zorder=4)


def path(ax, pts, color, cur, s, f, dashed=True, lw=1.8, head=True):
    a = A(cur, s)
    xs, ys = zip(*pts)
    if dashed:
        off = (-(f - STEP_START[s - 1]) * 1.6) % 8 if cur == s else 0
        ls = (off, (4, 3))
    else:
        ls = "-"
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, alpha=a, zorder=2, solid_capstyle="butt")
    if head:
        (x0, y0), (x1, y1) = pts[-2], pts[-1]
        d = np.array([x1 - x0, y1 - y0]); d = d / (np.linalg.norm(d) + 1e-9)
        nrm = np.array([-d[1], d[0]])
        tip = np.array([x1, y1]); base = tip - d * 1.1
        tri = [tip, base + nrm * 0.55, base - nrm * 0.55]
        ax.add_patch(Polygon(tri, closed=True, fc=color, ec="none", alpha=a, zorder=5))


def node(ax, x, y, sym, color, cur, s):
    a = A(cur, s)
    ax.add_patch(Circle((x, y), 1.35, fc="white", ec=color, lw=1.6, alpha=a, zorder=5))
    ax.text(x, y - 0.05, sym, ha="center", va="center", fontsize=13, color=color, alpha=a,
            zorder=6, fontweight="bold")


def panel(ax, x, w, title, cur, s):
    active = cur == s
    ax.add_patch(FancyBboxPatch((x, 14.3), w, 37.2, boxstyle="round,pad=0.1,rounding_size=1.2",
                                fc=PANEL, ec=BLUE if active else "#e3e7ee",
                                lw=2.2 if active else 1.0, zorder=0))
    ax.text(x + w / 2, 49.3, title, ha="center", va="center", fontsize=11.5,
            fontweight="bold", color=BLUE if active else INK, zorder=1)


def draw(f):
    cur = step_of(f)
    fig = plt.figure(figsize=(10.8, 6.4), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 108); ax.set_ylim(0, 64); ax.axis("off")

    # ---- header
    ax.add_patch(Rectangle((1.5, 56.6), 0.45, 5.6, fc=BLUE, ec="none"))
    ax.text(2.6, 61.0, "TurboQuant, step by step", fontsize=19, fontweight="bold", va="center")
    ax.text(2.6, 57.7, "How one key is stored at b = 3 bits, and how attention reads it back",
            fontsize=10.5, color=INK2, va="center")
    ax.text(106.5, 61.0, "EdgeLayer", fontsize=10.5, color=INK2, style="italic", ha="right", va="center")
    ax.text(106.5, 57.7, CAPTIONS[cur], fontsize=10.5, color=BLUE, fontweight="bold",
            ha="right", va="center")
    # legend
    lx = 2.6
    for col, lab, dashed in [(BLUE, "key flow", True), (RED, "leftover r (what rounding missed)", True),
                             (ORANGE, "1-bit signs", False), (GREEN, "query q", False)]:
        ax.plot([lx, lx + 3.2], [54.0, 54.0], color=col, lw=2, ls=(0, (4, 3)) if dashed else "-")
        ax.text(lx + 3.8, 54.0, lab, fontsize=9, color=INK2, va="center")
        lx += 5.4 + len(lab) * 0.72

    # ---- panels
    panel(ax, 1.5, 25.0, "1 · Rotate", cur, 1)
    panel(ax, 27.5, 25.0, "2 · Round", cur, 2)
    panel(ax, 53.5, 25.0, "3 · Fix the bias (QJL)", cur, 3)
    panel(ax, 79.5, 27.0, "4 · Attention reads it", cur, 4)

    # stage 1
    strip(ax, 4, 41.4, 20, 4.2, KEY, BLUE, cur, 1, label="key k: one outlier channel", lab_dy=5.3)
    block(ax, 4, 32.5, 20, 5.2, "store its length ‖k‖,\nscale k to length 1", cur, 1, BLUE_L, BLUE)
    block(ax, 4, 23.5, 20, 5.2, "rotate: ×Π\n(random signs + Hadamard)", cur, 1, BLUE_L, BLUE)
    strip(ax, 4, 16.6, 20, 3.2, ROT, BLUE, cur, 1, label="Πk: outlier spread out", lab_dy=-1.4)
    path(ax, [(14, 41.4), (14, 37.9)], BLUE, cur, 1, f)
    path(ax, [(14, 32.5), (14, 28.9)], BLUE, cur, 1, f)
    path(ax, [(14, 23.5), (14, 20.0)], BLUE, cur, 1, f)

    # stage 2
    block(ax, 30, 31, 20, 7, "round each number\nto a fixed grid\n(Lloyd-Max, b − 1 = 2 bits)", cur, 2, BLUE_L, BLUE)
    base_cells = [BLUE if i % 3 else "#7fb2ee" for i in range(16)]
    strip(ax, 30, 22, 20, 3.2, np.zeros(16), BLUE, cur, 2, cells=base_cells)
    ax.text(38.5, 20.5, "stored: base bits k̂ (2 per number)", fontsize=8.6, color=INK2, ha="center", va="center", alpha=A(cur, 2))
    path(ax, [(24, 18.2), (27.6, 18.2), (27.6, 34.5), (30, 34.5)], BLUE, cur, 2, f)
    path(ax, [(40, 31), (40, 25.4)], BLUE, cur, 2, f)
    ax.text(28.2, 26.5, "Πk", fontsize=9, color=BLUE, alpha=A(cur, 2), rotation=90, va="center")

    # stage 3
    node(ax, 58.5, 40, "−", RED, cur, 3)
    path(ax, [(27.6, 34.5), (27.6, 46.2), (58.5, 46.2), (58.5, 41.5)], BLUE, cur, 3, f)
    ax.text(51, 47.2, "Πk", fontsize=9, color=BLUE, alpha=A(cur, 3), ha="center")
    path(ax, [(50, 23.6), (55.6, 23.6), (55.6, 40), (57.0, 40)], BLUE, cur, 3, f)
    ax.text(54.6, 31.5, "k̂", fontsize=10, color=BLUE, alpha=A(cur, 3), ha="center")
    block(ax, 62.5, 37.2, 14, 5.6, "multiply by a\nrandom matrix S", cur, 3, ORANGE_L, ORANGE)
    path(ax, [(59.9, 40), (62.4, 40)], RED, cur, 3, f)
    ax.text(61.1, 41.1, "r", fontsize=9.5, color=RED, alpha=A(cur, 3), ha="center", style="italic")
    strip(ax, 62.5, 29.4, 14, 3.2, np.zeros(16), ORANGE, cur, 3,
          cells=[ORANGE if v > 0 else "#ffffff" for v in SIGNS])
    ax.text(69.5, 27.8, "stored: 1 sign bit each", fontsize=8.6, color=INK2,
            ha="center", alpha=A(cur, 3))
    path(ax, [(69.5, 37.2), (69.5, 32.8)], ORANGE, cur, 3, f, dashed=False)
    block(ax, 62.5, 21.4, 8, 3.6, "‖r‖", cur, 3, "white", RED, fs=10)
    path(ax, [(58.5, 38.6), (58.5, 23.2), (62.4, 23.2)], RED, cur, 3, f)
    ax.text(71.4, 23.2, "stored:\none number", fontsize=8.2, color=INK2, va="center", alpha=A(cur, 3))
    ax.text(66, 16.0, "in the paper · dropped by vLLM", fontsize=9, color=ORANGE,
            style="italic", ha="center", alpha=A(cur, 3), fontweight="bold")

    # stage 4
    strip(ax, 86, 42.2, 14, 3.0, np.zeros(10), GREEN, cur, 4, cells=[GREEN_L] * 10)
    ax.text(93, 46.4, "new query q", fontsize=9, color=GREEN, ha="center", alpha=A(cur, 4))
    block(ax, 88.5, 36.6, 9, 3.4, "×Π", cur, 4, GREEN_L, GREEN, fs=10)
    path(ax, [(93, 42.2), (93, 40.2)], GREEN, cur, 4, f, dashed=False)
    block(ax, 81.5, 28.2, 11, 6.2, "correction\nfrom the signs\n(uses S·Πq)", cur, 4, ORANGE_L, ORANGE, fs=9)
    block(ax, 94.5, 28.2, 11, 6.2, "Πq · k̂\nfrom the\nbase bits", cur, 4, BLUE_L, BLUE, fs=9)
    path(ax, [(91, 36.6), (87, 34.6)], GREEN, cur, 4, f, dashed=False)
    path(ax, [(95, 36.6), (100, 34.6)], GREEN, cur, 4, f, dashed=False)
    path(ax, [(76.6, 31), (81.3, 31)], ORANGE, cur, 4, f, dashed=False)
    path(ax, [(49.2, 22), (49.2, 12.9), (103.5, 12.9), (103.5, 28.0)], BLUE, cur, 4, f)
    node(ax, 93.5, 23.4, "+", INK, cur, 4)
    path(ax, [(87, 28.2), (92.3, 24.3)], INK2, cur, 4, f, dashed=False, lw=1.4)
    path(ax, [(100, 28.2), (94.7, 24.3)], INK2, cur, 4, f, dashed=False, lw=1.4)
    block(ax, 85.5, 15.4, 16, 4.0, "score ≈ q · k\nright on average", cur, 4, "white", INK, fs=9.2, bold=True)
    path(ax, [(93.5, 22.0), (93.5, 19.6)], INK2, cur, 4, f, dashed=False, lw=1.4)

    # ---- memory strip (step 5), bars to scale: 3 units per bit
    a5 = A(cur, 5)
    ax.add_patch(FancyBboxPatch((1.5, 1.4), 105, 10.2, boxstyle="round,pad=0.1,rounding_size=1.2",
                                fc="white", ec=BLUE if cur == 5 else "#e3e7ee", lw=2 if cur == 5 else 1, zorder=0))
    ax.text(3.2, 6.5, "Stored per number\n(to scale)", fontsize=9.8, fontweight="bold", va="center", alpha=a5)
    grow = 1.0 if cur > 5 or f >= END else (min(1, (f - STEP_START[4]) / 8) if cur == 5 else 0)
    x0, u = 20, 3.0
    ax.add_patch(Rectangle((x0, 7.2), 16 * u * max(grow, 0.0001), 2.6, fc="#b9b9b9", ec="none", alpha=max(a5, 0.18)))
    ax.text(x0 + 16 * u + 1.2, 8.5, "FP16 cache: 16 bits", fontsize=9.5, va="center", alpha=a5)
    ax.add_patch(Rectangle((x0, 3.0), 2 * u * max(grow, 0.0001), 2.6, fc=BLUE, ec="none", alpha=max(a5, 0.18)))
    ax.add_patch(Rectangle((x0 + 2 * u, 3.0), 1 * u * max(grow, 0.0001), 2.6, fc=ORANGE, ec="none", alpha=max(a5, 0.18)))
    ax.text(x0 + 3 * u + 1.2, 4.3, "TurboQuant: 2 base bits + 1 sign bit = 3 bits   (plus ‖k‖ and ‖r‖, once per key)",
            fontsize=9.5, va="center", alpha=a5)

    buf = io.BytesIO(); fig.savefig(buf, format="png", facecolor=SURF); plt.close(fig)
    buf.seek(0); return Image.open(buf).convert("RGB")


if __name__ == "__main__":
    frames = [draw(f) for f in range(END)]
    allf = frames + [frames[-1]] * HOLD
    samp = [allf[i] for i in (5, 20, 40, 60, 85, END - 1)]
    sheet = Image.new("RGB", (samp[0].width, samp[0].height * len(samp)), "white")
    for i, im in enumerate(samp): sheet.paste(im, (0, i * im.height))
    pal = sheet.quantize(colors=160, method=Image.Quantize.MEDIANCUT)
    q = [im.quantize(palette=pal, dither=Image.Dither.NONE) for im in allf]
    # pin exact flat colours (background, panels, block fills) so quantizing doesn't tint them
    ref, refq = np.array(allf[-1]), np.array(q[-1])
    fix = {}
    for hx in [SURF, PANEL, BLUE_L, ORANGE_L, GREEN_L, BLUE, ORANGE, RED, GREEN, INK]:
        rgb = [int(hx[i:i + 2], 16) for i in (1, 3, 5)]
        m = np.all(ref == rgb, axis=-1)
        if m.any():
            vals, cnt = np.unique(refq[m], return_counts=True)
            fix[int(vals[cnt.argmax()])] = rgb
    for im in q:
        P = im.getpalette()
        for idx, rgb in fix.items(): P[3 * idx:3 * idx + 3] = rgb
        im.putpalette(P)
    q[0].save("f2_turboquant_steps.gif", save_all=True, append_images=q[1:],
              duration=int(1000 / FPS), loop=0, optimize=True, disposal=1)
    frames[-1].save("f2_turboquant_steps_still.png")
    print("frames", len(allf))
