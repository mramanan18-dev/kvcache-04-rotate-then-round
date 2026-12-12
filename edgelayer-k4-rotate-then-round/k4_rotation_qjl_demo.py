"""K4 demo prototype: does rotation fix rounding, and why did vLLM drop QJL?

Synthetic only (no model runs; own model measurements live in K7).
Keys: d=128 Gaussian with a few large outlier channels (like real keys).
Methods (all ~3 bits per coordinate for keys):
  A  plain per-token uniform 3-bit (min/max), no rotation
  B  random-sign Hadamard rotation + per-token uniform 3-bit
  C  rotation + Lloyd-Max 3-bit on the unit vector, norm stored  (TurboQuant_mse)
  D  C + norm correction (re-normalize before un-rotating)         (what vLLM ships)
  E  rotation + Lloyd-Max 2-bit + 1-bit QJL sketch of the residual (TurboQuant_prod)
Metrics:
  inner-product error RMS, inner-product bias (slope of estimate vs true),
  attention-output error after softmax (relative L2 vs exact attention).
"""
import numpy as np

rng = np.random.default_rng(0)
d, n_keys, n_q = 128, 2048, 256
n_outlier, outlier_scale = 4, 12.0


def hadamard(n):
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H / np.sqrt(n)


H = hadamard(d)
signs = rng.choice([-1.0, 1.0], size=d)
R = H * signs  # random-sign Hadamard: x -> R @ x  (rows of H scaled by column signs)
R = H @ np.diag(signs)

# --- synthetic keys / queries -------------------------------------------------
out_ch = rng.choice(d, n_outlier, replace=False)
scale = np.ones(d)
scale[out_ch] = outlier_scale
K = rng.standard_normal((n_keys, d)) * scale + 0.5 * scale * (rng.random(d) - 0.5)
Q = rng.standard_normal((n_q, d)) * 0.3
V = rng.standard_normal((n_keys, d))


# --- quantizers ---------------------------------------------------------------
def uniform_per_token(X, bits):
    lo, hi = X.min(1, keepdims=True), X.max(1, keepdims=True)
    step = (hi - lo) / (2**bits - 1)
    return np.round((X - lo) / step) * step + lo


def lloyd_max_gauss(bits, sigma, iters=200):
    samples = rng.standard_normal(400_000) * sigma
    c = np.quantile(samples, (np.arange(2**bits) + 0.5) / 2**bits)
    for _ in range(iters):
        idx = np.abs(samples[:, None] - c[None]).argmin(1)
        c = np.array([samples[idx == i].mean() for i in range(len(c))])
    return np.sort(c)


def lm_quant(X, cents):
    idx = np.abs(X[..., None] - cents).argmin(-1)
    return cents[idx]


def tq_mse(K, bits, norm_correct=False):
    norms = np.linalg.norm(K, axis=1, keepdims=True)
    U = (K / norms) @ R.T                      # rotate unit vectors
    cents = lloyd_max_gauss(bits, 1 / np.sqrt(d))
    Uq = lm_quant(U, cents)
    if norm_correct:
        Uq = Uq / np.linalg.norm(Uq, axis=1, keepdims=True)
    return (Uq @ R) * norms                    # un-rotate, rescale


def tq_prod_scores(Q, K, bits_total):
    """(bits_total-1)-bit MSE + 1-bit QJL on residual; returns score estimates."""
    Kmse = tq_mse(K, bits_total - 1)
    resid = K - Kmse
    m = d
    S = rng.standard_normal((m, d))
    sgn = np.sign(resid @ S.T)                  # 1 bit per sketch coord
    rnorm = np.linalg.norm(resid, axis=1)
    qjl = np.sqrt(np.pi / 2) / m * (Q @ S.T) @ (sgn * rnorm[:, None]).T
    return Q @ Kmse.T + qjl


# --- evaluate -----------------------------------------------------------------
true_scores = Q @ K.T


def attn(scores):
    s = scores / np.sqrt(d)
    s = s - s.max(1, keepdims=True)
    w = np.exp(s)
    w /= w.sum(1, keepdims=True)
    return w @ V


true_out = attn(true_scores)


def report(name, scores):
    err = scores - true_scores
    slope = (scores * true_scores).sum() / (true_scores**2).sum()
    rel_out = np.linalg.norm(attn(scores) - true_out) / np.linalg.norm(true_out)
    print(f"{name:42s} IP-RMS {np.sqrt((err**2).mean()):7.3f}  "
          f"slope {slope:6.3f}  attn-out err {100*rel_out:6.2f}%")
    return dict(name=name, ip_rms=float(np.sqrt((err**2).mean())),
                slope=float(slope), attn_err=float(rel_out))


if __name__ == "__main__":
    print(f"keys: d={d}, {n_outlier} outlier channels x{outlier_scale}; "
          f"{n_keys} keys, {n_q} queries\n")
    rows = [
        report("A  uniform 3-bit, no rotation", Q @ uniform_per_token(K, 3).T),
        report("B  Hadamard + uniform 3-bit", Q @ (uniform_per_token(K @ R.T, 3) @ R).T),
        report("C  Hadamard + Lloyd-Max 3-bit (TQ_mse)", Q @ tq_mse(K, 3).T),
        report("D  C + norm correction (vLLM)", Q @ tq_mse(K, 3, True).T),
        report("E  Lloyd-Max 2-bit + 1-bit QJL (TQ_prod)", tq_prod_scores(Q, K, 3)),
    ]
    import json, pathlib
    pathlib.Path(__file__).with_name("k4_demo_results.json").write_text(
        json.dumps(rows, indent=2))
