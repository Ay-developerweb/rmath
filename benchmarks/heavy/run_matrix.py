"""Matrix / N-D / autodiff benchmark: rmath Array and Tensor vs NumPy, SciPy and JAX.

What is different from run_heavy.py
  * every case is run in its OWN fresh process per library, so peak memory (resident-set
    high-water mark above the post-setup baseline) is measured per case, not per script;
  * cases are written in each library's own idiom.  rmath is NOT assumed to mirror NumPy:
    e.g. `Array.covariance()` takes columns as variables, `rm.stats.correlation_matrix`
    takes rows as variables, reductions take `axis=0/1` on 2-D data only (3-D data is
    reduced by reshaping to 2-D first), `Array.softmax()` is row-wise, `transpose()`
    reverses all axes (use `.mT` / `swapaxes(-1, -2)` for batched matrices), `cumsum` is flat.  Every case checks the numbers agree;
  * timing: warm-up, then median of repeats with the garbage collector off.  The headline number
    is end-to-end (the result is converted to a NumPy array, which a NumPy pipeline pays after
    every call).  A second "native" number excludes that conversion (what a chain of rmath
    operations pays); it is not reported for ops that only return a lazy view, such as
    transpose, because the real copy would then be hidden inside the conversion.

Usage:
    python run_matrix.py --out results_matrix.json
    python run_matrix.py --scale 0.02 --out smoke.json        # quick smoke test
    python run_matrix.py --only finance,ml --threads 1
Internal:
    python run_matrix.py --child <case-name> <lib> --scratch DIR
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time

ap = argparse.ArgumentParser()
ap.add_argument("--out", default="results_matrix.json")
ap.add_argument("--scale", type=float, default=1.0, help="multiply problem sizes (matrix sides scale by sqrt)")
ap.add_argument("--threads", type=int, default=0)
ap.add_argument("--only", default="", help="comma separated suite names or case names")
ap.add_argument("--budget", type=float, default=1.0)
ap.add_argument("--child", nargs=2, metavar=("CASE", "LIB"))
ap.add_argument("--scratch", default="")
args = ap.parse_args()

if args.threads:
    for var in ("RAYON_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = str(args.threads)
    os.environ.setdefault("XLA_FLAGS", f"--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads={args.threads}")

import numpy as np  # noqa: E402
import scipy.linalg  # noqa: E402
import scipy.signal  # noqa: E402
import scipy.spatial.distance as spd  # noqa: E402

import rmath as rm  # noqa: E402

SCALE = args.scale
CASES: list[dict] = []


def dim(n: int) -> int:
    """Scale a matrix side so the element count scales linearly with --scale."""
    return max(8, int(n * math.sqrt(SCALE)))


def cnt(n: int) -> int:
    return max(16, int(n * SCALE))


def reg(suite, name, size, ref="numpy", tol=1e-7, libs=("rm", "np"), note="", view=False):
    def deco(f):
        CASES.append(dict(suite=suite, name=name, size=size, ref=ref, tol=tol, libs=libs, note=note, view=view, f=f))
        return f
    return deco


def R(seed):
    return np.random.default_rng(seed)


def spd_matrix(n, seed):
    g = R(seed).standard_normal((n, n))
    return g @ g.T / n + np.eye(n)


def A(x):  # numpy -> rmath Array
    return rm.Array.from_numpy(np.ascontiguousarray(x))


EXPORT_S = [0.0]   # seconds spent converting rmath results to NumPy inside the current call


def N(x):  # rmath -> numpy; the time spent here is tracked separately from the operation itself
    t0 = time.perf_counter()
    if hasattr(x, "to_numpy"):
        r = np.asarray(x.to_numpy())
    else:
        r = np.asarray(x, dtype=float)
    EXPORT_S[0] += time.perf_counter() - t0
    return r


# =========================================================================== FINANCE
@reg("finance", "Covariance matrix of returns", "100k days x 400 assets")
def _(lib):
    X = R(1).standard_normal((cnt(100_000), dim(400)))
    if lib == "rm":
        a = A(X)
        return lambda: N(a.covariance())            # rmath: columns are variables
    return lambda: np.cov(X, rowvar=False)


@reg("finance", "Correlation matrix of returns", "400 assets x 100k days")
def _(lib):
    X = R(2).standard_normal((dim(400), cnt(100_000)))
    if lib == "rm":
        a = A(X)
        return lambda: N(rm.stats.correlation_matrix(a))   # rmath: rows are variables
    return lambda: np.corrcoef(X)


@reg("finance", "Variance of 20k portfolios  wSw'", "20k x 500 weights, 500x500 cov")
def _(lib):
    n = dim(500)
    W = R(3).random((cnt(20_000), n))
    S = spd_matrix(n, 4)
    if lib == "rm":
        w, s = A(W), A(S)
        return lambda: N((w.matmul(s) * w).sum(axis=1))
    return lambda: ((W @ S) * W).sum(axis=1)


@reg("finance", "Correlated Monte-Carlo + VaR(5%)", "400k scenarios x 250 assets", tol=1e-6)
def _(lib):
    n = dim(250)
    Z = R(5).standard_normal((cnt(400_000), n))
    L = np.linalg.cholesky(spd_matrix(n, 6) * 1e-4)
    w = R(7).random((n, 1)) / n
    if lib == "rm":
        z, lt, wv = A(Z), A(L.T), A(w)
        return lambda: np.asarray([z.matmul(lt).matmul(wv).percentile(5.0)])
    return lambda: np.asarray([np.percentile((Z @ L.T) @ w, 5.0)])


@reg("finance", "Min-variance weights  solve(S, mu)", "3000 x 3000 SPD")
def _(lib):
    n = dim(3000)
    S, mu = spd_matrix(n, 8), R(9).standard_normal((n, 1))
    if lib == "rm":
        s, m = A(S), A(mu)
        return lambda: N(rm.linalg.solve(s, m))
    return lambda: np.linalg.solve(S, mu)


@reg("finance", "PCA of covariance (eigh)", "1000 x 1000", tol=1e-6)
def _(lib):
    S = spd_matrix(dim(1000), 10)
    if lib == "rm":
        s = A(S)
        return lambda: np.sort(N(rm.linalg.eigh(s)[0]))
    return lambda: np.sort(np.linalg.eigh(S)[0])


@reg("finance", "OLS via normal equations", "200k x 200 design", tol=1e-6)
def _(lib):
    X, y = R(11).standard_normal((cnt(200_000), dim(200))), R(12).standard_normal((cnt(200_000), 1))
    if lib == "rm":
        x, yy = A(X), A(y)
        return lambda: N(rm.linalg.solve(x.gram_matrix(), x.T.matmul(yy)))
    return lambda: np.linalg.solve(X.T @ X, X.T @ y)


@reg("finance", "Least squares via QR", "100k x 100 design", tol=1e-6)
def _(lib):
    X, y = R(13).standard_normal((cnt(100_000), dim(100))), R(14).standard_normal((cnt(100_000), 1))
    if lib == "rm":
        x, yy = A(X), A(y)

        def f():
            q, r = rm.linalg.qr(x)
            return N(rm.linalg.solve(r, q.T.matmul(yy)))
        return f
    return lambda: np.linalg.lstsq(X, y, rcond=None)[0]


@reg("finance", "Cholesky + log-determinant", "3000 x 3000 SPD", tol=1e-6)
def _(lib):
    S = spd_matrix(dim(3000), 15)
    if lib == "rm":
        s = A(S)
        return lambda: np.asarray([rm.linalg.slogdet(s)[1], float(N(rm.linalg.cholesky(s)).sum())])
    return lambda: np.asarray([np.linalg.slogdet(S)[1], np.linalg.cholesky(S).sum()])


# ========================================================================= ENGINEERING
@reg("engineering", "Dense solve, many right-hand sides", "A 2500x2500, B 2500x250", tol=1e-6)
def _(lib):
    n = dim(2500)
    M, B = spd_matrix(n, 20), R(21).standard_normal((n, dim(250)))
    if lib == "rm":
        m, b = A(M), A(B)
        return lambda: N(rm.linalg.solve(m, b))
    return lambda: np.linalg.solve(M, B)


@reg("engineering", "Modal analysis (symmetric eigh)", "1500 x 1500", tol=1e-6)
def _(lib):
    K = spd_matrix(dim(1500), 22)
    if lib == "rm":
        k = A(K)
        return lambda: np.sort(N(rm.linalg.eigh(k)[0]))
    return lambda: np.sort(np.linalg.eigh(K)[0])


@reg("engineering", "Matrix inverse", "2000 x 2000", tol=1e-6)
def _(lib):
    M = spd_matrix(dim(2000), 23)
    if lib == "rm":
        m = A(M)
        return lambda: N(rm.linalg.inv(m))
    return lambda: np.linalg.inv(M)


@reg("engineering", "FFT power spectrum", "2^22 samples", ref="numpy", tol=1e-6)
def _(lib):
    n = 1 << max(10, int(22 + math.log2(max(SCALE, 1e-3))))
    x = R(24).standard_normal(n)
    if lib == "rm":
        v = rm.Vector(x.tolist()) if False else rm.Vector.from_numpy(x)
        return lambda: np.abs(np.asarray(rm.signal.rfft(v).to_numpy()))
    return lambda: np.abs(np.fft.rfft(x))


@reg("engineering", "FIR filter (FFT convolution)", "4M samples * 2001 taps", ref="scipy", tol=1e-6)
def _(lib):
    x, h = R(25).standard_normal(cnt(4_000_000)), R(26).standard_normal(2001)
    if lib == "rm":
        v, k = rm.Vector.from_numpy(x), rm.Vector.from_numpy(h)
        return lambda: np.asarray(rm.signal.convolve(v, k, "same").to_numpy())
    return lambda: scipy.signal.fftconvolve(x, h, mode="same")


@reg("engineering", "3-D point-cloud rotation", "5M points x 3")
def _(lib):
    P = R(27).standard_normal((cnt(5_000_000), 3))
    th = 0.7
    Rz = np.array([[math.cos(th), -math.sin(th), 0], [math.sin(th), math.cos(th), 0], [0, 0, 1]])
    if lib == "rm":
        p, rt = A(P), A(Rz.T.copy())
        return lambda: N(p.matmul(rt))
    return lambda: P @ Rz.T


@reg("engineering", "2x2 average pooling (grid coarsening)", "8192 x 8192")
def _(lib):
    G = R(28).standard_normal((dim(8192), dim(8192)))
    G = G[: G.shape[0] // 2 * 2, : G.shape[1] // 2 * 2]
    if lib == "rm":
        g = A(G)
        return lambda: N(g.avg_pool2d(2))
    return lambda: G.reshape(G.shape[0] // 2, 2, G.shape[1] // 2, 2).mean(axis=(1, 3))


@reg("engineering", "Pairwise distances (cdist)", "4000 x 4000 points, 3-D")
def _(lib):
    P, Q = R(29).standard_normal((dim(4000), 3)), R(30).standard_normal((dim(4000), 3))
    if lib == "rm":
        p, q = A(P), A(Q)
        return lambda: N(p.cdist(q))
    return lambda: spd.cdist(P, Q)


# ====================================================================== DATA ANALYSIS
@reg("data", "Column z-score", "20k x 2000")
def _(lib):
    X = R(40).standard_normal((cnt(20_000), dim(2000))) * 3 + 5
    if lib == "rm":
        a = A(X)
        return lambda: N(a.normalize(a.mean(axis=0), a.std(axis=0)))
    return lambda: (X - X.mean(axis=0)) / X.std(axis=0, ddof=1)


@reg("data", "Row sums / column means", "8000 x 8000")
def _(lib):
    X = R(41).standard_normal((dim(8000), dim(8000)))
    if lib == "rm":
        a = A(X)
        return lambda: np.concatenate([N(a.sum(axis=1)).ravel(), N(a.mean(axis=0)).ravel()])
    return lambda: np.concatenate([X.sum(axis=1), X.mean(axis=0)])


@reg("data", "Column standard deviation", "20k x 2000")
def _(lib):
    X = R(42).standard_normal((cnt(20_000), dim(2000)))
    if lib == "rm":
        a = A(X)
        return lambda: N(a.std(axis=0))
    return lambda: X.std(axis=0, ddof=1)


@reg("data", "Transpose to a new contiguous array", "8192 x 4096", view=True)
def _(lib):
    X = R(43).standard_normal((dim(8192), dim(4096)))
    if lib == "rm":
        a = A(X)
        return lambda: N(a.transpose())
    return lambda: np.ascontiguousarray(X.T)


@reg("data", "Global median and 95th percentile", "20M values")
def _(lib):
    X = R(44).standard_normal((dim(4500), dim(4500)))
    if lib == "rm":
        a = A(X)
        return lambda: np.asarray([a.median(), a.percentile(95.0)])
    return lambda: np.asarray([np.median(X), np.percentile(X, 95.0)])


@reg("data", "Row-wise argmax", "10000 x 5000")
def _(lib):
    X = R(45).standard_normal((dim(10000), dim(5000)))
    if lib == "rm":
        a = A(X)
        return lambda: N(a.argmax(axis=1)).astype(float)
    return lambda: X.argmax(axis=1).astype(float)


@reg("data", "Cosine-similarity matrix", "6000 x 256 embeddings", tol=1e-6)
def _(lib):
    E = R(46).standard_normal((dim(6000), 256))
    if lib == "rm":
        e = A(E)

        def f():
            norms = rm.Array((e * e).sum(axis=1).sqrt()).expand_dims(1)   # row sums come back as a Vector
            n = e / norms
            return N(n.matmul(n.T))
        return f

    def g():
        n = E / np.linalg.norm(E, axis=1, keepdims=True)
        return n @ n.T
    return g


# ============================================================================== ML (2-D)
@reg("ml", "Dense layer + ReLU", "batch 8192, 1024 -> 1024")
def _(lib):
    X, W, b = R(60).standard_normal((dim(8192), dim(1024))), R(61).standard_normal((dim(1024), dim(1024))) * 0.03, R(62).standard_normal(dim(1024))
    if lib == "rm":
        x, w, bb = A(X), A(W), A(b.reshape(1, -1))
        return lambda: N((x.matmul(w) + bb).relu())
    return lambda: np.maximum(X @ W + b, 0.0)


@reg("ml", "Softmax cross-entropy loss", "65536 samples x 1000 classes", tol=1e-6)
def _(lib):
    L = R(63).standard_normal((cnt(65_536), dim(1000)))
    y = R(64).integers(0, L.shape[1], L.shape[0])
    if lib == "rm":
        l = A(L)
        oh = np.zeros_like(L)
        oh[np.arange(len(y)), y] = 1.0
        t = A(oh)
        return lambda: np.asarray([float(l.cross_entropy_loss(t))])

    def f():
        m = L.max(axis=1, keepdims=True)
        lse = np.log(np.exp(L - m).sum(axis=1)) + m[:, 0]
        return np.asarray([float((lse - L[np.arange(len(y)), y]).mean())])
    return f


@reg("ml", "Layer normalisation", "16384 x 1024", tol=1e-6)
def _(lib):
    X = R(65).standard_normal((cnt(16_384), dim(1024))) * 2 + 1
    if lib == "rm":
        a = A(X)
        return lambda: N(a.layer_norm(1e-5))
    return lambda: (X - X.mean(1, keepdims=True)) / np.sqrt(X.var(1, keepdims=True) + 1e-5)


@reg("ml", "k-means assignment step", "200k points x 32-d, 256 centroids")
def _(lib):
    P, C = R(66).standard_normal((cnt(200_000), 32)), R(67).standard_normal((256, 32))
    if lib == "rm":
        p, c = A(P), A(C)
        return lambda: N(p.cdist(c).argmin(axis=1)).astype(float)
    return lambda: spd.cdist(P, C).argmin(axis=1).astype(float)


@reg("ml", "Gelu + bias on activations", "1M x 64", tol=1e-6)
def _(lib):
    X, b = R(68).standard_normal((cnt(1_000_000), 64)), R(69).standard_normal(64)
    if lib == "rm":
        a, bb = A(X), A(b.reshape(1, -1))
        return lambda: N((a + bb).gelu())

    def f():
        z = X + b
        return 0.5 * z * (1 + np.tanh(0.7978845608028654 * (z + 0.044715 * z ** 3)))
    return f


# ============================================================================== 3-D / N-D
def _softmax_np(s):
    e = np.exp(s - s.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


@reg("nd", "Batched matmul (3-D)", "64 x 256x256 @ 256x256", tol=1e-6, libs=("rm", "np", "jax"))
def _(lib):
    B, n = cnt(64), dim(256)
    X, Y = R(80).standard_normal((B, n, n)), R(81).standard_normal((B, n, n))
    if lib == "rm":
        x, y = A(X), A(Y)
        return lambda: N(x.matmul(y))
    if lib == "jax":
        import jax
        import jax.numpy as jnp
        x, y = jnp.asarray(X), jnp.asarray(Y)
        f = jax.jit(lambda a, b: a @ b)
        return lambda: np.asarray(f(x, y).block_until_ready())
    return lambda: X @ Y


@reg("nd", "Self-attention  softmax(QK'/sqrt d)V", "batch 16, seq 512, d 64", tol=1e-6, libs=("rm", "np", "jax"))
def _(lib):
    B, S, D = cnt(16), dim(512), 64
    Q, K, V = (R(82 + i).standard_normal((B, S, D)) for i in range(3))
    if lib == "rm":
        q, k, v = A(Q), A(K), A(V)
        # rmath: .mT swaps the last two axes; softmax() is over the last axis
        return lambda: N((q.matmul(k.mT) * (1.0 / math.sqrt(D))).softmax().matmul(v))
    if lib == "jax":
        import jax
        import jax.numpy as jnp
        q, k, v = jnp.asarray(Q), jnp.asarray(K), jnp.asarray(V)
        f = jax.jit(lambda q, k, v: jax.nn.softmax(q @ k.transpose(0, 2, 1) / math.sqrt(D), axis=-1) @ v)
        return lambda: np.asarray(f(q, k, v).block_until_ready())
    return lambda: _softmax_np(Q @ K.transpose(0, 2, 1) / math.sqrt(D)) @ V


@reg("nd", "Broadcast bias + GELU on 3-D activations", "32 x 512 x 768", tol=1e-6, libs=("rm", "np", "jax"))
def _(lib):
    X, b = R(85).standard_normal((cnt(32), dim(512), 768)), R(86).standard_normal(768)

    def gelu(z, xp):
        return 0.5 * z * (1 + xp.tanh(0.7978845608028654 * (z + 0.044715 * z ** 3)))
    if lib == "rm":
        a, bb = A(X), A(b.reshape(1, 1, -1))
        return lambda: N((a + bb).gelu())
    if lib == "jax":
        import jax
        import jax.numpy as jnp
        a, bb = jnp.asarray(X), jnp.asarray(b)
        f = jax.jit(lambda a, b: gelu(a + b, jnp))
        return lambda: np.asarray(f(a, bb).block_until_ready())
    return lambda: gelu(X + b, np)


@reg("nd", "Token-wise mean/std over last axis (3-D)", "32 x 512 x 768")
def _(lib):
    X = R(87).standard_normal((cnt(32), dim(512), 768))
    if lib == "rm":
        a = A(X)

        def f():
            flat = a.reshape([a.shape[0] * a.shape[1], a.shape[2]])   # rmath idiom: axis= works on 2-D
            return np.concatenate([N(flat.mean(axis=1)).ravel(), N(flat.std(axis=1)).ravel()])
        return f
    return lambda: np.concatenate([X.mean(-1).ravel(), X.std(-1, ddof=1).ravel()])


@reg("nd", "Reduce 4-D feature maps (mean, std)", "32 x 64 x 112 x 112 (25M)", tol=1e-6)
def _(lib):
    X = R(88).standard_normal((cnt(32), 64, dim(112), dim(112)))
    if lib == "rm":
        a = A(X)
        return lambda: np.asarray([a.mean(), a.std()])
    return lambda: np.asarray([X.mean(), X.std(ddof=1)])


@reg("nd", "ReLU + scale on 4-D tensor", "32 x 64 x 112 x 112")
def _(lib):
    X = R(89).standard_normal((cnt(32), 64, dim(112), dim(112)))
    if lib == "rm":
        a = A(X)
        return lambda: N(a.relu() * 0.5)
    return lambda: np.maximum(X, 0.0) * 0.5


@reg("nd", "Reshape + transpose of 3-D batch", "64 x 512 x 512", view=True)
def _(lib):
    X = R(90).standard_normal((cnt(64), dim(512), dim(512)))
    if lib == "rm":
        a = A(X)
        return lambda: N(a.mT)                   # last two axes (batched matrix transpose)
    return lambda: np.ascontiguousarray(X.transpose(0, 2, 1))


# ================================================================ TENSOR (autodiff)
def _mlp_data(seed=100):
    B, i, h, o = cnt(4096), dim(1024), dim(512), 64
    g = R(seed)
    return (g.standard_normal((B, i)), g.standard_normal((B, o)),
            g.standard_normal((i, h)) * 0.03, g.standard_normal((h, o)) * 0.05)


@reg("tensor", "MLP forward + backward (2 layers)", "batch 4096, 1024-512-64", ref="jax", tol=1e-5, libs=("rm", "np", "jax"),
     note="Output compared: gradient norm of layer 1.  NumPy column is hand-written back-propagation.")
def _(lib):
    X, Y, W1, W2 = _mlp_data()
    if lib == "rm":
        x, y = rm.Tensor(X), rm.Tensor(Y)
        w1, w2 = rm.Tensor(W1, requires_grad=True), rm.Tensor(W2, requires_grad=True)

        def f():
            w1.zero_grad()
            w2.zero_grad()
            loss = x.matmul(w1).relu().matmul(w2).mse_loss(y)
            loss.backward()
            return np.asarray([float(np.linalg.norm(N(w1.grad)))])
        return f
    if lib == "jax":
        import jax
        import jax.numpy as jnp
        x, y, w1, w2 = map(jnp.asarray, (X, Y, W1, W2))
        g = jax.jit(jax.grad(lambda w1, w2: jnp.mean((jnp.maximum(x @ w1, 0) @ w2 - y) ** 2), argnums=0))
        return lambda: np.asarray([float(jnp.linalg.norm(g(w1, w2).block_until_ready()))])

    def f():
        h = np.maximum(X @ W1, 0)
        d = 2 * (h @ W2 - Y) / Y.size
        dh = (d @ W2.T) * (h > 0)
        return np.asarray([float(np.linalg.norm(X.T @ dh))])
    return f


@reg("tensor", "MLP training step with Adam", "batch 4096, 1024-512-64", ref="jax", tol=1e-5, libs=("rm", "np", "jax"),
     note="Output compared: loss of the first step.  Each repeat is one full step (forward, backward, update).")
def _(lib):
    X, Y, W1, W2 = _mlp_data()
    lr = 1e-3
    if lib == "rm":
        x, y = rm.Tensor(X), rm.Tensor(Y)
        w1, w2 = rm.Tensor(W1, requires_grad=True), rm.Tensor(W2, requires_grad=True)
        opt = rm.Adam([w1, w2], lr=lr)

        def f():
            opt.zero_grad()
            loss = x.matmul(w1).relu().matmul(w2).mse_loss(y)
            loss.backward()
            opt.step()
            return np.asarray([float(N(loss).ravel()[0])])
        return f
    if lib == "jax":
        import jax
        import jax.numpy as jnp
        x, y = jnp.asarray(X), jnp.asarray(Y)
        st = {"p": (jnp.asarray(W1), jnp.asarray(W2)), "m": [jnp.zeros_like(W1), jnp.zeros_like(W2)],
              "v": [jnp.zeros_like(W1), jnp.zeros_like(W2)], "t": 0}
        lossf = lambda p: jnp.mean((jnp.maximum(x @ p[0], 0) @ p[1] - y) ** 2)  # noqa: E731

        @jax.jit
        def step(p, m, v, t):
            l, g = jax.value_and_grad(lossf)(p)
            m = [0.9 * a + 0.1 * b for a, b in zip(m, g)]
            v = [0.999 * a + 0.001 * b * b for a, b in zip(v, g)]
            p = tuple(q - lr * (a / (1 - 0.9 ** t)) / (jnp.sqrt(b / (1 - 0.999 ** t)) + 1e-8) for q, a, b in zip(p, m, v))
            return l, p, m, v

        def f():
            st["t"] += 1
            l, st["p"], st["m"], st["v"] = step(st["p"], st["m"], st["v"], st["t"])
            return np.asarray([float(l.block_until_ready())])
        return f
    st = {"p": [W1.copy(), W2.copy()], "m": [np.zeros_like(W1), np.zeros_like(W2)], "v": [np.zeros_like(W1), np.zeros_like(W2)], "t": 0}

    def f():
        w1, w2 = st["p"]
        h = np.maximum(X @ w1, 0)
        out = h @ w2 - Y
        d = 2 * out / Y.size
        dh = (d @ w2.T) * (h > 0)
        gr = [X.T @ dh, h.T @ d]
        st["t"] += 1
        t = st["t"]
        for k in range(2):
            st["m"][k] = 0.9 * st["m"][k] + 0.1 * gr[k]
            st["v"][k] = 0.999 * st["v"][k] + 0.001 * gr[k] ** 2
            st["p"][k] = st["p"][k] - lr * (st["m"][k] / (1 - 0.9 ** t)) / (np.sqrt(st["v"][k] / (1 - 0.999 ** t)) + 1e-8)
        return np.asarray([float(np.mean(out ** 2))])
    return f


@reg("tensor", "Softmax classifier forward + backward", "batch 16384, 512 features, 100 classes", ref="jax", tol=1e-5, libs=("rm", "np", "jax"),
     note="Output compared: gradient norm of the weight matrix.")
def _(lib):
    B, F, C = cnt(16_384), dim(512), 100
    g = R(110)
    X, W = g.standard_normal((B, F)), g.standard_normal((F, C)) * 0.05
    y = g.integers(0, C, B)
    oh = np.zeros((B, C))
    oh[np.arange(B), y] = 1.0
    if lib == "rm":
        x, t, w = rm.Tensor(X), rm.Tensor(oh), rm.Tensor(W, requires_grad=True)

        def f():
            w.zero_grad()
            x.matmul(w).cross_entropy_loss(t).backward()
            return np.asarray([float(np.linalg.norm(N(w.grad)))])
        return f
    if lib == "jax":
        import jax
        import jax.numpy as jnp
        x, t, w = jnp.asarray(X), jnp.asarray(oh), jnp.asarray(W)
        gf = jax.jit(jax.grad(lambda w: -jnp.mean(jnp.sum(t * jax.nn.log_softmax(x @ w), axis=1))))
        return lambda: np.asarray([float(jnp.linalg.norm(gf(w).block_until_ready()))])

    def f():
        p = _softmax_np(X @ W)
        return np.asarray([float(np.linalg.norm(X.T @ (p - oh) / B))])
    return f


@reg("tensor", "Ridge regression gradient", "200k samples x 300 features", ref="jax", tol=1e-5, libs=("rm", "np", "jax"),
     note="Loss = mean squared error + 0.01 * ||w||^2.  Output compared: gradient norm.")
def _(lib):
    B, F = cnt(200_000), dim(300)
    g = R(120)
    X, y, W = g.standard_normal((B, F)), g.standard_normal((B, 1)), g.standard_normal((F, 1)) * 0.1
    lam = 0.01
    if lib == "rm":
        x, yy, w = rm.Tensor(X), rm.Tensor(y), rm.Tensor(W, requires_grad=True)

        def f():
            w.zero_grad()
            (x.matmul(w).mse_loss(yy) + (w * w).sum() * lam).backward()
            return np.asarray([float(np.linalg.norm(N(w.grad)))])
        return f
    if lib == "jax":
        import jax
        import jax.numpy as jnp
        x, yy, w = jnp.asarray(X), jnp.asarray(y), jnp.asarray(W)
        gf = jax.jit(jax.grad(lambda w: jnp.mean((x @ w - yy) ** 2) + lam * jnp.sum(w * w)))
        return lambda: np.asarray([float(jnp.linalg.norm(gf(w).block_until_ready()))])

    def f():
        return np.asarray([float(np.linalg.norm(2 * X.T @ (X @ W - y) / B + 2 * lam * W))])
    return f


# ================================================================================ runner
def _vm(field):
    """Linux: exact resident-set values from /proc (VmRSS, VmHWM)."""
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith(field):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float("nan")


def rss_of(pid):
    """Resident size in MB of ANOTHER process, on any OS (psutil if present, else ctypes / /proc / ps)."""
    try:
        import psutil
        return psutil.Process(pid).memory_info().rss / 2**20
    except Exception:
        pass
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
                            ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                            ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            h = k32.OpenProcess(0x0400 | 0x0010, False, pid)     # QUERY_INFORMATION | VM_READ
            if not h:
                return float("nan")
            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
            ok = psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb)
            k32.CloseHandle(h)
            return pmc.WorkingSetSize / 2**20 if ok else float("nan")
        if os.path.exists(f"/proc/{pid}/status"):
            for line in open(f"/proc/{pid}/status"):
                if line.startswith("VmRSS"):
                    return int(line.split()[1]) / 1024.0
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True).stdout
        return int(out.strip()) / 1024.0
    except Exception:
        return float("nan")


EXTERNAL = bool(os.environ.get("RM_BENCH_EXTERNAL")) or not os.path.exists("/proc/self/clear_refs")


def measure_peak(fn):
    """One call of fn -> (output, peak MB above the resident size before the call, or None).

    Linux: reset and read the kernel's high-water mark (exact, done in-process).
    Elsewhere: the parent process polls this process's resident size every ~2 ms between the
    `start` and `stop` marker files, so a busy interpreter cannot starve the sampler.  A spike
    shorter than the poll interval can be missed; large temporaries last far longer."""
    if not EXTERNAL:
        base = _vm("VmRSS")
        try:
            with open("/proc/self/clear_refs", "w") as fh:
                fh.write("5")
        except OSError:
            pass
        out = fn()
        return out, max(_vm("VmHWM") - base, 0.0)
    open(os.path.join(args.scratch, "start"), "w").close()
    time.sleep(0.05)                                  # let the parent record the baseline
    out = fn()
    time.sleep(0.01)
    open(os.path.join(args.scratch, "stop"), "w").close()
    time.sleep(0.05)
    return out, None


def run_child(name, lib):
    case = next(c for c in CASES if c["name"] == name)
    gc.collect()
    fn = case["f"](lib)
    warm = None
    if lib == "jax":                               # compile once so memory reflects execution, not XLA's compiler
        warm = np.asarray(fn(), dtype=float)
        gc.collect()
    out, peak_mb = measure_peak(fn)                # cold call: allocator has nothing cached, so the peak is honest
    first = warm if warm is not None else np.asarray(out, dtype=float)   # value of the very first call
    del out
    # timing
    gc.disable()
    def one():
        EXPORT_S[0] = 0.0
        t0 = time.perf_counter()
        fn()
        total = time.perf_counter() - t0
        return total, min(EXPORT_S[0], total)

    t1, e1 = one()
    reps = int(max(3, min(15, args.budget / max(t1, 1e-9))))
    runs = [(t1, e1)]
    for _ in range(reps - 1):
        runs.append(one())
    gc.enable()
    totals = sorted(t for t, _ in runs)
    ops = sorted(t - e for t, e in runs)          # total minus the time spent converting the result to NumPy
    exports = sorted(e for _, e in runs)
    np.save(os.path.join(args.scratch, f"{lib}.npy"), first)
    print(json.dumps({"median": statistics.median(totals), "native": statistics.median(ops),
                      "export": statistics.median(exports), "min": totals[0], "p25": totals[len(totals) // 4],
                      "p75": totals[(3 * len(totals)) // 4], "reps": len(totals), "peak_mb": peak_mb}))


def relerr(a, b):
    a, b = np.asarray(a, float).ravel(), np.asarray(b, float).ravel()
    if a.shape != b.shape:
        return float("inf")
    d = max(float(np.max(np.abs(b))), 1e-300)
    return float(np.max(np.abs(a - b)) / d)


def run_proc(cmd, scratch):
    """Run a child; on non-Linux also sample its resident size between the start/stop marker files."""
    if not EXTERNAL:
        return subprocess.run(cmd, capture_output=True, text=True), None
    for f in ("start", "stop"):
        try:
            os.remove(os.path.join(scratch, f))
        except OSError:
            pass
    env = dict(os.environ, RM_BENCH_EXTERNAL="1")
    pr = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    start, stop = os.path.join(scratch, "start"), os.path.join(scratch, "stop")
    base, peak = None, 0.0
    while pr.poll() is None:
        if os.path.exists(start) and not os.path.exists(stop):
            v = rss_of(pr.pid)
            if v == v:
                base = v if base is None else base
                peak = max(peak, v)
        time.sleep(0.002)
    so, se = pr.communicate()
    res = subprocess.CompletedProcess(cmd, pr.returncode, so, se)
    return res, (max(peak - base, 0.0) if base is not None else None)


def _fmb(v):
    return f"{v:7.0f}" if v is not None else "    n/a"


def run_parent():
    sel = [s for s in args.only.split(",") if s]
    results = []
    for c in CASES:
        if sel and c["suite"] not in sel and c["name"] not in sel:
            continue
        with tempfile.TemporaryDirectory() as scratch:
            rec = {"suite": c["suite"], "case": c["name"], "size": c["size"], "reference": c["ref"], "note": c["note"]}
            outs = {}
            ok = True
            for lib in c["libs"]:
                cmd = [sys.executable, os.path.abspath(__file__), "--child", c["name"], lib, "--scratch", scratch,
                       "--scale", str(SCALE), "--budget", str(args.budget)] + (["--threads", str(args.threads)] if args.threads else [])
                p, ext_peak = run_proc(cmd, scratch)
                if p.returncode != 0:
                    err = (p.stderr.strip().splitlines() or ["?"])[-1]
                    print(f"  {c['suite']:11} {c['name']:48} {lib} ERROR {err[:120]}", flush=True)
                    rec[f"{lib}_error"] = err[:300]
                    ok = False
                    continue
                outs[lib] = json.loads(p.stdout.strip().splitlines()[-1])
                if EXTERNAL:
                    outs[lib]["peak_mb"] = ext_peak
            if "rm" not in outs or not ok and "rm" not in outs:
                results.append(rec)
                continue
            refkey = "jax" if c["ref"] == "jax" and "jax" in outs else "np"
            if refkey not in outs:
                results.append(rec)
                continue
            r_rm, r_ref = outs["rm"], outs[refkey]
            err = relerr(np.load(os.path.join(scratch, "rm.npy")), np.load(os.path.join(scratch, f"{refkey}.npy")))
            rec.update({
                "rmath_ms": r_rm["median"] * 1e3, "ref_ms": r_ref["median"] * 1e3,
                "rmath_mb": r_rm["peak_mb"], "ref_mb": r_ref["peak_mb"],
                "speedup": r_ref["median"] / r_rm["median"], "rel_err": err,
                "rmath_native_ms": r_rm["native"] * 1e3, "rmath_export_ms": r_rm["export"] * 1e3,
                "speedup_native": r_ref["median"] / r_rm["native"], "view": bool(c.get("view")), "agrees": bool(err <= c["tol"]),
                "reps": [r_rm["reps"], r_ref["reps"]], "ref_lib": refkey,
            })
            for lib in ("np", "jax"):
                if lib in outs and lib != refkey:
                    rec[f"{lib}_ms"] = outs[lib]["median"] * 1e3
                    rec[f"{lib}_mb"] = outs[lib]["peak_mb"]
            results.append(rec)
            flag = "" if rec["agrees"] else "  <-- MISMATCH"
            print(f"  {c['suite']:11} {c['name']:48} rmath {rec['rmath_ms']:9.1f} ms {_fmb(rec['rmath_mb'])} MB | {refkey:5} {rec['ref_ms']:9.1f} ms {_fmb(rec['ref_mb'])} MB | x{rec['speedup']:6.2f} err {err:.1e}{flag}", flush=True)
    import numpy
    import scipy
    meta = {"python": platform.python_version(), "platform": platform.platform(), "cpus": os.cpu_count(),
            "numpy": numpy.__version__, "scipy": scipy.__version__, "rmath": getattr(rm, "__version__", "?"),
            "threads": args.threads or "default", "scale": SCALE}
    try:
        import jax
        meta["jax"] = jax.__version__
    except Exception:
        pass
    with open(args.out, "w") as fh:
        json.dump({"machine": meta, "results": results}, fh, indent=1)
    print(f"wrote {args.out} ({len(results)} cases)")


if __name__ == "__main__":
    if args.child:
        run_child(*args.child)
    else:
        run_parent()
