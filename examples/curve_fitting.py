"""Fit y = sin(x) on [-3, 3] with a small tanh network (nonlinear regression). Uses rmath only.

Run:  python examples/curve_fitting.py
"""
import rmath.array as ra
from rmath.array import Adam, ExponentialLR, Tensor


def main(epochs=1500, hidden=24, seed=0, verbose=True):
    n = 64
    xs = [[-3.0 + 6.0 * i / (n - 1)] for i in range(n)]
    X = Tensor(xs)
    Y = Tensor(Tensor(xs).data.sin())

    W1 = Tensor(ra.randn(1, hidden, seed=seed), requires_grad=True)
    b1 = Tensor.zeros(1, hidden, requires_grad=True)
    W2 = Tensor(ra.randn(hidden, hidden, seed=seed + 1) * 0.3, requires_grad=True)
    b2 = Tensor.zeros(1, hidden, requires_grad=True)
    W3 = Tensor(ra.randn(hidden, 1, seed=seed + 2) * 0.3, requires_grad=True)
    b3 = Tensor.zeros(1, 1, requires_grad=True)
    opt = Adam([W1, b1, W2, b2, W3, b3], lr=0.01)
    sched = ExponentialLR(opt, gamma=0.998)

    def forward():
        h = (X.matmul(W1) + b1).tanh()
        h = (h.matmul(W2) + b2).tanh()
        return h.matmul(W3) + b3

    for epoch in range(epochs):
        opt.zero_grad()
        loss = (forward() - Y).pow(2).mean()
        loss.backward()
        opt.step()
        sched.step()
        if verbose and epoch % 300 == 0:
            print(f"epoch {epoch:4d}  loss {loss.item():.6f}")

    final_loss = (forward() - Y).pow(2).mean().item()
    if verbose:
        print(f"final mean squared error {final_loss:.6f}")
    return {"loss": final_loss}


if __name__ == "__main__":
    from _metrics import measure

    with measure("curve_fitting"):
        main()
