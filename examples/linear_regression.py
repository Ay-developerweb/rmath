"""Linear regression y = 3*x1 - 2*x2 + 0.5 with SGD + momentum and a step LR schedule.
Uses rmath only.

Run:  python examples/linear_regression.py
"""
import rmath.array as ra
from rmath.array import SGD, Array, StepLR, Tensor


def main(epochs=200, seed=0, verbose=True):
    n = 256
    x = ra.randn(n, 2, seed=seed)
    y = x.matmul(Array([[3.0], [-2.0]])) + 0.5 + ra.normal(0.0, 0.01, n, 1, seed=seed + 1)

    X, Y = Tensor(x), Tensor(y)
    w = Tensor.zeros(2, 1, requires_grad=True)
    b = Tensor.zeros(1, 1, requires_grad=True)
    opt = SGD([w, b], lr=0.1, momentum=0.9)
    sched = StepLR(opt, step_size=50, gamma=0.3)

    for epoch in range(epochs):
        opt.zero_grad()
        loss = ((X.matmul(w) + b - Y) ** 2).mean()
        loss.backward()
        opt.step()
        sched.step()
        if verbose and epoch % 40 == 0:
            print(f"epoch {epoch:3d}  loss {loss.item():.6f}  lr {opt.lr:.5f}")

    weights = w.data.to_flat_list()
    bias = b.item()
    if verbose:
        print("weights:", [round(v, 3) for v in weights], " bias:", round(bias, 3), " (true: 3, -2, 0.5)")
    return {"weights": weights, "bias": bias, "loss": loss.item()}


if __name__ == "__main__":
    from _metrics import measure

    with measure("linear_regression"):
        main()
