"""Linear regression y = 3*x1 - 2*x2 + 0.5 with SGD + momentum and a step LR schedule.

Run:  python examples/linear_regression.py
"""
import numpy as np

from rmath.array import SGD, StepLR, Tensor


def main(epochs=200, seed=0, verbose=True):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(256, 2))
    y = x @ np.array([[3.0], [-2.0]]) + 0.5 + 0.01 * rng.normal(size=(256, 1))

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

    weights = np.asarray(w.to_numpy()).reshape(-1)
    bias = float(np.asarray(b.to_numpy()).reshape(-1)[0])
    if verbose:
        print("weights:", np.round(weights, 3), " bias:", round(bias, 3), " (true: 3, -2, 0.5)")
    return {"weights": weights, "bias": bias, "loss": loss.item()}


if __name__ == "__main__":
    main()
