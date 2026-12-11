"""Binary classification of two Gaussian blobs with logistic regression. Uses rmath only.

Run:  python examples/logistic_regression.py
"""
import random

import rmath.array as ra
from rmath.array import Adam, Array, Tensor


def make_data(n=200, seed=0):
    rng = random.Random(seed)
    labels = [rng.randrange(2) for _ in range(n)]
    centres = Array([[2.0, 2.0] if c else [-2.0, -2.0] for c in labels])
    return centres + ra.normal(0.0, 1.0, n, 2, seed=seed), labels


def main(epochs=150, seed=0, verbose=True):
    x, labels = make_data(seed=seed)
    X = Tensor(x)
    Y = Tensor([[float(c)] for c in labels])

    w = Tensor.zeros(2, 1, requires_grad=True)
    b = Tensor.zeros(1, 1, requires_grad=True)
    opt = Adam([w, b], lr=0.1)

    def logits():
        return X.matmul(w) + b

    for epoch in range(epochs):
        opt.zero_grad()
        loss = logits().binary_cross_entropy_with_logits(Y)
        loss.backward()
        opt.step()
        if verbose and epoch % 30 == 0:
            print(f"epoch {epoch:3d}  loss {loss.item():.4f}")

    predicted = [1 if z > 0 else 0 for z in logits().data.to_flat_list()]
    accuracy = sum(p == c for p, c in zip(predicted, labels)) / len(labels)
    if verbose:
        print(f"final loss {loss.item():.4f}   accuracy {accuracy:.3f}")
    return {"loss": loss.item(), "accuracy": accuracy}


if __name__ == "__main__":
    from _metrics import measure

    with measure("logistic_regression"):
        main()
