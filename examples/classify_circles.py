"""Binary classification of two concentric circles, which no linear model can separate.
A two-hidden-layer MLP with binary cross-entropy on logits. Uses rmath only.

Run:  python examples/classify_circles.py
"""
import math
import random

import rmath.array as ra
from rmath.array import Adam, Tensor


def make_circles(n=240, seed=0):
    rng = random.Random(seed)
    points, labels = [], []
    for _ in range(n):
        label = rng.randrange(2)
        radius = (1.0 if label == 0 else 2.5) + rng.gauss(0.0, 0.1)
        angle = rng.uniform(0.0, 2.0 * math.pi)
        points.append([radius * math.cos(angle), radius * math.sin(angle)])
        labels.append(label)
    return points, labels


def main(epochs=400, hidden=16, seed=0, verbose=True):
    points, labels = make_circles(seed=seed)
    X = Tensor(points)
    Y = Tensor([[float(c)] for c in labels])

    W1 = Tensor(ra.randn(2, hidden, seed=seed), requires_grad=True)
    b1 = Tensor.zeros(1, hidden, requires_grad=True)
    W2 = Tensor(ra.randn(hidden, hidden, seed=seed + 1) * 0.5, requires_grad=True)
    b2 = Tensor.zeros(1, hidden, requires_grad=True)
    W3 = Tensor(ra.randn(hidden, 1, seed=seed + 2) * 0.5, requires_grad=True)
    b3 = Tensor.zeros(1, 1, requires_grad=True)
    opt = Adam([W1, b1, W2, b2, W3, b3], lr=0.02)

    def logits():
        h = (X.matmul(W1) + b1).tanh()
        h = (h.matmul(W2) + b2).tanh()
        return h.matmul(W3) + b3

    for epoch in range(epochs):
        opt.zero_grad()
        loss = logits().binary_cross_entropy_with_logits(Y)
        loss.backward()
        opt.step()
        if verbose and epoch % 100 == 0:
            print(f"epoch {epoch:3d}  loss {loss.item():.4f}")

    predicted = [1 if z > 0 else 0 for z in logits().data.to_flat_list()]
    accuracy = sum(p == c for p, c in zip(predicted, labels)) / len(labels)
    if verbose:
        print(f"final loss {loss.item():.4f}   accuracy {accuracy:.3f}")
    return {"loss": loss.item(), "accuracy": accuracy}


if __name__ == "__main__":
    from _metrics import measure

    with measure("classify_circles"):
        main()
