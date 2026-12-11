"""Three-class classification on 2-D blobs with a small MLP. Uses rmath only.

Cross-entropy, AdamW, a cosine learning-rate schedule and gradient clipping.

Run:  python examples/classify_blobs.py
"""
import random

import rmath.array as ra
from rmath.array import AdamW, Array, CosineAnnealingLR, Tensor, clip_grad_norm_

CENTRES = [[0.0, 3.0], [-3.0, -2.0], [3.0, -2.0]]


def make_blobs(n=180, seed=0):
    rng = random.Random(seed)
    labels = [rng.randrange(3) for _ in range(n)]
    centres = Array([CENTRES[c] for c in labels])
    return centres + ra.normal(0.0, 0.8, n, 2, seed=seed), labels


def main(epochs=150, hidden=16, seed=0, verbose=True):
    x, labels = make_blobs(seed=seed)
    X = Tensor(x)

    W1 = Tensor(ra.randn(2, hidden, seed=seed) * 0.5, requires_grad=True)
    b1 = Tensor.zeros(1, hidden, requires_grad=True)
    W2 = Tensor(ra.randn(hidden, 3, seed=seed + 1) * 0.5, requires_grad=True)
    b2 = Tensor.zeros(1, 3, requires_grad=True)
    params = [W1, b1, W2, b2]
    opt = AdamW(params, lr=0.02, weight_decay=0.01)
    sched = CosineAnnealingLR(opt, t_max=epochs)

    def logits():
        return (X.matmul(W1) + b1).relu().matmul(W2) + b2

    for epoch in range(epochs):
        opt.zero_grad()
        loss = logits().cross_entropy_loss(labels)
        loss.backward()
        clip_grad_norm_(params, max_norm=5.0)
        opt.step()
        sched.step()
        if verbose and epoch % 30 == 0:
            print(f"epoch {epoch:3d}  loss {loss.item():.4f}")

    predicted = logits().argmax(axis=1).data.to_flat_list()
    accuracy = sum(int(p) == c for p, c in zip(predicted, labels)) / len(labels)
    if verbose:
        print(f"final loss {loss.item():.4f}   accuracy {accuracy:.3f}")
    return {"loss": loss.item(), "accuracy": accuracy}


if __name__ == "__main__":
    from _metrics import measure

    with measure("classify_blobs"):
        main()
