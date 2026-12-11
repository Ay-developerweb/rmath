"""Three-class classification on 2-D blobs with a small MLP.

Uses cross-entropy, AdamW, a cosine learning-rate schedule and gradient clipping.

Run:  python examples/classify_blobs.py
"""
import numpy as np

import rmath.array as ra
from rmath.array import AdamW, CosineAnnealingLR, Tensor, clip_grad_norm_


def make_blobs(per_class=60, seed=0):
    rng = np.random.default_rng(seed)
    centres = np.array([[0.0, 3.0], [-3.0, -2.0], [3.0, -2.0]])
    x = np.concatenate([c + rng.normal(scale=0.8, size=(per_class, 2)) for c in centres])
    y = np.repeat(np.arange(3), per_class)
    order = rng.permutation(len(y))
    return x[order], y[order]


def main(epochs=150, hidden=16, seed=0, verbose=True):
    x, y = make_blobs(seed=seed)
    X = Tensor(x)
    labels = [int(v) for v in y]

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

    predicted = np.argmax(np.asarray(logits().to_numpy()), axis=1)
    accuracy = float((predicted == y).mean())
    if verbose:
        print(f"final loss {loss.item():.4f}   accuracy {accuracy:.3f}")
    return {"loss": loss.item(), "accuracy": accuracy}


if __name__ == "__main__":
    main()
