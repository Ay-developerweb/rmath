"""Mini-batch training with a train/validation split, evaluation without gradients, and a
learning-rate schedule. Three-class MLP on 2-D blobs. Uses rmath only.

Run:  python examples/minibatch_training.py
"""
import random

import rmath.array as ra
from rmath.array import AdamW, Array, StepLR, Tensor

CENTRES = [[0.0, 3.0], [-3.0, -2.0], [3.0, -2.0]]


def accuracy_of(logits, labels):
    predicted = logits.argmax(axis=1).data.to_flat_list()
    return sum(int(p) == c for p, c in zip(predicted, labels)) / len(labels)


def main(epochs=30, batch_size=32, hidden=16, seed=0, verbose=True):
    rng = random.Random(seed)
    n = 400
    labels = [rng.randrange(3) for _ in range(n)]
    x = Array([CENTRES[c] for c in labels]) + ra.normal(0.0, 1.0, n, 2, seed=seed)

    split = int(0.8 * n)
    x_train, y_train = x[:split], labels[:split]
    X_val, y_val = Tensor(x[split:]), labels[split:]

    W1 = Tensor(ra.randn(2, hidden, seed=seed) * 0.5, requires_grad=True)
    b1 = Tensor.zeros(1, hidden, requires_grad=True)
    W2 = Tensor(ra.randn(hidden, 3, seed=seed + 1) * 0.5, requires_grad=True)
    b2 = Tensor.zeros(1, 3, requires_grad=True)
    opt = AdamW([W1, b1, W2, b2], lr=0.02, weight_decay=0.01)
    sched = StepLR(opt, step_size=10, gamma=0.5)

    def model(inputs):
        return (inputs.matmul(W1) + b1).relu().matmul(W2) + b2

    val_accuracy = 0.0
    for epoch in range(epochs):
        for start in range(0, split, batch_size):
            batch = Tensor(x_train[start:start + batch_size])
            loss = model(batch).cross_entropy_loss(y_train[start:start + batch_size])
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()

        ra.set_grad_enabled(False)
        try:
            val_accuracy = accuracy_of(model(X_val), y_val)
        finally:
            ra.set_grad_enabled(True)
        if verbose and epoch % 5 == 0:
            print(f"epoch {epoch:2d}  last batch loss {loss.item():.4f}  validation accuracy {val_accuracy:.3f}  lr {opt.lr:.4f}")

    if verbose:
        print(f"final validation accuracy {val_accuracy:.3f}")
    return {"val_accuracy": val_accuracy}


if __name__ == "__main__":
    from _metrics import measure

    with measure("minibatch_training"):
        main()
