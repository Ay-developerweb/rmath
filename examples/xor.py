"""XOR with a two-layer network, trained with Adam.

Run:  python examples/xor.py
"""
import numpy as np

import rmath.array as ra
from rmath.array import Adam, Tensor


def main(epochs=800, hidden=8, lr=0.05, seed=0, verbose=True):
    X = Tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    Y = Tensor([[0.0], [1.0], [1.0], [0.0]])

    W1 = Tensor(ra.randn(2, hidden, seed=seed), requires_grad=True)
    b1 = Tensor.zeros(1, hidden, requires_grad=True)
    W2 = Tensor(ra.randn(hidden, 1, seed=seed + 1), requires_grad=True)
    b2 = Tensor.zeros(1, 1, requires_grad=True)
    opt = Adam([W1, b1, W2, b2], lr=lr)

    def forward():
        h = (X.matmul(W1) + b1).tanh()
        return (h.matmul(W2) + b2).sigmoid()

    for epoch in range(epochs):
        opt.zero_grad()
        loss = ((forward() - Y) ** 2).mean()
        loss.backward()
        opt.step()
        if verbose and epoch % 100 == 0:
            print(f"epoch {epoch:4d}  loss {loss.item():.5f}")

    out = np.asarray(forward().to_numpy()).reshape(-1)
    final_loss = float(((out - np.asarray(Y.to_numpy()).reshape(-1)) ** 2).mean())
    if verbose:
        print("predictions:", np.round(out, 3), " (targets 0 1 1 0)")
        print(f"final loss {final_loss:.5f}")
    return {"loss": final_loss, "predictions": out}


if __name__ == "__main__":
    main()
