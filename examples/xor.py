"""XOR with a two-layer network, trained with Adam. Uses rmath only.

Run:  python examples/xor.py
"""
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

    predictions = forward().data.to_flat_list()
    final_loss = ((forward() - Y) ** 2).mean().item()
    if verbose:
        print("predictions:", [round(p, 3) for p in predictions], " (targets 0 1 1 0)")
        print(f"final loss {final_loss:.5f}")
    return {"loss": final_loss, "predictions": predictions}


if __name__ == "__main__":
    from _metrics import measure

    with measure("xor"):
        main()
