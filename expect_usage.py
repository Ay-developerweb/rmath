import rmath as rm
import time
import os

def get_mem_mb():
    try:
        import psutil
        return psutil.Process(os.getpid()).memory_info().rss / 1024 / 1024
    except ImportError:
        return 0.0

# ============================================================
# XOR — 2-layer net (2 → 4 → 1), manual backprop
# ============================================================

print("=" * 60)
print("XOR: 2-layer net (2 -> 4 -> 1)")
print("=" * 60)

X_xor = rm.Tensor([
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, 0.0],
    [1.0, 1.0],
])
y_xor = rm.Tensor([
    [0.0],
    [1.0],
    [1.0],
    [0.0],
])

start_xor = time.time()
lr = 1.0

for trial in range(5):
    W1 = rm.Tensor.randn(2, 4, requires_grad=True)
    b1 = rm.Tensor.zeros(1, 4, requires_grad=True)
    W2 = rm.Tensor.randn(4, 1, requires_grad=True)
    b2 = rm.Tensor.zeros(1, 1, requires_grad=True)

    for epoch in range(20000):
        h1 = X_xor.matmul(W1).add(b1).relu()
        y_pred = h1.matmul(W2).add(b2).sigmoid()
        loss = y_pred.mse_loss(y_xor)
        loss.backward()
        with rm.no_grad():
            W1 -= W1.grad * lr; b1 -= b1.grad * lr
            W2 -= W2.grad * lr; b2 -= b2.grad * lr
            W1.grad = None; b1.grad = None
            W2.grad = None; b2.grad = None
        if epoch % 5000 == 0:
            print(f"  Trial {trial+1}, epoch {epoch:5d}: loss={float(loss.data.to_flat_list()[0]):.6f}")

    h1 = X_xor.matmul(W1).add(b1).relu()
    probs = h1.matmul(W2).add(b2).sigmoid()
    preds = [1 if p > 0.5 else 0 for p in probs.data.to_flat_list()]
    if preds == [0, 1, 1, 0]:
        elapsed_xor = time.time() - start_xor
        print(f"  Solved on trial {trial+1} in {elapsed_xor:.4f}s")
        break
else:
    print(f"  Best preds={preds}")

print(f"  Params: {2*4+4 + 4*1+1} = 13")
print()

# ============================================================
# 8-bit Parity — 3-layer net (8 → 16 → 16 → 1), SGD + momentum
# ============================================================

print("=" * 60)
print("8-BIT PARITY: 3-layer net (8 -> 16 -> 16 -> 1)")
print("=" * 60)

start = time.time()
mem_before = get_mem_mb()

# Dataset: all 256 8-bit patterns
n = rm.VectorInt.range(0, 256)
cols = []
for i in range(8):
    col = ((n >> (7 - i)) & 1).to_f64()
    cols.append(col.to_list())

X_raw = []
for row_idx in range(256):
    X_raw.append([cols[col_idx][row_idx] for col_idx in range(8)])

X_arr = rm.Array(X_raw)

total = cols[0]
for c in cols[1:]:
    total = [t + ci for t, ci in zip(total, c)]
y_arr = rm.Array([[t % 2.0] for t in total])

X = rm.Tensor(X_arr, requires_grad=False)
y = rm.Tensor(y_arr, requires_grad=False)

# Model: 8 -> 16 -> 16 -> 1
W1 = rm.Tensor(rm.nn.initializers.he_uniform(8, 16, seed=1), requires_grad=True)
b1 = rm.Tensor(rm.Array.zeros_nd((1, 16)), requires_grad=True)
W2 = rm.Tensor(rm.nn.initializers.he_uniform(16, 16, seed=2), requires_grad=True)
b2 = rm.Tensor(rm.Array.zeros_nd((1, 16)), requires_grad=True)
W3 = rm.Tensor(rm.nn.initializers.glorot_uniform(16, 1, seed=3), requires_grad=True)
b3 = rm.Tensor(rm.Array.zeros_nd((1, 1)), requires_grad=True)

params = 8*16+16 + 16*16+16 + 16*1+1
print(f"  Parameters: {params}")

def forward(x):
    z1 = x @ W1 + b1
    a1 = z1.relu()
    z2 = a1 @ W2 + b2
    a2 = z2.relu()
    z3 = a2 @ W3 + b3
    return z3.sigmoid()

# SGD + momentum
lr = 0.05
epochs = 5000
momentum = 0.9

vw1 = rm.Array.zeros_nd(W1.data.shape)
vb1 = rm.Array.zeros_nd(b1.data.shape)
vw2 = rm.Array.zeros_nd(W2.data.shape)
vb2 = rm.Array.zeros_nd(b2.data.shape)
vw3 = rm.Array.zeros_nd(W3.data.shape)
vb3 = rm.Array.zeros_nd(b3.data.shape)

for epoch in range(epochs):
    y_pred = forward(X)
    diff = y_pred - y
    loss = (diff * diff).mean()
    loss.backward()

    vw1 = vw1 * momentum + W1.grad * lr
    W1.update_data(W1.data - vw1); W1.zero_grad()
    vb1 = vb1 * momentum + b1.grad * lr
    b1.update_data(b1.data - vb1); b1.zero_grad()
    vw2 = vw2 * momentum + W2.grad * lr
    W2.update_data(W2.data - vw2); W2.zero_grad()
    vb2 = vb2 * momentum + b2.grad * lr
    b2.update_data(b2.data - vb2); b2.zero_grad()
    vw3 = vw3 * momentum + W3.grad * lr
    W3.update_data(W3.data - vw3); W3.zero_grad()
    vb3 = vb3 * momentum + b3.grad * lr
    b3.update_data(b3.data - vb3); b3.zero_grad()

    if (epoch + 1) % 500 == 0 or epoch == 0:
        pred_data = y_pred.data.to_list()
        correct = sum(1 for i in range(256) if (pred_data[i][0] >= 0.5) == (y_arr[i].to_list()[0][0] >= 0.5))
        loss_val = loss.data.to_list()[0][0]
        print(f"  Epoch [{epoch+1:4d}/{epochs}], Loss: {loss_val:.6f}, Accuracy: {correct/256*100:.2f}%")

elapsed = time.time() - start
mem_after = get_mem_mb()

y_pred = forward(X)
pred_data = y_pred.data.to_list()
correct = sum(1 for i in range(256) if (pred_data[i][0] >= 0.5) == (y_arr[i].to_list()[0][0] >= 0.5))

print()
print("=" * 60)
print("RESULTS")
print("=" * 60)
print(f"  Accuracy:      {correct}/256 ({correct/256*100:.1f}%)")
print(f"  Parameters:    {params}")
print(f"  Training time: {elapsed:.4f}s")
print(f"  Avg epoch:     {elapsed / epochs * 1000:.4f}ms")
if mem_before > 0:
    print(f"  Memory used:   {mem_after - mem_before:.1f}MB")
