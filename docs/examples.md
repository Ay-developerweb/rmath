# Training examples

Seven small, complete training programs that use rmath only (no NumPy, no PyTorch). Each lives in
[`examples/`](https://github.com/Ay-developerweb/rmath/tree/main/examples), prints its loss as it
learns, and ends with a time and memory line. Run any of them with `python examples/<name>.py`.

| Example | Task | Model | Optimizer |
|---|---|---|---|
| `xor.py` | XOR | 2-layer tanh net | Adam |
| `linear_regression.py` | y = 3x1 - 2x2 + 0.5 | linear | SGD + momentum, StepLR |
| `logistic_regression.py` | two Gaussian blobs | logistic | SGD |
| `classify_blobs.py` | 3-class blobs | MLP | Adam |
| `classify_circles.py` | concentric circles | MLP | Adam |
| `curve_fitting.py` | y = sin(x) | tanh net | Adam |
| `minibatch_training.py` | train/validation split | MLP | SGD, schedule, gradient clipping |

## Time and memory

One run on the reference laptop (i5-8365U, Windows, rmath 0.2.0). Memory is the whole Python
process, so about 16 MB of it is the interpreter and rmath itself.

| Example | Time | CPU time | Peak memory |
|---|---|---|---|
| `linear_regression` | 0.016 s | 0.016 s | 16.6 MB |
| `logistic_regression` | 0.027 s | 0.172 s | 16.6 MB |
| `classify_blobs` | 0.052 s | 0.312 s | 17.0 MB |
| `minibatch_training` | 0.087 s | 0.359 s | 17.5 MB |
| `xor` | 0.130 s | 0.656 s | 16.4 MB |
| `classify_circles` | 0.295 s | 0.797 s | 17.4 MB |
| `curve_fitting` | 0.496 s | 2.219 s | 17.2 MB |

These models are tiny, so the numbers show that a full training run costs well under a second and
adds only a megabyte or two of memory. They are not a speed comparison with PyTorch. CPU time above
wall time means worker threads were involved.
