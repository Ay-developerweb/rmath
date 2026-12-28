"""Optimizers (SGD options, Adam weight decay, AdamW), LR schedulers and gradient clipping."""
import math

import numpy as np
import pytest

from rmath.array import (
    SGD,
    Adam,
    AdamW,
    Array,
    CosineAnnealingLR,
    ExponentialLR,
    StepLR,
    Tensor,
    clip_grad_norm_,
    clip_grad_value_,
)


def make(values, grad):
    t = Tensor(list(values), requires_grad=True)
    t.grad = Array(list(grad))
    return t


def value(t):
    return np.asarray(t.to_numpy(), dtype=np.float64)


def test_sgd_plain_step():
    t = make([1.0, 2.0], [0.5, -1.0])
    SGD([t], lr=0.1).step()
    np.testing.assert_allclose(value(t), [1.0 - 0.05, 2.0 + 0.1])


def test_sgd_momentum_two_steps():
    t = make([1.0, 2.0], [0.5, -1.0])
    opt = SGD([t], lr=0.1, momentum=0.9)
    p = np.array([1.0, 2.0]); g = np.array([0.5, -1.0]); buf = np.zeros(2)
    for _ in range(2):
        buf = 0.9 * buf + g
        p = p - 0.1 * buf
        opt.step()
    np.testing.assert_allclose(value(t), p, rtol=1e-12)


def test_sgd_nesterov_and_weight_decay():
    t = make([1.0, -2.0], [0.3, 0.4])
    opt = SGD([t], lr=0.05, momentum=0.9, weight_decay=0.1, nesterov=True)
    p = np.array([1.0, -2.0]); g0 = np.array([0.3, 0.4]); buf = np.zeros(2)
    for _ in range(3):
        g = g0 + 0.1 * p
        buf = 0.9 * buf + g
        p = p - 0.05 * (g + 0.9 * buf)
        opt.step()
    np.testing.assert_allclose(value(t), p, rtol=1e-12)


def test_sgd_weight_decay_without_momentum():
    t = make([2.0], [1.0])
    SGD([t], lr=0.1, weight_decay=0.5).step()
    np.testing.assert_allclose(value(t), [2.0 - 0.1 * (1.0 + 0.5 * 2.0)])


def test_nesterov_requires_momentum():
    t = make([1.0], [1.0])
    with pytest.raises(ValueError):
        SGD([t], lr=0.1, nesterov=True)


def _adam_reference(p, g0, lr, b1, b2, eps, wd, decoupled, steps):
    p = p.astype(np.float64).copy(); m = np.zeros_like(p); v = np.zeros_like(p)
    for t in range(1, steps + 1):
        g = g0
        if decoupled:
            p = p * (1.0 - lr * wd)
        else:
            g = g0 + wd * p
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        m_hat = m / (1 - b1 ** t)
        v_hat = v / (1 - b2 ** t)
        p = p - lr * m_hat / (np.sqrt(v_hat) + eps)
    return p


@pytest.mark.parametrize("cls, wd, decoupled", [(Adam, 0.0, False), (Adam, 0.1, False), (AdamW, 0.1, True)])
def test_adam_family_matches_reference(cls, wd, decoupled):
    t = make([1.0, -2.0, 0.5], [0.3, -0.4, 0.1])
    opt = cls([t], lr=0.01, weight_decay=wd)
    for _ in range(4):
        opt.step()
    expected = _adam_reference(np.array([1.0, -2.0, 0.5]), np.array([0.3, -0.4, 0.1]),
                               0.01, 0.9, 0.999, 1e-8, wd, decoupled, 4)
    np.testing.assert_allclose(value(t), expected, rtol=1e-10)


def test_adamw_default_weight_decay_and_betas_argument():
    t = make([1.0], [0.2])
    opt = AdamW([t], betas=(0.8, 0.9))
    assert opt.weight_decay == 0.01
    opt.step()
    expected = _adam_reference(np.array([1.0]), np.array([0.2]), 0.001, 0.8, 0.9, 1e-8, 0.01, True, 1)
    np.testing.assert_allclose(value(t), expected, rtol=1e-10)


@pytest.mark.parametrize("make_opt", [
    lambda t: SGD([t], lr=0.1),
    lambda t: Adam([t], lr=0.1),
    lambda t: AdamW([t], lr=0.1),
])
def test_lr_can_be_read_and_assigned(make_opt):
    opt = make_opt(make([1.0], [1.0]))
    assert opt.lr == 0.1
    opt.lr = 0.02
    assert opt.lr == 0.02


def test_optimizer_keeps_float32_parameters_float32():
    t = make([1.0, 2.0], [0.5, 0.5]).to_f32()
    t.grad = Array([0.5, 0.5]).to_f32()
    SGD([t], lr=0.1, momentum=0.9, weight_decay=0.01).step()
    out = np.asarray(t.to_numpy())
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [1.0 - 0.1 * (0.5 + 0.01), 2.0 - 0.1 * (0.5 + 0.02)], rtol=1e-6)


def test_clip_grad_norm_scales_and_returns_total_norm():
    a = make([0.0, 0.0], [3.0, 0.0])
    b = make([0.0], [4.0])
    total = clip_grad_norm_([a, b], max_norm=1.0)
    assert total == pytest.approx(5.0)
    coef = 1.0 / (5.0 + 1e-6)
    np.testing.assert_allclose(np.asarray(a.grad.to_numpy()), [3.0 * coef, 0.0], rtol=1e-12)
    np.testing.assert_allclose(np.asarray(b.grad.to_numpy()), [4.0 * coef], rtol=1e-12)


def test_clip_grad_norm_leaves_small_gradients_alone():
    a = make([0.0, 0.0], [0.3, 0.4])
    assert clip_grad_norm_([a], max_norm=10.0) == pytest.approx(0.5)
    np.testing.assert_array_equal(np.asarray(a.grad.to_numpy()), [0.3, 0.4])


def test_clip_grad_norm_infinity_norm_and_missing_grads():
    a = make([0.0, 0.0], [-3.0, 2.0])
    no_grad = Tensor([1.0], requires_grad=True)
    assert clip_grad_norm_([a, no_grad], max_norm=1.0, norm_type=float("inf")) == pytest.approx(3.0)
    assert no_grad.grad is None


def test_clip_grad_value_clamps():
    a = make([0.0, 0.0, 0.0], [-3.0, 0.5, 2.0])
    clip_grad_value_([a], 1.0)
    np.testing.assert_array_equal(np.asarray(a.grad.to_numpy()), [-1.0, 0.5, 1.0])


def test_step_lr_schedule():
    opt = SGD([make([1.0], [1.0])], lr=1.0)
    sched = StepLR(opt, step_size=2, gamma=0.1)
    seen = []
    for _ in range(5):
        sched.step()
        seen.append(opt.lr)
    np.testing.assert_allclose(seen, [1.0, 0.1, 0.1, 0.01, 0.01], rtol=1e-12)
    assert sched.get_last_lr() == [opt.lr]
    assert sched.last_epoch == 5


def test_exponential_lr_schedule():
    opt = Adam([make([1.0], [1.0])], lr=0.5)
    sched = ExponentialLR(opt, gamma=0.5)
    for _ in range(3):
        sched.step()
    assert opt.lr == pytest.approx(0.5 * 0.5 ** 3)


def test_cosine_annealing_schedule():
    opt = AdamW([make([1.0], [1.0])], lr=1.0)
    sched = CosineAnnealingLR(opt, t_max=10, eta_min=0.1)
    for epoch in range(1, 11):
        sched.step()
        expected = 0.1 + (1.0 - 0.1) * (1 + math.cos(math.pi * epoch / 10)) / 2
        assert opt.lr == pytest.approx(expected)
    assert opt.lr == pytest.approx(0.1)


def test_scheduler_changes_the_step_size_actually_used():
    t = make([1.0], [1.0])
    opt = SGD([t], lr=1.0)
    sched = StepLR(opt, step_size=1, gamma=0.5)
    opt.step()          # lr 1.0
    sched.step()        # lr 0.5
    opt.step()
    np.testing.assert_allclose(value(t), [1.0 - 1.0 - 0.5])


@pytest.mark.parametrize("bad", [
    lambda o: StepLR(o, step_size=0),
    lambda o: CosineAnnealingLR(o, t_max=0),
])
def test_scheduler_argument_validation(bad):
    with pytest.raises(ValueError):
        bad(SGD([make([1.0], [1.0])], lr=0.1))
