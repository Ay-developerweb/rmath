import pytest
import numpy as np
from rmath.array import Array
from rmath.vector import Vector
import rmath.array as ra

def test_array_creation():
    data = [[1.0, 2.0], [3.0, 4.0]]
    arr = Array(data)
    assert arr.to_list() == data
    # `shape` is a property (list) on Array, not a method
    assert list(arr.shape) == [2, 2]

def test_array_factory_methods():
    z = Array.zeros(3, 3)
    assert z.to_list() == [[0.0, 0.0, 0.0]] * 3
    
    o = Array.ones(2, 4)
    assert o.to_list() == [[1.0] * 4] * 2
    
    e = Array.eye(3)
    assert e.to_list() == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

def test_array_matmul():
    m1 = Array([[1.0, 2.0], [3.0, 4.0]])
    m2 = Array([[5.0, 6.0], [7.0, 8.0]])
    res = m1 @ m2
    # Expected: [[19.0, 22.0], [43.0, 50.0]]
    assert res.to_list() == [[19.0, 22.0], [43.0, 50.0]]

def test_array_broadcasting():
    m = Array([[1.0, 2.0], [3.0, 4.0]])
    v = Vector([10.0, 20.0])
    res = m + v
    assert res.to_list() == [[11.0, 22.0], [13.0, 24.0]]
    
    # Scalar broadcasting
    res_s = m + 100.0
    assert res_s.to_list() == [[101.0, 102.0], [103.0, 104.0]]
    
    # Reflected scalar
    res_rs = 100.0 + m
    assert res_rs.to_list() == [[101.0, 102.0], [103.0, 104.0]]

def test_array_linear_algebra():
    m = Array([[1.0, 2.0], [3.0, 4.0]])
    det = m.det()
    # det = 1*4 - 2*3 = -2
    assert det == pytest.approx(-2.0)
    
    inv = m.inv()
    ident = m @ inv
    # check if identity matrix (approx)
    for i, row in enumerate(ident.to_list()):
        for j, val in enumerate(row):
            if i == j: assert val == pytest.approx(1.0)
            else: assert val == pytest.approx(0.0)

def test_transpose_reverses_all_axes_like_numpy():
    import numpy as np
    x = np.arange(24.0).reshape(2, 3, 4)
    a = Array.from_numpy(x)
    for got in (a.transpose(), a.t(), a.T):
        assert got.shape == (4, 3, 2)
        assert np.array_equal(got.to_numpy(), x.transpose())
    import rmath.linalg as la
    assert np.array_equal(la.transpose(a).to_numpy(), x.transpose())
    # 2-D and 1-D unchanged
    m = np.arange(6.0).reshape(2, 3)
    assert np.array_equal(Array.from_numpy(m).transpose().to_numpy(), m.T)
    v = np.arange(3.0)
    assert np.array_equal(Array.from_numpy(v).transpose().to_numpy(), v)


def test_swapaxes_and_mT():
    import numpy as np
    x = np.arange(120.0).reshape(2, 3, 4, 5)
    a = Array.from_numpy(x)
    assert np.array_equal(a.mT.to_numpy(), np.swapaxes(x, -1, -2))
    assert np.array_equal(a.swapaxes(-1, -2).to_numpy(), np.swapaxes(x, -1, -2))
    assert np.array_equal(a.swapaxes(0, 2).to_numpy(), np.swapaxes(x, 0, 2))
    assert np.array_equal(a.swapaxes(1, 1).to_numpy(), x)
    with pytest.raises(ValueError):
        a.swapaxes(0, 4)
    with pytest.raises(ValueError):
        a.swapaxes(-5, 0)
    # batched matmul with mT matches numpy
    q = np.random.default_rng(0).standard_normal((3, 4, 5))
    k = np.random.default_rng(1).standard_normal((3, 4, 5))
    got = Array.from_numpy(q).matmul(Array.from_numpy(k).mT).to_numpy()
    assert np.allclose(got, q @ k.transpose(0, 2, 1))


def test_array_tools():
    m = Array([[1.0, 2.0], [3.0, 4.0]])
    assert m.transpose().to_list() == [[1.0, 3.0], [2.0, 4.0]]
    
    # Sum axis=0 (across rows -> cols); sum(axis) returns a Vector
    assert m.sum(axis=0).tolist() == pytest.approx([4.0, 6.0])
    # Sum axis=1 (across columns -> rows)
    assert m.sum(axis=1).tolist() == pytest.approx([3.0, 7.0])
    # Sum axis=None (total)
    assert m.sum() == pytest.approx(10.0)

def test_array_from_numpy():
    data = np.random.rand(10, 10)
    ra_arr = Array.from_numpy(data)
    # `shape` is a property (list) on Array, not a method
    assert list(ra_arr.shape) == [10] * 2
    assert ra_arr.to_list()[0][0] == pytest.approx(data[0, 0])

def test_array_sigmoid():
    m = Array([[0.0, 1.0], [-1.0, 100.0]])
    res = m.sigmoid()
    assert res.to_list()[0][0] == pytest.approx(0.5)
    assert res.to_list()[0][1] == pytest.approx(1.0 / (1.0 + np.exp(-1.0)))
    assert res.to_list()[1][1] == pytest.approx(1.0) # approx


def test_array_dtype_error_messages():
    # constructor must NOT advertise 'bool' (it can only return Array)
    with pytest.raises(ValueError, match="use ArrayBool"):
        Array([1.5], dtype="bool")
    with pytest.raises(ValueError, match=r"Supported dtypes: 'float32', 'float64'"):
        Array([1.5], dtype="int32")
    # astype CAN do bool, so its message lists it
    with pytest.raises(ValueError, match=r"Supported dtypes: 'bool', 'float32', 'float64'"):
        Array([1.5]).astype("int32")


def test_array_repr_2d_and_empty():
    a = Array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert repr(a) == "Array([\n       [1.0, 2.0, 3.0],\n       [4.0, 5.0, 6.0]], dtype=float64)"
    f32 = a.astype("float32")
    assert repr(f32) == "Array([\n       [1.0, 2.0, 3.0],\n       [4.0, 5.0, 6.0]], dtype=float32)"
    assert repr(Array([])) == "Array([], dtype=float64)"
    assert repr(Array([1.0, 2.0])) == "Array([1.0, 2.0], dtype=float64)"


def test_norm_frobenius_f32_direct_path():
    import numpy as np
    import rmath.array as ra
    a64 = np.array([[1.0, 2.0], [3.0, 4.0]])
    r64 = ra.Array(a64).norm_frobenius()
    assert r64 == pytest.approx(np.linalg.norm(a64, "fro"), rel=1e-12)
    a32 = a64.astype(np.float32)
    r32 = ra.Array(a32).norm_frobenius()
    assert r32 == pytest.approx(np.linalg.norm(a64, "fro"), rel=1e-6)
    # big enough to hit the rayon branch (>= 65536 elements)
    big32 = np.random.default_rng(0).standard_normal((300, 300)).astype(np.float32)
    rb = ra.Array(big32).norm_frobenius()
    ref = float(np.linalg.norm(big32.astype(np.float64), "fro"))
    assert rb == pytest.approx(ref, rel=1e-4)
    # norm() shares the kernel and must agree
    assert ra.Array(big32).norm() == pytest.approx(rb, rel=1e-6)


def test_tensor_linalg_no_copy_still_correct():
    import numpy as np
    from rmath import Tensor
    from rmath.vector import Vector
    A = np.array([[4.0, 7.0], [2.0, 6.0]])
    t = Tensor(A)
    inv = np.array(t.inv().tolist())
    assert np.allclose(inv, np.linalg.inv(A))
    b = np.array([1.0, 2.0])
    # Vector rhs -> 1-D result (numpy-style shape)
    x = np.array(t.solve(Vector([1.0, 2.0])).tolist())
    assert np.allclose(A @ x, b)
    # Array/Tensor rhs -> column (n, 1) result; same solution values
    xc = np.array(t.solve(Tensor(b)).tolist()).ravel()
    assert np.allclose(A @ xc, b)
    sign, logabs = t.slogdet()
    np_sign, np_logabs = np.linalg.slogdet(A)
    assert sign == pytest.approx(np_sign)
    assert logabs == pytest.approx(np_logabs)
    assert t.norm_frobenius() == pytest.approx(np.linalg.norm(A, "fro"), rel=1e-12)


# -- 0.2.0 batch: Tensor quirk fixes -------------------------------------

def test_tensor_reduction_axis_keywords_and_keepdims():
    from rmath import Tensor
    t = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    # positional, numpy-style axis=, torch-style dim= all give the same result
    for got in (t.sum(0), t.sum(axis=0), t.sum(dim=0)):
        assert got.to_flat_list() == pytest.approx([5.0, 7.0, 9.0])
    assert t.sum().to_flat_list() == [21.0]
    kd = t.sum(axis=0, keepdims=True)
    assert list(kd.shape) == [1, 3]
    assert kd.to_flat_list() == pytest.approx([5.0, 7.0, 9.0])
    # axis= and dim= disagreeing is an error
    with pytest.raises(ValueError):
        t.sum(axis=0, dim=1)
    # std/var accept the same keywords and match std_dev/variance
    assert t.std(axis=0).to_flat_list() == pytest.approx(t.std_dev(0).to_flat_list())
    assert t.var(dim=1).to_flat_list() == pytest.approx(t.variance(1).to_flat_list())


def test_tensor_softmax_axis_backward_guard_len_pow():
    from rmath import Tensor
    t = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    # default softmax = last axis: rows sum to 1
    row = t.softmax().to_flat_list()
    assert sum(row[0:3]) == pytest.approx(1.0)
    assert sum(row[3:6]) == pytest.approx(1.0)
    # axis=0: columns sum to 1
    col = t.softmax(0).to_flat_list()
    for j in range(3):
        assert col[j] + col[j + 3] == pytest.approx(1.0)
    # pow matches **
    assert t.pow(2).to_flat_list() == pytest.approx([1.0, 4.0, 9.0, 16.0, 25.0, 36.0])
    assert len(t) == 2
    assert list(t.T.shape) == [3, 2]
    # backward on a non-scalar output now raises (torch rule)
    t.requires_grad_(True)
    with pytest.raises(ValueError):
        t.backward()


def test_tensor_torch_defaults_and_tuple_ctor():
    from rmath import Tensor
    from rmath.array import Array
    # torch defaults
    assert Tensor([-1.0]).leaky_relu().to_flat_list() == [-0.01]
    vals, idx = Tensor([5.0, 1.0, 9.0, 3.0]).topk(2)
    assert sorted(idx) == [0, 2]          # largest=True default
    vals, idx = Tensor([5.0, 1.0, 9.0, 3.0]).topk(2, largest=False)
    assert sorted(idx) == [1, 3]
    # bare requires_grad_() defaults to True
    u = Tensor([1.0])
    u.requires_grad_()
    assert u.requires_grad is True
    # tuple constructor works like a list
    assert Tensor((1.0, 2.0)).to_flat_list() == [1.0, 2.0]
    assert Array((1.0, 2.0)).to_flat_list() == [1.0, 2.0]
    # unknown attributes report the Tensor, not the inner Array
    t = Tensor([1.0])
    with pytest.raises(AttributeError, match="Tensor"):
        t.no_such_thing


# -- 0.2.0 batch: cross-class method aliases -----------------------------

def test_cross_class_method_aliases():
    from rmath.array import Array, Tensor
    from rmath.vector import Vector, Vector32

    v = Vector([1.0, 4.0, 9.0])
    assert v.std() == pytest.approx(v.std_dev())
    assert v.var() == pytest.approx(v.variance())
    assert v.sign().to_list() == v.signum().to_list()
    assert v.reciprocal().to_list() == v.recip().to_list()
    assert v.absolute().to_list() == v.abs().to_list()

    v32 = Vector32([1.0, 4.0, 9.0])
    assert float(v32.std()) == pytest.approx(float(v32.std_dev()))
    assert float(v32.var()) == pytest.approx(float(v32.variance()))
    assert list(v32.sign().to_list()) == list(v32.signum().to_list())
    assert list(v32.reciprocal().to_list()) == list(v32.recip().to_list())
    assert list(v32.absolute().to_list()) == list(v32.abs().to_list())

    a = Array([[1.0, -2.0, 3.0], [-4.0, 5.0, -6.0]])
    assert a.var() == pytest.approx(a.variance())
    assert a.sign().to_flat_list() == a.signum().to_flat_list()
    assert a.reciprocal().to_flat_list() == a.recip().to_flat_list()
    assert a.absolute().to_flat_list() == a.abs().to_flat_list()
    assert list(a.T.shape) == [3, 2]
    assert a.T.tolist() == [[1.0, -4.0], [-2.0, 5.0], [3.0, -6.0]]

    t = Tensor([[1.0, -2.0], [3.0, 0.5]])
    assert t.signum().to_flat_list() == t.sign().to_flat_list()
    assert t.recip().to_flat_list() == t.reciprocal().to_flat_list()
    assert t.absolute().to_flat_list() == t.abs().to_flat_list()
    assert t.var(axis=0).to_flat_list() == pytest.approx(t.variance(0).to_flat_list())
    assert t.std(axis=0).to_flat_list() == pytest.approx(t.std_dev(0).to_flat_list())
    assert t.T.tolist() == [[1.0, 3.0], [-2.0, 0.5]]


# ---------------------------------------------------------------------------
# RNG batch (audit Area 1): manual_seed, Generator, integers/permutation/choice,
# seed= kwargs, deterministic chunk-subseed parallel engine
# ---------------------------------------------------------------------------

def test_rng_seed_reproducibility():
    from rmath.array import randn, rand, uniform, normal, manual_seed, seed as seed_fn

    a = randn(10_000, seed=42).to_flat_list()
    b = randn(10_000, seed=42).to_flat_list()
    assert a == b
    assert a != randn(10_000, seed=43).to_flat_list()

    # global seed: unseeded draws become deterministic after manual_seed
    manual_seed(7)
    x = randn(1000).to_flat_list()
    manual_seed(7)
    assert randn(1000).to_flat_list() == x
    # per-call seed overrides global
    assert randn(1000, seed=99).to_flat_list() != x
    # numpy-style alias: successive draws differ, and reseeding replays them
    seed_fn(7)
    first, second = rand(1000).to_flat_list(), rand(1000).to_flat_list()
    assert first != second
    seed_fn(7)
    assert rand(1000).to_flat_list() == first
    assert rand(1000).to_flat_list() == second
    # uniform/normal accept seed too
    assert uniform(0.0, 1.0, 500, seed=5).to_flat_list() == uniform(0.0, 1.0, 500, seed=5).to_flat_list()
    assert normal(0.0, 1.0, 500, seed=5).to_flat_list() == normal(0.0, 1.0, 500, seed=5).to_flat_list()


def test_rng_generator():
    from rmath.array import Generator

    g = Generator(123)
    d1 = g.randn(10_000).to_flat_list()
    assert Generator(123).randn(10_000).to_flat_list() == d1
    # stream advances: next draw differs
    d3 = g.randn(10_000).to_flat_list()
    assert d3 != d1
    assert g.position == 20_000

    # window consistency: big draw's prefix == small draw from same base
    big = Generator(555).randn(150_000).to_flat_list()
    small = Generator(555).randn(100_000).to_flat_list()
    assert big[:100_000] == small

    # unseeded generator is unpredictable but still self-consistent
    u = Generator()
    assert u.randn(10).to_flat_list() != u.randn(10).to_flat_list()

    # uniform respects bounds; normal roughly hits loc
    gg = Generator(8)
    uvals = gg.uniform(2.0, 3.0, 2000).to_flat_list()
    assert all(2.0 <= x < 3.0 for x in uvals)
    nvals = gg.normal(10.0, 2.0, 20_000).to_flat_list()
    assert abs(sum(nvals) / len(nvals) - 10.0) < 0.2


def test_rng_integers_permutation_choice():
    from rmath.array import integers, randint, permutation, choice

    vals = integers(0, 10, 5000).to_list()
    assert len(vals) == 5000
    assert all(0 <= x < 10 for x in vals)
    assert len(set(vals)) > 1
    assert randint(0, 3, 100, seed=1).to_list() == randint(0, 3, 100, seed=1).to_list()

    p = permutation(100).to_list()
    assert sorted(p) == list(range(100))
    assert permutation(1000, seed=4).to_list() == permutation(1000, seed=4).to_list()

    ch = choice(50, size=10, replace=False).to_list()
    assert len(set(ch)) == 10
    ch2 = choice(50, size=100, replace=True).to_list()
    assert all(0 <= x < 50 for x in ch2)
    assert choice(50, seed=3).to_list() == choice(50, seed=3).to_list()

    with pytest.raises(ValueError):
        integers(5, 5, 10)
    with pytest.raises(ValueError):
        choice(5, size=10, replace=False)


def test_rng_vector_side():
    from rmath.vector import rand, randn, rand_seeded, randn_seeded, manual_seed, Vector32, Vector

    assert rand(1000, seed=3).to_list() == rand(1000, seed=3).to_list()
    assert randn(1000, seed=3).to_list() == randn(1000, seed=3).to_list()
    # legacy names keep working AND now match the new kwarg path exactly
    assert rand_seeded(100, 9).to_list() == rand(100, seed=9).to_list()
    assert randn_seeded(100, 9).to_list() == randn(100, seed=9).to_list()

    assert Vector.random(500, seed=2).to_list() == Vector.random(500, seed=2).to_list()
    assert Vector32.random(500, seed=2).to_list() == Vector32.random(500, seed=2).to_list()
    assert Vector32.randn(500, seed=2).to_list() == Vector32.randn(500, seed=2).to_list()

    manual_seed(11)
    x = randn(200).to_list()
    manual_seed(11)
    assert randn(200).to_list() == x


def test_rng_tensor_seed():
    from rmath.array import Tensor

    t1 = Tensor.randn(100, seed=4).to_flat_list()
    t2 = Tensor.randn(100, seed=4).to_flat_list()
    assert t1 == t2
    assert t1 != Tensor.randn(100, seed=5).to_flat_list()


# ---------------------------------------------------------------------------
# Loss batch (audit Area 2): reduction=, BCEWithLogits, nll_loss, kl_div,
# soft-target CE, ignore_index, class weights, torch aliases, module exposure
# ---------------------------------------------------------------------------

def test_loss_reduction_modes():
    import rmath.array as ra
    a = ra.Array([[1.0, 2.0], [3.0, 4.0]])
    z = ra.Array([[0.0, 0.0], [0.0, 0.0]])
    # mse: mean 7.5, sum 30, none per-element
    assert a.mse_loss(z) == pytest.approx(7.5)
    assert a.mse_loss(z, reduction="sum") == pytest.approx(30.0)
    none = a.mse_loss(z, reduction="none")
    assert none.to_flat_list() == pytest.approx([1.0, 4.0, 9.0, 16.0])
    # mae + torch alias
    assert a.mae_loss(z) == pytest.approx(2.5)
    assert a.mae_loss(z, reduction="sum") == pytest.approx(10.0)
    assert a.l1_loss(z) == pytest.approx(2.5)
    # huber delta=1: errors 1,2,3,4 -> 0.5,1.5,2.5,3.5 -> mean 2.0
    assert a.huber_loss(z, 1.0) == pytest.approx(2.0)
    assert a.smooth_l1_loss(z) == pytest.approx(2.0)
    # target broadcasting: [1,2] row applies to both rows
    t2 = ra.Array([[1.0, 2.0]])
    assert a.mse_loss(t2) == pytest.approx(2.0)
    # bad reduction string
    with pytest.raises(ValueError):
        a.mse_loss(z, reduction="banana")


def test_loss_bce_and_logits():
    import math
    import rmath.array as ra
    p = [0.25, 0.75, 0.5]
    y = [0.0, 1.0, 1.0]

    def bce(pi, ti):
        pi = min(max(pi, 1e-15), 1 - 1e-15)
        return -(ti * math.log(pi) + (1 - ti) * math.log(1 - pi))

    expect = sum(bce(pi, ti) for pi, ti in zip(p, y)) / 3
    probs = ra.Array(p)
    targets = ra.Array(y)
    assert probs.binary_cross_entropy(targets) == pytest.approx(expect)
    # logits path: sigmoid(logit)=p gives the same value
    logits = ra.Array([math.log(pi / (1 - pi)) for pi in p])
    assert logits.binary_cross_entropy_with_logits(targets) == pytest.approx(expect)
    assert logits.bce_with_logits_loss(targets) == pytest.approx(expect)
    assert logits.binary_cross_entropy_with_logits(targets, reduction="sum") == pytest.approx(expect * 3)
    # saturating logits stay finite and accurate
    extreme = ra.Array([-1000.0, 1000.0, -50.0])
    v = extreme.binary_cross_entropy_with_logits(ra.Array([1.0, 0.0, 1.0]))
    assert math.isfinite(v)
    # mean over 3 elements: (1000 + 1000 + 50) / 3
    assert v == pytest.approx(2050.0 / 3.0, rel=1e-9)


def test_loss_tensor_autograd():
    import math
    from rmath.array import Tensor
    # mse reduction scaling: sum-grad == mean-grad * n
    tgt = Tensor([[0.0, 0.0], [0.0, 0.0]])
    x = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    x.mse_loss(tgt, reduction="sum").backward()
    g_sum = x.grad.to_flat_list()
    x2 = Tensor([[1.0, 2.0], [3.0, 4.0]], requires_grad=True)
    x2.mse_loss(tgt).backward()
    g_mean = x2.grad.to_flat_list()
    assert g_sum == pytest.approx([g * 4 for g in g_mean])

    # bce_logits backward: grad == (sigmoid(x) - y) / n
    logits = [0.5, -1.5, 2.0]
    y = [1.0, 0.0, 1.0]
    xl = Tensor([logits], requires_grad=True)
    xl.binary_cross_entropy_with_logits(Tensor([y])).backward()
    sig = [1 / (1 + math.exp(-v)) for v in logits]
    assert xl.grad.to_flat_list() == pytest.approx([(s - t) / 3 for s, t in zip(sig, y)])

    # nll backward lands -1/n at the label columns
    lp = Tensor([[math.log(0.5), math.log(0.3), math.log(0.2)],
                 [math.log(0.1), math.log(0.7), math.log(0.2)]], requires_grad=True)
    loss = lp.nll_loss([0, 1])
    assert loss.to_flat_list()[0] == pytest.approx(-(math.log(0.5) + math.log(0.7)) / 2)
    loss.backward()
    assert lp.grad.to_flat_list() == pytest.approx([-0.5, 0.0, 0.0, 0.0, -0.5, 0.0])

    # none-reduction losses stay differentiable through later reductions
    x3 = Tensor([[1.0, 2.0]], requires_grad=True)
    per_elem = x3.mse_loss(Tensor([[0.0, 0.0]]), reduction="none")
    per_elem.sum().backward()
    assert x3.grad.to_flat_list() == pytest.approx([2.0, 4.0])


def test_loss_ce_extras():
    import math
    from rmath.array import Tensor
    import rmath.array as ra
    logits = Tensor([[2.0, 1.0, 0.1]], requires_grad=True)
    # soft-target CE equals label CE for one-hot targets
    hard = logits.cross_entropy_loss([0])
    soft = logits.cross_entropy_loss(ra.Array([[1.0, 0.0, 0.0]]))
    assert soft.to_flat_list() == pytest.approx(hard.to_flat_list())
    # ignore_index: mean over valid rows only
    logits2 = Tensor([[2.0, 1.0, 0.1], [0.5, 2.5, 0.3]])
    row0 = Tensor([[2.0, 1.0, 0.1]]).cross_entropy_loss([0]).to_flat_list()[0]
    row1 = Tensor([[0.5, 2.5, 0.3]]).cross_entropy_loss([1]).to_flat_list()[0]
    full = logits2.cross_entropy_loss([0, 1])
    ign = logits2.cross_entropy_loss([0, -100], ignore_index=-100)
    assert full.to_flat_list()[0] == pytest.approx((row0 + row1) / 2)
    assert ign.to_flat_list()[0] == pytest.approx(row0)
    # class weights: weighted mean divides by sum of weights
    w = logits2.cross_entropy_loss([0, 1], weight=[2.0, 1.0, 1.0])
    assert w.to_flat_list()[0] == pytest.approx((2 * row0 + row1) / 3)
    # reduction="none" gives per-row losses
    per_row = logits2.cross_entropy_loss([0, 1], reduction="none")
    assert per_row.to_flat_list() == pytest.approx([row0, row1])
    # array-side CE is logits-based now (matches Tensor and torch)
    arr = ra.Array([[-0.1, -2.3, -4.5]])
    expect = math.log(math.exp(-0.1) + math.exp(-2.3) + math.exp(-4.5)) + 0.1
    assert arr.cross_entropy_loss([0]) == pytest.approx(expect)


def test_cross_entropy_accepts_native_label_and_soft_target_containers():
    import numpy as np
    import rmath as rm
    import rmath.nn as nn
    from rmath.array import Tensor

    logits_values = [[0.9, 0.1], [0.1, 0.8], [0.2, 0.7]]
    labels = [1, 1, 0]
    array_logits = rm.Array(logits_values)
    tensor_logits = Tensor(logits_values)
    expected_labels = array_logits.cross_entropy_loss(labels)

    label_targets = [
        rm.Array([1.0, 1.0, 0.0]),
        rm.Array([[1.0], [1.0], [0.0]]),
        Tensor([1.0, 1.0, 0.0]),
        Tensor([[1.0], [1.0], [0.0]]),
        np.asarray(labels, dtype=np.int64),
    ]
    for target in label_targets:
        assert array_logits.cross_entropy_loss(target) == pytest.approx(expected_labels)
        assert nn.cross_entropy_loss(array_logits, target) == pytest.approx(expected_labels)
        assert tensor_logits.cross_entropy_loss(target).to_flat_list() == pytest.approx(
            [expected_labels]
        )
        assert nn.cross_entropy_loss(tensor_logits, target).to_flat_list() == pytest.approx(
            [expected_labels]
        )

    soft_values = [[0.0, 1.0], [0.0, 1.0], [1.0, 0.0]]
    expected_soft = array_logits.cross_entropy_loss(soft_values)
    soft_targets = [
        soft_values,
        rm.Array(soft_values),
        Tensor(soft_values),
        np.asarray(soft_values, dtype=np.float64),
    ]
    for target in soft_targets:
        assert array_logits.cross_entropy_loss(target) == pytest.approx(expected_soft)
        assert nn.cross_entropy_loss(array_logits, target) == pytest.approx(expected_soft)
        assert tensor_logits.cross_entropy_loss(target).to_flat_list() == pytest.approx(
            [expected_soft]
        )
        assert nn.cross_entropy_loss(tensor_logits, target).to_flat_list() == pytest.approx(
            [expected_soft]
        )

    with pytest.raises(ValueError, match="finite integer values"):
        array_logits.cross_entropy_loss([1.5, 1.0, 0.0])


def test_cross_entropy_prefers_exact_soft_target_shape_for_single_class_logits():
    import rmath as rm
    from rmath.array import Tensor

    logits = rm.Array([[2.0], [3.0]])
    soft_targets = [[1.0], [1.0]]
    expected = logits.cross_entropy_loss(soft_targets)

    assert logits.cross_entropy_loss(rm.Array(soft_targets)) == pytest.approx(expected)
    assert logits.cross_entropy_loss(Tensor(soft_targets)) == pytest.approx(expected)

    # One-dimensional targets retain the class-label interpretation.
    assert logits.cross_entropy_loss([0, 0]) == pytest.approx(0.0)


def test_soft_cross_entropy_propagates_gradients_to_target_tensor():
    from rmath.array import Tensor

    logits_values = [[1.0, 2.0], [3.0, 1.0]]
    target_values = [[0.25, 0.75], [0.8, 0.2]]

    # Mean reduction scales each row's target gradient by 1 / batch size.
    logits = Tensor(logits_values, requires_grad=True)
    target = Tensor(target_values, requires_grad=True)
    logits.cross_entropy_loss(target).backward()

    expected_mean_grad = []
    for row in logits_values:
        maximum = max(row)
        log_sum_exp = maximum + __import__("math").log(
            sum(__import__("math").exp(value - maximum) for value in row)
        )
        expected_mean_grad.extend([(log_sum_exp - value) / len(logits_values) for value in row])
    assert target.grad.to_flat_list() == pytest.approx(expected_mean_grad)

    # A per-row loss followed by sum must use each row's upstream gradient.
    logits_none = Tensor(logits_values, requires_grad=True)
    target_none = Tensor(target_values, requires_grad=True)
    logits_none.cross_entropy_loss(target_none, reduction="none").sum().backward()

    expected_sum_grad = []
    for row in logits_values:
        maximum = max(row)
        log_sum_exp = maximum + __import__("math").log(
            sum(__import__("math").exp(value - maximum) for value in row)
        )
        expected_sum_grad.extend([(log_sum_exp - value) for value in row])
    assert target_none.grad.to_flat_list() == pytest.approx(expected_sum_grad)


def test_loss_kl_div():
    import math
    import rmath.array as ra
    from rmath.array import Tensor
    q = [0.4, 0.35, 0.25]
    p = [0.3, 0.4, 0.3]
    log_q = ra.Array([[math.log(v) for v in q]])
    probs = ra.Array([p])
    expect = sum(pi * (math.log(pi) - math.log(qi)) for pi, qi in zip(p, q))
    assert log_q.kl_div(probs) == pytest.approx(expect)  # batchmean: rows=1
    assert log_q.kl_div(probs, reduction="sum") == pytest.approx(expect)
    assert log_q.kl_div(probs, reduction="none").to_flat_list() == pytest.approx(
        [pi * (math.log(pi) - math.log(qi)) for pi, qi in zip(p, q)])
    # zero-prob entry stays finite (0*log0 == 0 by convention)
    assert math.isfinite(log_q.kl_div(ra.Array([[0.0, 0.5, 0.5]])))
    # Tensor path is differentiable w.r.t. the log-probs input
    lq = Tensor([[math.log(v) for v in q]], requires_grad=True)
    lq.kl_div(probs).backward()
    assert lq.grad.to_flat_list() == pytest.approx([-x for x in p])


def test_loss_module_fns():
    import math
    import rmath.array as ra
    from rmath.array import Tensor
    from rmath import nn
    # Tensor path -> differentiable Tensor
    a = Tensor([[1.0, 2.0]], requires_grad=True)
    t = Tensor([[0.0, 0.0]])
    loss = nn.mse_loss(a, t)
    assert isinstance(loss, Tensor)
    loss.backward()
    assert a.grad.to_flat_list() == pytest.approx([1.0, 2.0])
    # Array path -> float
    aa = ra.Array([[1.0, 2.0]])
    tt = ra.Array([[0.0, 0.0]])
    assert nn.mse_loss(aa, tt) == pytest.approx(2.5)
    assert nn.mae_loss(aa, tt) == pytest.approx(1.5)
    assert nn.l1_loss(aa, tt) == pytest.approx(1.5)
    assert nn.huber_loss(aa, tt) == pytest.approx(1.0)
    assert nn.smooth_l1_loss(aa, tt) == pytest.approx(1.0)
    # nn CE on Tensor logits
    logits = Tensor([[1.0, 2.0, 0.5]])
    ce = nn.cross_entropy_loss(logits, [1])
    sm = math.exp(2.0) / (math.exp(1.0) + math.exp(2.0) + math.exp(0.5))
    assert ce.to_flat_list()[0] == pytest.approx(-math.log(sm))
    # bce family: probability path vs logits path
    lg = ra.Array([0.5])  # as probability
    yy = ra.Array([1.0])
    assert nn.binary_cross_entropy(lg, yy) == pytest.approx(math.log(2.0))
    # logit 0.0 == probability 0.5 -> both paths agree at log(2)
    l0 = ra.Array([0.0])
    assert nn.bce_with_logits_loss(l0, yy) == pytest.approx(math.log(2.0))
    assert nn.binary_cross_entropy_with_logits(l0, yy) == pytest.approx(math.log(2.0))
    # raw 0.5 treated as a LOGIT with target 1: softplus(0.5) - 0.5
    assert nn.bce_with_logits_loss(lg, yy) == pytest.approx(math.log(1 + math.exp(0.5)) - 0.5)


# ─── File I/O: npy / npz / .rmath v2 / mmap / csv ───────────────────────────

def test_npy_roundtrip_and_numpy(tmp_path):
    import numpy as np
    a = ra.Array([[1.5, -2.25, 3.0], [4.0, 5.5, -6.125]])
    p = str(tmp_path / "a.npy")
    a.save_npy(p)

    # numpy reads what we wrote, and sees float64
    got = np.load(p)
    assert got.dtype == np.float64
    assert got.tolist() == a.to_list()

    # numpy -> rmath
    np.save(str(tmp_path / "b.npy"), np.arange(6, dtype=np.float64).reshape(2, 3))
    b = ra.Array.load_npy(str(tmp_path / "b.npy"))
    assert list(b.shape) == [2, 3]
    assert b.to_flat_list() == pytest.approx([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])

    # 1-D and 3-D shapes survive (the trailing-comma header case)
    np.save(str(tmp_path / "c.npy"), np.array([7.0, 8.0, 9.0]))
    c = ra.Array.load_npy(str(tmp_path / "c.npy"))
    assert list(c.shape) == [3]
    assert c.to_flat_list() == pytest.approx([7.0, 8.0, 9.0])
    np.save(str(tmp_path / "d.npy"), np.arange(24.0).reshape(2, 3, 4))
    d = ra.Array.load_npy(str(tmp_path / "d.npy"))
    assert list(d.shape) == [2, 3, 4]
    assert d.to_flat_list() == pytest.approx(np.arange(24.0).tolist())


def test_npy_float32_dtype_roundtrip(tmp_path):
    import numpy as np
    a = ra.Array([[1.5, 2.5]]).to_f32()
    p = str(tmp_path / "f.npy")
    a.save_npy(p)
    # our f32 storage writes '<f4' -> numpy sees float32, no precision loss
    got = np.load(p)
    assert got.dtype == np.float32
    assert got.tolist() == [[1.5, 2.5]]

    # numpy float32 -> rmath loads as f32-backed Array, re-save stays f4
    np.save(str(tmp_path / "g.npy"), np.array([[1.5, 2.5]], dtype=np.float32))
    g = ra.Array.load_npy(str(tmp_path / "g.npy"))
    assert g.dtype == "float32"
    g.save_npy(str(tmp_path / "h.npy"))
    assert np.load(str(tmp_path / "h.npy")).dtype == np.float32


def test_npy_int_and_bool_kinds(tmp_path):
    import numpy as np
    np.save(str(tmp_path / "i64.npy"), np.array([[1, -2], [3, -4]], dtype=np.int64))
    a = ra.Array.load_npy(str(tmp_path / "i64.npy"))
    assert a.to_flat_list() == pytest.approx([1.0, -2.0, 3.0, -4.0])

    np.save(str(tmp_path / "u8.npy"), np.array([0, 200, 255], dtype=np.uint8))
    b = ra.Array.load_npy(str(tmp_path / "u8.npy"))
    assert b.to_flat_list() == pytest.approx([0.0, 200.0, 255.0])

    np.save(str(tmp_path / "bl.npy"), np.array([True, False, True]))
    c = ra.Array.load_npy(str(tmp_path / "bl.npy"))
    assert c.to_flat_list() == pytest.approx([1.0, 0.0, 1.0])


@pytest.mark.parametrize("dtype", ["float64", "float32", "int64"])
@pytest.mark.parametrize("shape", [(2, 3), (2, 3, 4)])
def test_npy_fortran_order_loads(tmp_path, dtype, shape):
    import numpy as np
    fa = np.asfortranarray(np.arange(np.prod(shape), dtype=dtype).reshape(shape))
    np.save(str(tmp_path / "fort.npy"), fa)
    loaded = ra.Array.load_npy(str(tmp_path / "fort.npy"))
    np.testing.assert_array_equal(np.asarray(loaded.to_numpy()), fa)


def test_npz_roundtrip_both_ways(tmp_path):
    import numpy as np
    # rmath -> numpy
    x = ra.Array([[1.0, 2.0]])
    y = ra.Array([3.0, 4.0, 5.0])
    p = str(tmp_path / "m.npz")
    x.save_npz(p, {"x": x, "y": y})
    with np.load(p) as z:
        assert sorted(z.files) == ["x", "y"]
        assert z["x"].tolist() == [[1.0, 2.0]]
        assert z["y"].tolist() == [3.0, 4.0, 5.0]

    # numpy -> rmath (np.savez writes STORED, which we read)
    np.savez(str(tmp_path / "n.npz"), a=np.arange(4.0), b=np.ones((2, 2)))
    d = ra.Array.load_npz(str(tmp_path / "n.npz"))
    assert sorted(d.keys()) == ["a", "b"]
    assert d["a"].to_flat_list() == pytest.approx([0.0, 1.0, 2.0, 3.0])
    assert d["b"].to_flat_list() == pytest.approx([1.0, 1.0, 1.0, 1.0])

    # np.savez_compressed -> clear, actionable error (no deflate in this build)
    np.savez_compressed(str(tmp_path / "z.npz"), a=np.arange(4.0))
    with pytest.raises(Exception):
        ra.Array.load_npz(str(tmp_path / "z.npz"))


def test_npz_rejects_bad_names_and_values(tmp_path):
    x = ra.Array([1.0])
    with pytest.raises(Exception):
        x.save_npz(str(tmp_path / "bad.npz"), {"../evil": x})
    with pytest.raises(Exception):
        x.save_npz(str(tmp_path / "bad.npz"), {})


def test_rmath_v2_dtype_and_v1_compat(tmp_path):
    import struct
    # f64 -> v1 header, round-trips
    a = ra.Array([[1.0, 2.0], [3.0, 4.0]])
    p = str(tmp_path / "a.rmath")
    a.save(p)
    b = ra.Array.load(p)
    assert list(b.shape) == [2, 2]
    assert b.to_flat_list() == pytest.approx([1.0, 2.0, 3.0, 4.0])

    # f32 -> v2 + dtype byte, dtype survives
    f = ra.Array([[1.5, 2.5]]).to_f32()
    fp = str(tmp_path / "f.rmath")
    f.save(fp)
    g = ra.Array.load(fp)
    assert g.dtype == "float32"
    assert g.to_flat_list() == pytest.approx([1.5, 2.5])

    # hand-built v1 file (magic + ver1 + ndim + shape + f64 payload) still loads
    magic = b"RMTH"
    shape = [2, 3]
    body = magic + bytes([1]) + struct.pack("<H", len(shape))
    for s in shape:
        body += struct.pack("<Q", s)
    vals = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    for v in vals:
        body += struct.pack("<d", v)
    vp = str(tmp_path / "v1.rmath")
    with open(vp, "wb") as fh:
        fh.write(body)
    h = ra.Array.load(vp)
    assert h.dtype == "float64"
    assert list(h.shape) == [2, 3]
    assert h.to_flat_list() == pytest.approx(vals)


def test_mmap_open_on_rmath_and_npy(tmp_path):
    import numpy as np
    from rmath.array import MmapArray
    data = ra.Array(np.arange(12.0).reshape(3, 4).tolist())
    p = str(tmp_path / "mm.rmath")
    data.save(p)
    mm = MmapArray.open(p)
    assert mm.shape == [3, 4]
    assert mm.is_f32 is False
    assert mm.load_all().to_flat_list() == pytest.approx(np.arange(12.0).tolist())
    assert mm.get_row(1) == pytest.approx([4.0, 5.0, 6.0, 7.0])
    assert mm.get_element(2, 3) == pytest.approx(11.0)

    # npy mmap: shape + dtype from the header
    np.save(str(tmp_path / "mm.npy"), np.arange(6, dtype=np.float32).reshape(2, 3))
    mn = MmapArray.open(str(tmp_path / "mm.npy"))
    assert mn.shape == [2, 3]
    assert mn.is_f32 is True
    assert mn.load_all().to_flat_list() == pytest.approx([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])

    # f32 .rmath also maps with is_f32
    fp = str(tmp_path / "mf.rmath")
    ra.Array([[1.0, 2.0]]).to_f32().save(fp)
    mf = MmapArray.open(fp)
    assert mf.is_f32 is True
    assert mf.load_all().to_flat_list() == pytest.approx([1.0, 2.0])

    # unknown format is refused with a hint
    (tmp_path / "q.dat").write_bytes(b"NOTA" * 8)
    with pytest.raises(Exception):
        MmapArray.open(str(tmp_path / "q.dat"))


def test_load_bin_and_save_bin(tmp_path):
    import numpy as np
    a = ra.Array(np.arange(6.0).reshape(2, 3))
    p = str(tmp_path / "raw.bin")
    a.save_bin(p)
    b = ra.Array.load_bin(p, 2, 3)
    assert list(b.shape) == [2, 3]
    assert b.to_flat_list() == pytest.approx([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])

    # f32 raw blob
    fbytes = np.array([[1.5, 2.5], [3.5, 4.5]], dtype=np.float32).tobytes()
    (tmp_path / "raw32.bin").write_bytes(fbytes)
    c = ra.Array.load_bin(str(tmp_path / "raw32.bin"), 2, 2, "float32")
    assert c.to_flat_list() == pytest.approx([1.5, 2.5, 3.5, 4.5])

    # too-short blob -> error, not silent garbage
    (tmp_path / "short.bin").write_bytes(b"\x00" * 8)
    with pytest.raises(Exception):
        ra.Array.load_bin(str(tmp_path / "short.bin"), 4, 4)


def test_csv_nan_and_roundtrip(tmp_path):
    import numpy as np
    (tmp_path / "bad.csv").write_text("1,2\n3,oops\n5,6\n")
    a = ra.Array.load_csv(str(tmp_path / "bad.csv"))
    vals = a.to_flat_list()
    assert vals[:2] == pytest.approx([1.0, 2.0])
    assert np.isnan(vals[3])  # the bad cell
    assert vals[4:] == pytest.approx([5.0, 6.0])

    # save_csv -> np.loadtxt agrees
    src = ra.Array([[1.5, -2.0, 3.25], [0.0, 4.5, 6.0]])
    cp = str(tmp_path / "out.csv")
    src.save_csv(cp)
    back = np.loadtxt(cp, delimiter=",")
    assert back.flatten().tolist() == pytest.approx(src.to_flat_list())

    # header round-trip
    hp = str(tmp_path / "hdr.csv")
    src.save_csv(hp, header=["a", "b", "c"])
    loaded, names = ra.Array.load_csv_with_header(hp)
    assert names == ["a", "b", "c"]
    assert loaded.to_flat_list() == pytest.approx(src.to_flat_list())


def test_lazy_csv_chunks_concat(tmp_path):
    import numpy as np
    rows = 37
    mat = [[float(i), float(i) * 2.0, float(i) - 1.0] for i in range(rows)]
    (tmp_path / "big.csv").write_text(
        "\n".join(",".join(str(v) for v in r) for r in mat) + "\n")
    lazy = ra.LazyArray.open(str(tmp_path / "big.csv"))
    assert lazy.peek() == [rows, 3]
    full = lazy.load().to_flat_list()
    expect = [v for r in mat for v in r]
    assert full == pytest.approx(expect)

    # chunked read (size 10) concatenates to the full load
    it = lazy.chunks(10)
    parts = []
    for ch in it:
        parts.extend(ch.to_flat_list())
    assert parts == pytest.approx(expect)
    assert len(parts) == rows * 3


def test_lazy_rmath_chunks_match_full(tmp_path):
    a = ra.Array([[float(i) for i in range(5)] for _ in range(9)])
    p = str(tmp_path / "l.rmath")
    a.save(p)
    lazy = ra.LazyArray.open(p)
    assert lazy.peek() == [9, 5]
    expect = a.to_flat_list()
    parts = []
    for ch in lazy.chunks(4):
        parts.extend(ch.to_flat_list())
    assert parts == pytest.approx(expect)

def test_linalg_solve_preserves_array_rhs_rank():
    import rmath as rm

    a = Array([[4.0, 1.0], [1.0, 3.0]])

    # A flat Array RHS must produce a flat Array result, just like Vector.
    b_1d = Array([1.0, 2.0])
    x_1d = rm.linalg.solve(a, b_1d)
    assert list(x_1d.shape) == [2]
    assert x_1d.to_list() == pytest.approx([1.0 / 11.0, 7.0 / 11.0])

    # Explicit column and multi-RHS matrices retain their 2-D shapes.
    b_col = Array([[1.0], [2.0]])
    x_col = rm.linalg.solve(a, b_col)
    assert list(x_col.shape) == [2, 1]

    b_multi = Array([[1.0, 2.0], [2.0, 1.0]])
    x_multi = rm.linalg.solve(a, b_multi)
    assert list(x_multi.shape) == [2, 2]

    # Vector overload remains 1-D and numerically agrees with Array overload.
    x_vec = rm.linalg.solve(a, Vector([1.0, 2.0]))
    assert list(x_vec.shape) == [2]
    assert x_vec.to_list() == pytest.approx(x_1d.to_list())
