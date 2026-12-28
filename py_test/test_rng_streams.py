import rmath as rm
from rmath.array import Array, manual_seed


def draws():
    values = [
        Array.randn(1, 8).to_flat_list(),
        Array.randn(1, 8).to_flat_list(),
        rm.stats.Normal(0, 1).sample(8).to_list(),
        rm.stats.Normal(0, 1).sample(8).to_list(),
        Array.ones(1, 64).dropout(0.5).to_flat_list(),
        Array.ones(1, 64).dropout(0.5).to_flat_list(),
    ]
    return values


def test_manual_seed_gives_a_reproducible_sequence_of_different_draws():
    manual_seed(0)
    first = draws()
    manual_seed(0)
    assert draws() == first
    for a, b in zip(first[::2], first[1::2]):
        assert a != b


def test_neighbouring_seeds_give_independent_streams():
    one = rm.vector.rand(200_000, seed=1).to_list()
    two = rm.vector.rand(200_000, seed=2).to_list()
    assert one[65_536:] != two[:-65_536]
    assert len(set(one) & set(two)) == 0
