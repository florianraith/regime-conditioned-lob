import pytest

from lobgen.common import config_sample6m as cfg

days = cfg.available_days()
pytestmark = pytest.mark.skipif(not days, reason="raw data not found")


def test_usable_days():
    assert len(days) == 121
    assert days == cfg.available_days("vstoxx")


def test_split_a_counts():
    s = cfg.split_a_days(days)
    counts = {k: len(v) for k, v in s.items()}
    assert counts == {"train_a": 60, "stress": 14, "embargo": 4, "train_b": 19, "val": 10, "test": 14, "train": 79}


def test_split_a_disjoint_chronological_partition():
    s = cfg.split_a_days(days)
    blocks = [s[k] for k in ("train_a", "stress", "embargo", "train_b", "val", "test")]
    for b in blocks:
        assert b == sorted(b)
    for a, b in zip(blocks, blocks[1:]):
        assert a[-1] < b[0]
    flattened = [d for b in blocks for d in b]
    assert flattened == days
    assert s["train"] == sorted(s["train"])
    assert set(s["train"]).isdisjoint(s["stress"] + s["embargo"] + s["val"] + s["test"])


@pytest.mark.parametrize("fold,train,test", [(0, 37, 18), (1, 56, 19), (2, 76, 20), (3, 97, 18)])
def test_split_b_counts(fold, train, test):
    f = cfg.split_b_days(fold, days)
    assert len(f["train"]) == train
    assert len(f["val"]) == 5
    assert len(f["test"]) == test
    assert f["train"] == sorted(f["train"])
    assert f["val"] == sorted(f["val"])
    assert f["test"] == sorted(f["test"])
    assert f["train"][-1] < f["val"][0] <= f["val"][-1] < f["test"][0]


def test_split_b_expanding_and_first_day_embargoed():
    folds = [cfg.split_b_days(i, days) for i in range(len(cfg.SPLIT_B))]
    for prev, cur in zip(folds, folds[1:]):
        assert cur["train"][: len(prev["train"])] == prev["train"]
        assert len(cur["train"]) > len(prev["train"])

    for f in folds:
        test_month = (f["test"][0].year, f["test"][0].month)
        month_days = [d for d in days if (d.year, d.month) == test_month]
        between = [d for d in days if f["val"][-1] < d < f["test"][0]]
        assert between == [month_days[0]], f"first trading day of {test_month} must be embargoed"


def test_split_c_counts():
    assert [len(s.days(days)) for s in cfg.SPLIT_C.values()] == [16, 1, 2, 1]


def test_resolution_and_split_helpers():
    assert cfg.step_s("0p5s") == 0.5
    assert cfg.step_s("1s") == 1.0
    assert cfg.step_s("2s") == 2.0
    assert cfg.block_steps("0p5s") == 128
    assert cfg.block_steps("1s") == 64
    assert cfg.block_steps("2s") == 32
    assert cfg.split_days("A", days) == cfg.split_a_days(days)
    assert cfg.split_days("b2", days) == cfg.split_b_days(2, days)
    with pytest.raises(ValueError):
        cfg.split_days("Z", days)
