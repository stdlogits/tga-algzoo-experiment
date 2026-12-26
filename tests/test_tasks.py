import torch

from tga_algzoo.models.tasks import (
    enumerate_discrete,
    get_task,
    sample_batch,
    step_generator,
    task_2nd_argmax,
    task_argmax,
    task_argmedian,
    task_argoutlier,
    task_induction,
    task_longest_cycle,
    task_median,
    task_mode,
)


def test_longest_cycle_known_cases():
    # Format: x[i] = f(i); target is (longest_cycle_len - 1).
    cases = [
        ([0, 1, 2, 3], 0),  # all fixed points -> max cycle 1
        ([1, 0, 2, 3], 1),  # 2-cycle (0<->1) and fixed points -> max cycle 2
        ([1, 2, 3, 0], 3),  # single 4-cycle -> max cycle 4
        ([1, 2, 1, 2], 1),  # 0->1<->2<-3 (tail into 2-cycle) -> max cycle 2
        ([1, 2, 0, 4, 3], 2),  # 3-cycle + 2-cycle -> max cycle 3
    ]
    for seq, expected in cases:
        x = torch.tensor([seq], dtype=torch.long)
        assert task_longest_cycle(x).item() == expected


def test_continuous_tasks_known_cases():
    x = torch.tensor([[1.0, 6.0, 3.0, -2.0, 0.5]])
    assert task_argmax(x).item() == 1
    assert task_2nd_argmax(x).item() == 2
    assert task_argmedian(x).item() == 0  # sorted: -2.0, 0.5, 1.0, 3.0, 6.0 -> idx 0
    assert task_median(x).item() == 1.0
    assert task_argoutlier(x).item() == 1  # mean=1.7, |6.0-1.7|=4.3 > |-2.0-1.7|=3.7

    x_even = torch.tensor([[1.0, 4.0, 2.0, 10.0]])
    assert task_median(x_even).item() == 3.0


def test_enumerate_discrete_complete_and_unique():
    x, y = enumerate_discrete("longest_cycle", seq_len=3)
    assert x.shape == (27, 3)
    assert y.shape == (27,)
    assert torch.unique(x, dim=0).shape[0] == 27


def test_step_generator_determinism():
    x1, y1 = sample_batch("2nd_argmax", 6, 32, generator=step_generator(7, 3))
    x2, y2 = sample_batch("2nd_argmax", 6, 32, generator=step_generator(7, 3))
    x3, _ = sample_batch("2nd_argmax", 6, 32, generator=step_generator(7, 4))
    assert torch.equal(x1, x2)
    assert torch.equal(y1, y2)
    assert not torch.equal(x1, x3)
    assert get_task("longest_cycle").input_type == "discrete"


def test_sequence_tasks_known_cases():
    x = torch.tensor([[2, 0, 2, 1, 2, 0]])
    assert get_task("hist").fn(x).tolist() == [[3, 2, 3, 1, 3, 2]]
    assert get_task("count_prev").fn(x).tolist() == [[0, 0, 1, 0, 2, 1]]
    assert get_task("sort").fn(x).tolist() == [[0, 0, 1, 2, 2, 2]]
    assert get_task("reverse").fn(x).tolist() == [[0, 2, 1, 2, 0, 2]]
    assert task_mode(x, 4).tolist() == [2]
    assert task_mode(torch.tensor([[1, 0, 1, 0]]), 4).tolist() == [0]  # ties go to the smaller value
    # induction: the token after the latest earlier occurrence of x[i], or vocab (4) if none
    assert task_induction(torch.tensor([[1, 3, 1, 2, 1, 0]]), 4).tolist() == [[4, 4, 3, 4, 2, 4]]
    # dyck: 0 opens, 1 closes; 0 = broken, 1 = still open, 2 = balanced
    assert get_task("dyck").fn(torch.tensor([[0, 1, 0, 0, 1, 1]])).tolist() == [[1, 2, 1, 1, 1, 2]]
    assert get_task("dyck").fn(torch.tensor([[1, 0, 0, 1, 1, 0]])).tolist() == [[0, 0, 0, 0, 0, 0]]
    assert get_task("argsort").fn(torch.tensor([[0.5, -1.0, 2.0]])).tolist() == [[1, 0, 2]]


def test_sequence_tasks_sample_in_range():
    for name in ("hist", "count_prev", "sort", "reverse", "mode", "dyck", "induction", "argsort"):
        spec = get_task(name)
        _x, y = sample_batch(name, 6, 256, generator=step_generator(0, 0))
        assert y.shape == ((256, 6) if spec.readout == "all" else (256,))
        assert int(y.min()) >= 0 and int(y.max()) < spec.n_classes(6, spec.vocab)


def test_census_tasks_known_cases():
    t = lambda name, seq: get_task(name).fn(torch.tensor([seq])).tolist()
    assert t("position_of", [2, 0, 2, 5, 1, 0]) == [[1, 4, 0, 6, 6, 3]]       # n (6) when absent
    assert t("nearest_smaller", [0.5, 0.2, 0.9, 0.3, 0.1, 0.4]) == [[6, 6, 1, 1, 6, 4]]
    assert t("hop2", [1, 2, 0, 0, 3]) == [[2, 0, 1, 1, 0]]
    assert get_task("modadd").fn(torch.tensor([[9, 12]]), 17).tolist() == [4]
    assert t("prefix_count", [1, 0, 1, 1, 0]) == [[1, 1, 2, 3, 3]]
    assert t("prefix_parity", [1, 0, 1, 1, 0]) == [[1, 1, 0, 1, 1]]
    assert t("majority", [1, 0, 1, 1, 0]) == [1] and t("majority", [1, 0, 0, 1, 0]) == [0]
    assert t("count_distinct", [2, 0, 2, 1, 2, 0]) == [3]
    assert t("flip_flop", [5, 1, 4, 3, 0, 7, 6]) == [[2, 1, 1, 1, 0, 0, 0]]
    assert t("since_zero", [3, 0, 2, 1, 0, 0, 2]) == [[1, 0, 1, 2, 0, 0, 1]]
    assert t("dyck2", [0, 2, 3, 1, 0, 3]) == [[1, 1, 1, 2, 1, 0]]               # ( [ ] ) ( ]
    assert t("dyck2", [0, 2, 1, 3]) == [[1, 1, 0, 0]]                           # ( [ ) breaks
    assert t("rotate", [2, 5, 1, 3, 0, 4]) == [[1, 3, 0, 4, 2, 5]]
    assert t("hop5", [1, 2, 0, 0, 3]) == [[2, 0, 1, 1, 0]]                      # from 0: 1 2 0 1 2
    assert t("rank", [0.5, -1.0, 2.0, 0.1]) == [[2, 0, 3, 1]]
    assert t("greater_before", [0.5, -1.0, 2.0, 0.1]) == [[0, 1, 0, 2]]
    assert t("inversions", [0.5, -1.0, 2.0, 0.1]) == [3]
    assert t("prev_same", [2, 0, 2, 2, 1, 0]) == [[6, 6, 0, 2, 6, 1]]           # n (6) when none
    assert t("kth_one", [0, 1, 1, 0, 1, 0]) == [[1, 2, 4, 6, 6, 6]]
    assert t("window_argmax", [0.1, 0.5, 0.2, 0.0, -1.0, 0.3]) == [[0, 1, 1, 1, 2, 5]]
    # kv_overwrite / kv_overflow: keys 0..K-1, values K..2K-1, query at end -> latest value ID
    assert get_task("kv_overwrite").fn(torch.tensor([[1, 5, 2, 7, 1, 6, 1]]), 8).tolist() == [2]  # key 1 overwritten 1->2
    assert get_task("kv_overwrite").fn(torch.tensor([[1, 5, 2, 7, 1, 6, 2]]), 8).tolist() == [3]  # key 2 still 3
    # s3_compose: non-Abelian (1*3 = 4 != 3*1 = 5; 3*3 = 0)
    assert t("s3_compose", [1, 3, 3, 1, 1]) == [[1, 4, 1, 2, 0]]
    assert t("s3_compose", [3, 1]) == [[3, 5]]
    # bracket_match: 0=(_A, 1=(_B, 2=[_A, 3=[_B, 4=), 5=] -> payload 0/1 at valid close, else 2
    assert t("bracket_match", [1, 2, 5, 0, 4, 4]) == [[2, 2, 0, 2, 0, 1]]
    assert t("bracket_match", [0, 5, 4]) == [[2, 2, 2]]  # mismatched ] breaks prefix
    # running_max
    assert torch.allclose(
        get_task("running_max").fn(torch.tensor([[0.1, -0.5, 0.8, 0.3, 1.2]])),
        torch.tensor([[0.1, 0.1, 0.8, 0.8, 1.2]]),
    )


def test_new_samplers_in_range():
    for name, n in (("kv_overwrite", 13), ("kv_overflow", 21), ("s3_compose", 8), ("bracket_match", 8), ("running_max", 8)):
        spec = get_task(name)
        x, y = sample_batch(name, n, 256, generator=step_generator(0, 0))
        assert x.shape == (256, n)
        assert y.shape == ((256, n) if spec.readout == "all" else (256,))
        if spec.task_type == "dist":
            assert int(y.min()) >= 0 and int(y.max()) < spec.n_classes(n, spec.vocab)
    # kv_overflow samples distinct keys (10 distinct keys in 10 writes)
    x_ov, _ = sample_batch("kv_overflow", 21, 64, generator=step_generator(0, 0))
    keys = x_ov[:, 0:20:2]
    assert all(len(torch.unique(row)) == 10 for row in keys)
    # bracket_match produces plenty of valid payload retrievals (classes 0 and 1)
    _, y_bm = sample_batch("bracket_match", 8, 512, generator=step_generator(0, 0))
    assert (y_bm == 0).float().mean() > 0.15 and (y_bm == 1).float().mean() > 0.15


def test_dyck2_samples_mostly_balance():
    from tga_algzoo.models.tasks import sample_dyck2

    x = sample_dyck2(4096, 8, step_generator(0, 0))
    assert torch.equal(x, sample_dyck2(4096, 8, step_generator(0, 0)))
    y = get_task("dyck2").fn(x)
    assert x.min() >= 0 and x.max() <= 3
    assert 0.2 < (y[:, -1] == 0).float().mean() < 0.45      # broken by the one replaced token, or not
    assert (y[:, 1::2] == 2).float().mean() > 0.15           # balanced prefixes are common


def test_census_tasks_sample_in_range():
    from tga_algzoo.models.census import entries

    for e in entries():
        cfg = e.config("s")
        spec = get_task(e.task)
        _x, y = sample_batch(e.task, e.n, 256, generator=step_generator(0, 0), input_range=cfg.input_range)
        assert y.shape == ((256, e.n) if spec.readout == "all" else (256,))
        if spec.task_type == "dist":
            assert int(y.min()) >= 0 and int(y.max()) < cfg.output_size
