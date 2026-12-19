import torch

from tga_algzoo.tasks import (
    enumerate_discrete,
    get_task,
    sample_batch,
    step_generator,
    task_2nd_argmax,
    task_argmax,
    task_argmedian,
    task_argoutlier,
    task_longest_cycle,
    task_median,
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
