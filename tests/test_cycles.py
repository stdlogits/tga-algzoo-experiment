import torch

from tga_algzoo.cycles import (
    cycle_report,
    format_cycle_report,
    graph_features,
    node_cycle_len,
    node_features,
    node_heights,
    tail_depth,
)
from tga_algzoo.models import ModelConfig, build_model
from tga_algzoo.tasks import enumerate_discrete, task_longest_cycle


def test_node_cycle_len_matches_task_target():
    x, y = enumerate_discrete("longest_cycle", 5)
    cl = node_cycle_len(x)
    assert torch.equal(cl.amax(-1) - 1, y)
    assert torch.equal(graph_features(x)["longest cycle"], task_longest_cycle(x))


def test_node_features_on_known_graph():
    # 0 -> 1 -> 2 -> 0 is a 3-cycle; 3 -> 3 is a fixed point; 4 -> 3 is a leaf at distance 1.
    x = torch.tensor([[1, 2, 0, 3, 3]])
    feats = node_features(x)
    assert feats["cycle len"].tolist() == [[3, 3, 3, 1, 0]]
    assert feats["in-degree"].tolist() == [[1, 1, 1, 2, 0]]
    assert feats["dist to cycle"].tolist() == [[0, 0, 0, 0, 1]]
    assert feats["fixed pt"].tolist() == [[0, 0, 0, 1, 0]]
    assert tail_depth(torch.tensor([[1, 2, 3, 3]])).tolist() == [[3, 2, 1, 0]]
    # chain 0 -> 1 -> 2 -> 3 -> 3: heights 0, 1, 2 on the tail; the fixed point is unbounded (n).
    assert node_heights(torch.tensor([[1, 2, 3, 3]])).tolist() == [[0, 1, 2, 4]]
    assert node_heights(x).tolist() == [[5, 5, 5, 5, 0]]


def test_cycle_report_runs_end_to_end():
    cfg = ModelConfig(task="longest_cycle", seq_len=4, arch="tga", d_model=8, n_layers=2, n_heads=2, mlp_dim=8, eot_token=True)
    model = build_model(cfg, seed=0)
    report = cycle_report(model, cfg, n_read=128, n_probe=200, n_error=500)
    assert report["exact"] and report["n_eval"] == 4**4
    assert len(report["attention"]["heads"]) == cfg.n_layers * cfg.n_heads
    assert len(report["lookups"]) == cfg.n_heads
    assert len(report["lookups"][0]["forward_win_by_value"]) == cfg.seq_len
    assert len(report["probes"]["layers"]) == cfg.n_layers + 1
    perms = report["errors"]["permutations"]
    assert perms["count"] == 24 and sum(t["count"] for t in perms["by_cycle_type"]) == 24
    assert {tuple(t["cycle_type"]) for t in perms["by_cycle_type"]} == {(1, 1, 1, 1), (2, 1, 1), (2, 2), (3, 1), (4,)}
    counting = report["counting"]
    assert len(counting["readout_by_height"]["heads"]) == cfg.n_heads
    assert len(counting["node_reach"]["layers"]) == cfg.n_layers - 1
    assert "predecessor_patch" in counting
    text = format_cycle_report(report)
    assert "Error structure" in text and "Node reach" in text
