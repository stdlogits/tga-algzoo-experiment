"""docs/catalog/*.etaoin, the catalog's hand-built listings, compute their tasks exactly."""
import itertools
from pathlib import Path

import numpy as np
import pytest
import torch

from tga_algzoo import asm
from tga_algzoo.tasks import get_task

LISTINGS = sorted((Path(__file__).parent.parent / "docs" / "catalog").glob("*.etaoin"))
# nearest_smaller's census task is continuous; prev_same has its listing's shapes (4 values,
# n + 1 classes, an answer at every token)
SHAPES = {"nearest_smaller": "prev_same"}


@pytest.mark.parametrize("path", LISTINGS, ids=lambda p: p.stem)
def test_a_catalog_listing_is_its_task(path):
    lst = asm.parse(path.read_text())
    x = torch.tensor(list(itertools.product(range(lst.vocab), repeat=lst.n)))   # every input
    run = asm.interpret(lst, x)
    assert torch.equal(run.logits.argmax(-1), get_task(path.stem).fn(x))
    # one layer with one head, and no gain larger than a trained census head's
    assert (lst.n_layers, lst.heads) == (1, 1) and np.abs(lst.gamma).max() <= 18
    model = asm.assemble(lst, SHAPES.get(path.stem, path.stem))
    with torch.no_grad():
        assert torch.equal(model(x[:4096]).argmax(-1), run.logits[:4096].argmax(-1))


@pytest.mark.parametrize("name", ["nearest_smaller", "prev_same"])
def test_the_last_listings_attend_to_one_key(name):
    lst = asm.parse(next(p for p in LISTINGS if p.stem == name).read_text())
    x = torch.tensor(list(itertools.product(range(lst.vocab), repeat=lst.n)))
    units = asm.interpret(lst, x).units
    s = sum(units[f"L0 QK 0.{c}"] for c in range(lst.head_dim))
    s = s.masked_fill(torch.triu(torch.ones(lst.n, lst.n, dtype=torch.bool), 1), float("-inf"))
    assert s.softmax(-1).amax(-1)[:, 1:].median() > 0.99
