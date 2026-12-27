"""Helpers of the no-training analyses (scripts/view_analysis.py)."""
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import view_analysis as va


def test_eta_squared_bounds():
    values = np.array([[0., 1.], [0., 1.], [1., 0.], [1., 0.]])
    assert va.eta_squared(values, np.array([0, 0, 1, 1])) == 1.0
    assert abs(va.eta_squared(values, np.array([0, 1, 0, 1]))) < 1e-12
    assert va.eta_squared(np.ones((4, 2)), np.array([0, 0, 1, 1])) == 0.0


def test_router_descriptors_match_the_router():
    rng = np.random.default_rng(0)
    views = rng.normal(size=(5, 4, 3))
    mask = np.ones((5, 4), dtype=bool); mask[1, 3] = False; views[1, 3] = np.nan
    ours = va.router_descriptors(views, mask)
    visible = torch.as_tensor(views).masked_fill(~torch.as_tensor(mask).unsqueeze(-1), 0)
    expected = F.normalize(visible, dim=-1, eps=1e-8).flatten(1).numpy() / np.sqrt(mask.sum(1))[:, None]
    np.testing.assert_allclose(ours, expected, atol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(ours, axis=1), 1.0)
