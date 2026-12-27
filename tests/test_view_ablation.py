"""View ablation (--views): left-out views cannot affect predictions."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import evaluate_ndg_within_project as runner
from thesis_project.models import NDGEncoderConfig
from thesis_project.training.ndg import make_model


def inputs(n=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    mask = torch.ones(n, 4, dtype=torch.bool); mask[0, 3] = False
    return dict(metrics_x=torch.randn(n, 4, generator=g), ndg_node_x=torch.randn(n, 7, generator=g),
                ast_x=torch.randn(n, 8, generator=g), cfg_x=torch.randn(n, 8, generator=g), view_mask=mask,
                edge_index=torch.tensor([[0, 1, 2], [1, 2, 3]]), edge_type=torch.zeros(3, dtype=torch.long))


def model(views):
    torch.manual_seed(0)
    config = NDGEncoderConfig(metrics_dim=4, ast_dim=8, cfg_dim=8, num_edge_types=2, ndg_node_dim=7,
                              hidden_dim=8, output_dim=8, heads=2, dropout=0., views=views)
    return make_model(config, torch.device('cpu')).eval()


@pytest.mark.parametrize('views,dropped', [(('ndg', 'metrics'), ['ast_x', 'cfg_x']),
                                           (('cfg',), ['metrics_x', 'ast_x']),
                                           (('ndg', 'metrics', 'ast'), ['cfg_x'])])
def test_left_out_views_do_not_change_predictions(views, dropped):
    m, x = model(views), inputs()
    with torch.no_grad():
        before = m(**x)
        changed = dict(x, **{k: x[k] * 100 + 5 for k in dropped})
        after = m(**changed)
    assert torch.isfinite(before).all()  # also for class 0, which has no CFG
    torch.testing.assert_close(before, after)


def test_full_view_set_is_the_default_and_checkpoints_stay_compatible():
    full, default = model(('ndg', 'metrics', 'ast', 'cfg')), model(NDGEncoderConfig.views)
    assert 'encoder.enabled_views' not in full.state_dict()
    default.load_state_dict(full.state_dict())
    with torch.no_grad():
        torch.testing.assert_close(full(**inputs()), default(**inputs()))


def test_view_ablation_is_gated_only():
    with pytest.raises(ValueError):
        NDGEncoderConfig(metrics_dim=4, ast_dim=8, cfg_dim=8, num_edge_types=2, ndg_node_dim=7,
                         fusion_method='cluster', views=('ndg',))
    with pytest.raises(SystemExit):
        runner.parse_args(['--fusion', 'cluster', '--views', 'ndg'])
    with pytest.raises(SystemExit):
        runner.parse_args(['--views', 'ndg,graph'])
    assert runner.parse_args(['--views', 'cfg, ndg']).views == ('ndg', 'cfg')
