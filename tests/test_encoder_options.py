"""Step-7a encoder options: size-aware pooling, AST LayerNorm, reverse CFG edges."""
from dataclasses import asdict

import pytest
import torch

from thesis_project.features.ast_schema import FEATURE_DIM
from thesis_project.models import ASTEncoderConfig, ASTGINEncoder, CFGEdgeAwareGATEncoder, CFGEncoderConfig
from thesis_project.models.ast_encoder import AttentionPooling


def ast_batch():
    x = torch.zeros(5, FEATURE_DIM)
    x[:, :3] = torch.tensor([[0., 2, 1], [1, 0, 1], [1, 0, 0], [0, 1, 1], [1, 0, 0]])
    return x, torch.tensor([0, 1, 2, 0, 3]), torch.tensor([[0, 0, 3], [1, 2, 4]]), torch.tensor([0, 0, 0, 1, 1])


def ast_model(**changes):
    torch.manual_seed(0)
    return ASTGINEncoder(ASTEncoderConfig(num_node_types=8, node_type_embedding_dim=4, hidden_dim=16,
                                          output_dim=12, num_layers=2, dropout=0., **changes))


def test_size_aware_pooling_adds_mean_max_and_log_size():
    pool = AttentionPooling(4, mode='size-aware')
    nodes = torch.arange(20, dtype=torch.float).view(5, 4)
    batch = torch.tensor([0, 0, 0, 1, 1])
    pooled, attention = pool(nodes, batch)
    assert pooled.shape == (2, 13) and pool.output_dim == 13
    torch.testing.assert_close(pooled[:, 4:8], torch.stack([nodes[:3].mean(0), nodes[3:].mean(0)]))
    torch.testing.assert_close(pooled[:, 8:12], torch.stack([nodes[:3].max(0).values, nodes[3:].max(0).values]))
    torch.testing.assert_close(pooled[:, 12], torch.log1p(torch.tensor([3., 2.])))
    assert torch.allclose(attention[:3].sum(), torch.tensor(1.))
    with pytest.raises(ValueError):
        AttentionPooling(4, mode='sum')


def test_ast_size_aware_encoder_shapes_and_defaults_are_unchanged():
    x, types, edges, batch = ast_batch()
    assert ast_model(pooling='size-aware')(x, types, edges, batch).shape == (2, 12)
    default = ast_model()
    assert default.pool.output_dim == 16 and isinstance(default.norms[0], torch.nn.BatchNorm1d)


def test_ast_layer_norm_keeps_graphs_independent_in_training():
    x, types, edges, batch = ast_batch()
    for norm, independent in [('layer', True), ('batch', False)]:
        model = ast_model(norm=norm).train()
        together = model(x, types, edges, batch)[0]
        alone = model(x[:3], types[:3], edges[:, :2], batch[:3])[0]
        assert torch.allclose(together, alone, atol=1e-6) is independent


def cfg_model(reverse):
    torch.manual_seed(0)
    return CFGEdgeAwareGATEncoder(CFGEncoderConfig(
        num_node_types=4, num_stmt_kinds=3, num_invoke_kinds=2, num_edge_types=2, node_type_embedding_dim=4,
        stmt_kind_embedding_dim=4, invoke_kind_embedding_dim=2, edge_type_embedding_dim=4, hidden_dim=8,
        output_dim=8, num_layers=2, heads=2, dropout=0., attention_dropout=0., reverse_edges=reverse)).eval()


def test_reverse_cfg_edges_let_earlier_statements_see_later_ones():
    zeros = torch.zeros(3, dtype=torch.long)
    edges, types = torch.tensor([[0, 1], [1, 2]]), torch.tensor([0, 1])
    x = torch.zeros(3, 25)
    changed = x.clone(); changed[2, 16] = 5.
    for reverse in (False, True):
        model = cfg_model(reverse)
        first = model.encode_nodes(x, zeros, zeros, zeros, edges, types)[0]
        second = model.encode_nodes(changed, zeros, zeros, zeros, edges, types)[0]
        assert torch.allclose(first, second) is not reverse
    assert cfg_model(True).edge_type_embedding.num_embeddings == 4
    with pytest.raises(ValueError, match='outside vocabulary'):
        cfg_model(True).encode_nodes(x, zeros, zeros, zeros, edges, torch.tensor([0, 2]))


def test_saved_encoder_settings_without_new_options_compare_at_defaults():
    config = ASTEncoderConfig(num_node_types=8)
    saved = asdict(config)
    for name in ('norm', 'pooling'):
        saved.pop(name)
    assert asdict(ASTEncoderConfig(**saved)) == asdict(config)
