import pytest
import torch

from models import build_model
from training.optim import OptimizerSet, build_optimizer
from .conftest import CUDA, small_config


def named(optimizer_group, model):
    ids = {id(p): n for n, p in model.named_parameters()}
    return {ids[id(p)] for p in optimizer_group['params']}


def test_muon_gets_hidden_matrices_and_adamw_everything_else():
    model = build_model(small_config())
    muon, adam = build_optimizer(model, 'muon', torch.device('cpu'), 1e-3).optimizers
    muon_names = {n for g in muon.param_groups for n in named(g, model)}
    adam_names = {n for g in adam.param_groups for n in named(g, model)}
    assert not muon_names & adam_names
    assert muon_names | adam_names == {n for n, _ in model.named_parameters()}
    assert 'block1.attn.q_proj.weight' in muon_names and 'block1.ffn.experts.0.down_proj.weight' in muon_names
    assert 'block1.ffn.experts.0.weight' in muon_names and 'block1.ple_read.gate.weight' in muon_names
    for excluded in ('embedding.weight', 'ple.token_table.weight', 'block1.ffn.router.weight',
                     'block1.attn_residual.weight', 'block1.ffn.experts.0.mask_logits', 'head.dense.weight'):
        assert excluded in adam_names, excluded
    assert all(p.ndim == 2 for g in muon.param_groups for p in g['params'])


def test_adamw_decays_matrices_not_norms_and_lr_factor_scales_every_group():
    model = build_model(small_config())
    optimizer = build_optimizer(model, 'adamw', torch.device('cpu'), 1e-3, weight_decay=.1)
    decays = {n: g['weight_decay'] for g in optimizer.param_groups for n in named(g, model)}
    assert decays['block1.attn.q_proj.weight'] == .1 and decays['block1.attn_norm.weight'] == 0
    optimizer.set_lr_factor(.5)
    assert {g['lr'] for g in optimizer.param_groups} == {5e-4}


@pytest.mark.parametrize('name', ['adamw', 'muon'])
def test_a_step_changes_the_weights_and_keeps_them_finite(name):
    torch.manual_seed(0)
    model = build_model(small_config()).train()
    optimizer = build_optimizer(model, name, torch.device('cpu'), 1e-3, muon_lr=.02)
    before = model.block1.attn.q_proj.weight.clone()
    model(torch.randint(7, 300, (2, 16))).logsumexp(-1).mean().backward()
    optimizer.step()
    assert not torch.equal(before, model.block1.attn.q_proj.weight)
    assert all(torch.isfinite(p).all() for p in model.parameters())


def test_adamwqat_needs_converted_layers():
    with pytest.raises(Exception):
        build_optimizer(build_model(small_config()), 'adamwqat', torch.device('cpu'), 1e-3)
