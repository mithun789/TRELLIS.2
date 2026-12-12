"""CPU tests for multi-view conditioning. Run: python -m pytest tests/test_multiview.py"""
import os, sys
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from trellis2.pipelines import multiview as mv
from trellis2.pipelines import samplers


class Toy(nn.Module):
    """Velocity = mean of cond (a constant per view), records which conds it saw."""
    resolution = 8
    in_channels = 1

    def __init__(self):
        super().__init__()
        self.seen = []

    def forward(self, x, t, cond, **kw):
        self.seen.append(float(cond.flatten()[0]))
        return torch.zeros_like(x) + cond.flatten()[0]


def cond(v):
    return torch.full((1, 4, 2), float(v))


def test_single_cond_passthrough():
    m = Toy()
    w = mv.MultiViewModel(m)
    out = w(torch.zeros(1, 1), torch.tensor([1.0]), cond(3))
    assert out.item() == 3 and m.seen == [3]


def test_attribute_proxy():
    w = mv.MultiViewModel(Toy())
    assert w.resolution == 8 and w.in_channels == 1


def test_stochastic_cycles_views():
    m = Toy()
    w = mv.MultiViewModel(m, 'stochastic')
    c = mv.MultiCond([cond(1), cond(2), cond(3)])
    for _ in range(7):
        w(torch.zeros(1, 1), torch.tensor([1.0]), c)
    assert m.seen == [1, 2, 3, 1, 2, 3, 1]


def test_stochastic_negative_cond_does_not_advance():
    m = Toy()
    w = mv.MultiViewModel(m, 'stochastic')
    c = mv.MultiCond([cond(1), cond(2)])
    for _ in range(2):
        w(torch.zeros(1, 1), torch.tensor([1.0]), c)
        w(torch.zeros(1, 1), torch.tensor([1.0]), torch.zeros(1, 4, 2))  # CFG negative
    assert m.seen == [1, 0, 2, 0]


def test_multidiffusion_averages():
    m = Toy()
    w = mv.MultiViewModel(m, 'multidiffusion')
    out = w(torch.zeros(1, 1), torch.tensor([1.0]), mv.MultiCond([cond(1), cond(2), cond(6)]))
    assert out.item() == pytest.approx(3.0) and len(m.seen) == 3


def test_bad_mode_and_empty():
    with pytest.raises(ValueError):
        mv.MultiViewModel(Toy(), 'nope')
    with pytest.raises(ValueError):
        mv.MultiCond([])


def test_wrap_if_multi():
    m = Toy()
    assert mv.wrap_if_multi(m, {'cond': cond(1)}, 'stochastic') is m
    assert isinstance(mv.wrap_if_multi(m, {'cond': mv.MultiCond([cond(1), cond(2)])}, 'stochastic'), mv.MultiViewModel)


@pytest.mark.parametrize('sampler_cls', [samplers.FlowEulerCfgSampler, samplers.FlowEulerGuidanceIntervalSampler])
def test_real_sampler_integration(sampler_cls):
    """The real Euler+CFG samplers drive the wrapper without modification."""
    sampler = sampler_cls(sigma_min=1e-5)
    m = Toy()
    c = mv.MultiCond([cond(1), cond(2)])
    out = sampler.sample(mv.MultiViewModel(m, 'stochastic'), torch.zeros(1, 1), cond=c, neg_cond=torch.zeros(1, 4, 2),
                         steps=4, guidance_strength=3.0, verbose=False).samples
    assert {1.0, 2.0} <= set(m.seen)  # both views were used
    # single-image result is unchanged by wrapping
    m2, m3 = Toy(), Toy()
    a = sampler.sample(m2, torch.zeros(1, 1), cond=cond(2), neg_cond=torch.zeros(1, 4, 2), steps=4, guidance_strength=3.0, verbose=False).samples
    b = sampler.sample(mv.MultiViewModel(m3), torch.zeros(1, 1), cond=cond(2), neg_cond=torch.zeros(1, 4, 2), steps=4, guidance_strength=3.0, verbose=False).samples
    assert torch.equal(a, b)


def test_identical_views_equal_single_image():
    sampler = samplers.FlowEulerCfgSampler(sigma_min=1e-5)
    args = dict(neg_cond=torch.zeros(1, 4, 2), steps=5, guidance_strength=3.0, verbose=False)
    single = sampler.sample(Toy(), torch.zeros(1, 1), cond=cond(2), **args).samples
    for mode in mv.MODES:
        multi = sampler.sample(mv.MultiViewModel(Toy(), mode), torch.zeros(1, 1),
                               cond=mv.MultiCond([cond(2), cond(2), cond(2)]), **args).samples
        assert torch.allclose(single, multi)


def test_sparse_tensor_average():
    from trellis2.modules.sparse import SparseTensor
    coords = torch.tensor([[0, 0, 0, 0], [0, 1, 1, 1]], dtype=torch.int32)
    a = SparseTensor(feats=torch.ones(2, 3), coords=coords)
    b = SparseTensor(feats=torch.full((2, 3), 3.0), coords=coords)
    out = mv._mean([a, b])
    assert torch.allclose(out.feats, torch.full((2, 3), 2.0)) and torch.equal(out.coords, coords)


def _stub_gpu_only_modules():
    """The pipeline module imports GPU-only libraries it does not need for these tests."""
    import importlib
    from unittest import mock
    for name in ('cumesh', 'flex_gemm', 'flex_gemm.ops', 'flex_gemm.ops.grid_sample', 'nvdiffrast', 'nvdiffrast.torch', 'o_voxel'):
        try:
            importlib.import_module(name)
        except Exception:
            sys.modules[name] = mock.MagicMock()


def _toy_pipeline():
    _stub_gpu_only_modules()
    from trellis2.pipelines.trellis2_image_to_3d import Trellis2ImageTo3DPipeline

    class Flow(Toy):
        resolution = 4
        in_channels = 2

    class Dec(nn.Module):
        def forward(self, z):
            return z[:, :1]

    flow = Flow()
    p = Trellis2ImageTo3DPipeline(
        models={'sparse_structure_flow_model': flow, 'sparse_structure_decoder': Dec()},
        sparse_structure_sampler=samplers.FlowEulerCfgSampler(sigma_min=1e-5),
        sparse_structure_sampler_params={'steps': 4, 'guidance_strength': 3.0},
        low_vram=False,
    )
    p._device = 'cpu'
    return p, flow


def test_pipeline_sparse_structure_multiview():
    p, flow = _toy_pipeline()
    p.multiview_mode = 'stochastic'
    c = {'cond': mv.MultiCond([cond(1), cond(2)]), 'neg_cond': torch.zeros(1, 4, 2)}
    coords = p.sample_sparse_structure(c, 4)
    assert coords.shape[1] == 4
    assert {1.0, 2.0} <= set(flow.seen)


def test_pipeline_single_cond_unchanged():
    p, flow = _toy_pipeline()
    p.sample_sparse_structure({'cond': cond(5), 'neg_cond': torch.zeros(1, 4, 2)}, 4)
    assert set(flow.seen) == {5.0, 0.0}


def test_pipeline_get_cond_multi():
    p, _ = _toy_pipeline()
    p.image_cond_model = lambda ims: torch.stack([torch.full((3, 2), float(i)) for i in range(len(ims))])
    p.image_cond_model.image_size = 0  # attribute set by get_cond
    from PIL import Image
    c = p.get_cond_multi([Image.new('RGB', (8, 8))] * 3, 512)
    assert len(c['cond']) == 3 and c['neg_cond'].shape == c['cond'].conds[0].shape
