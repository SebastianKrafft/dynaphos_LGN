"""Fast mode: the switches, and what each fast component changes."""
import numpy as np
import pytest
import torch

from dynaphos_lgn.build import build_electrode_array
from dynaphos_lgn.current_spread import RecruitmentKernel
from dynaphos_lgn.fast import fast_components, is_fast
from dynaphos_lgn.simulator import LGNPhospheneSimulator


@pytest.fixture
def simulator(params_override, synthetic_atlas, synthetic_jacobian):
    """A small simulator on the synthetic atlas, with config overrides."""
    def build(**overrides):
        params = params_override(**overrides)
        rng = np.random.default_rng(0)
        array = build_electrode_array(
            params, synthetic_atlas, synthetic_jacobian,
            RecruitmentKernel.from_params(params), rng)
        return LGNPhospheneSimulator(params, array, rng=rng)
    return build


@pytest.mark.parametrize('enabled, own, expected', [
    (False, None, False), (True, None, True),
    (True, False, False), (False, True, True)])
def test_a_component_follows_enabled_unless_set(params_override, enabled,
                                                own, expected):
    params = params_override(fast__enabled=enabled, fast__merging=own)
    assert is_fast(params, 'merging') is expected


def test_enabled_switches_every_component(params_override):
    params = params_override(fast__enabled=True)
    assert fast_components(params) == ['rendering', 'merging']


def test_unknown_component_is_refused(lgn_params):
    with pytest.raises(ValueError, match='fast-mode component'):
        is_fast(lgn_params, 'atlas')


def test_fast_rendering_draws_every_electrode_as_an_ellipse(simulator):
    assert np.any(simulator().array.render_mode == 'scatter')
    sim = simulator(fast__rendering=True)
    assert np.all(sim.array.render_mode == 'ellipse')
    assert sim.scatter_renderer is None


def test_fast_merging_is_grown_phosphenes(simulator):
    amplitude = torch.full((8,), 60e-6)
    fast = simulator(fast__merging=True,
                     aggregation__phosphene_merging='merged')
    grown = simulator(aggregation__phosphene_merging='grown')
    assert fast.merging is None
    assert 'grown' in fast.aggregation.describe()
    assert torch.equal(fast(amplitude), grown(amplitude))


def test_fast_mode_keeps_gradients(simulator):
    sim = simulator(fast__enabled=True)
    amplitude = torch.full((8,), 60e-6, requires_grad=True)
    sim(amplitude).sum().backward()
    assert torch.isfinite(amplitude.grad).all()
    assert float(amplitude.grad.abs().sum()) > 0
    assert 'fast mode         : rendering, merging' in sim.describe()


@pytest.mark.parametrize('deterministic', [True, False])
def test_determinism_follows_the_config(simulator, deterministic):
    simulator(run__deterministic=deterministic)
    assert torch.are_deterministic_algorithms_enabled() is deterministic
    assert torch.backends.cudnn.deterministic is deterministic
