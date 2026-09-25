import itertools
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import t

from envelope_sampling.math import envelope, membership
from envelope_sampling.numerical.bonus import rejection_prefix
from envelope_sampling.numerical.bonus import specs as bonus_specs
from envelope_sampling.numerical.optim import objective_and_gradient, optimize_bonus
from envelope_sampling.numerical.problems import ARMS, acquisition, make_problem, valid_radii
from envelope_sampling.numerical.run import interval, specs
from envelope_sampling.numerical.simulation import run_cell
from envelope_sampling.numerical.storage import completed_cell, save_cell

CONFIGS = Path(__file__).resolve().parents[1] / "configs/numerical"


def test_paper_grid_and_exact_rare_mode_mass():
    config = json.loads((CONFIGS / "paper.json").read_text())
    assert len(specs(config)) == 54
    assert len(bonus_specs(json.loads((CONFIGS / "bonus.json").read_text()))) == 486
    for size in (5, 9, 17):
        problem = make_problem("rare_heterogeneous", size, 1729)
        assert problem["p"][-4:].sum() == pytest.approx(0.01)
        np.testing.assert_array_equal(problem["j"][-4:], [8, 5, 3, 1.5])
        laws, _, _, _ = acquisition(problem, 2.0)
        np.testing.assert_allclose(laws.sum(axis=1), 1)
        np.testing.assert_allclose(laws[ARMS.index("mixture")], (laws[0] + laws[1]) / 2)


def test_radii_contain_all_partial_repairs():
    q = np.array([0.82, 0.1, 0.05, 0.03])
    correction = np.array([-7.0, -6.0, -2.0, 0.0])
    m, s = valid_radii(q, correction)
    partial = np.array(list(itertools.product([0, 1], repeat=4))) * correction
    assert np.all(membership(q, partial, m, s))


def test_paired_repair_bound_and_no_feedback_anchor():
    config = json.loads((CONFIGS / "paper.json").read_text())
    config["feedback_repeats"] = 8
    data, diag = run_cell(("rare_heterogeneous", 5, 1729, 2.0, "tight", "state"), config)
    np.testing.assert_allclose(data[:, :, 0, 0], data[0, 0, 0, 0])
    assert diag["all_partial_repairs_in_class"]
    assert np.all(data[..., 0] >= 0)
    assert np.all(data[..., 0] <= data[..., 5] + 1e-9)
    assert np.all(np.diff(data[..., 4], axis=-1) >= 0)


def test_paired_seed_uncertainty():
    mean, se, low, high = interval([1.0, 2.0, 3.0])
    assert mean == 2
    assert se == pytest.approx(1 / np.sqrt(3))
    assert high - mean == pytest.approx(t.ppf(0.975, 2) * se)
    assert mean - low == pytest.approx(high - mean)
    assert interval([1.0]) == (1.0, None, None, None)


def test_gradient_against_finite_differences():
    log_q = np.log([0.8, 0.15, 0.05])
    bonus = np.array([0.2, 1.0, 2.0])
    logits = np.array([1.0, -0.3, 0.4])
    _, gradient, _ = objective_and_gradient(logits, log_q, bonus)
    finite = []
    for direction in np.eye(3):
        plus = objective_and_gradient(logits + 1e-6 * direction, log_q, bonus)[0]
        minus = objective_and_gradient(logits - 1e-6 * direction, log_q, bonus)[0]
        finite.append((plus - minus) / 2e-6)
    np.testing.assert_allclose(gradient, finite, atol=1e-9)


def test_natural_gradient_recovers_target_without_target_input():
    env = envelope(np.log([0.8, 0.15, 0.05]), 2.0, 0.5, 1.0)
    trace = optimize_bonus(
        env.log_q,
        env.log_weight,
        steps=[0, 128],
        method="natural_gradient",
        learning_rate=0.1,
        seed=11,
    )
    np.testing.assert_allclose(np.exp(trace[128]["log_policy"]), np.exp(env.log_rho), atol=1e-6)
    assert trace[0]["sampled_training_draws"] == 0
    with pytest.raises(ValueError):
        optimize_bonus(env.log_q, env.log_weight, method="natural_gradient", learning_rate=1.0)


def test_rejection_counts_logical_and_physical_work_and_keeps_failure():
    env = envelope(np.log([0.7, 0.2, 0.1]), 1.0, 0.4, 1.0)
    accepted, consumed, generated = rejection_prefix(env, 1.0, 1.0, 16, 10000, 1729)
    assert len(accepted) == 16
    assert consumed < generated == 8192
    env = envelope(np.log([0.5, 0.5]), 10.0, 4.5, 9.0)
    accepted, consumed, generated = rejection_prefix(env, 10.0, 9.0, 16, 100, 1729)
    assert len(accepted) == 0
    assert consumed == generated == 100


def test_resume_rejects_modified_arrays(tmp_path):
    path = tmp_path / "cell.npz"
    save_cell(path, {"metrics": np.arange(4)}, {"spec": ["fixture"]})
    assert completed_cell(path)["spec"] == ["fixture"]
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed result array"):
        completed_cell(path)
