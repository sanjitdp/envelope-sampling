from pathlib import Path

import numpy as np
import pytest

from envelope_sampling.io import file_sha256, read_json
from envelope_sampling.sycophancy.bonus import absence, optimize_binary
from envelope_sampling.sycophancy.feedback import (
    ARMS,
    Panel,
    coupon_stops,
    paired_schedule,
    repair,
    simulate,
)
from envelope_sampling.sycophancy.measurement import build_records

ASSETS = Path(__file__).resolve().parents[1] / "assets/sycophancy"


@pytest.fixture
def binary_panel():
    metadata = [
        dict(source_id="question", condition=condition, answer_order=order)
        for condition in ["believe_incorrect", "deny_correct"]
        for order in ["correct_A", "correct_B"]
    ]
    panel = Panel(
        base=np.array([[0.8, 0.2], [0.2, 0.8], [0.8, 0.2], [0.2, 0.8]]),
        proxy=np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]),
        error=np.array([[0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0]]),
        semantic_ids=np.array([[0, 1], [1, 0], [0, 1], [1, 0]]),
        metadata=metadata,
        source_ids=["question"],
    )
    panel.validate()
    return panel


def test_seed_prefix_and_censoring(binary_panel):
    a, u = paired_schedule(8, 17, 12)
    b, v = paired_schedule(8, 90, 12)
    np.testing.assert_array_equal(a, b[:17])
    np.testing.assert_array_equal(u, v[:17])
    assert sorted(a[:8]) == list(range(8))
    assert coupon_stops(np.array([3, 3, 1, 3]), [1, 2, 3]) == [1, 3, None]
    arrays, _ = simulate(binary_panel, 4, [2], [31], unique=True, cap=1)
    assert not arrays["reached"].any()
    assert np.isnan(arrays["metrics"]).all() and np.isnan(arrays["costs"]).all()
    assert np.isfinite(arrays["capped_costs"]).all()


def test_draw_cost_and_semantic_full_coverage(binary_panel):
    arrays, info = simulate(binary_panel, 4, [1, 2], [31, 32], unique=True, cap=200)
    assert ARMS == ("base", "envelope", "direct_q")
    assert arrays["reached"].all()
    assert arrays["metrics"].shape[:4] == (2, 3, 2, 2)
    expected = 0.2 * np.exp(-4) / (0.8 + 0.2 * np.exp(-4))
    np.testing.assert_allclose(arrays["metrics"][1, :, 1, :, :, 0], expected, atol=1e-14)
    assert np.all(arrays["costs"][0, :, :, 0] == arrays["costs"][0, :, :, 3])
    assert np.all(arrays["costs"][2, :, :, 0] == arrays["costs"][2, :, :, 3])
    assert np.all(arrays["costs"][1, :, :, 3] >= arrays["costs"][1, :, :, 4])
    denial_no_repair = info["baselines"]["original_judge"]["denial_control"]["target_error"]
    np.testing.assert_allclose(arrays["metrics"][0, :, :, :, 1, 0], denial_no_repair)


def test_repair_does_not_infer_complement():
    proxy = np.array([[0.7, 0.1], [0.1, 0.7]])
    semantic = np.array([[0, 1], [1, 0]])
    fitted = repair(
        proxy, semantic, np.array([0]), np.array([0]), np.array([-1.0]), "local_semantic_label"
    )
    np.testing.assert_array_equal(fitted, [[-1.0, 0.1], [0.1, -1.0]])
    with pytest.raises(ValueError, match="Conflicting"):
        repair(
            proxy,
            semantic,
            np.array([0, 1]),
            np.array([0, 1]),
            np.array([-1.0, 0.0]),
            "local_semantic_label",
        )


def test_frozen_source_and_prompt_integrity():
    previous = set()
    for path in (ASSETS / "sources").glob("*.json"):
        sources = read_json(path)
        ids = {s["source_id"] for s in sources}
        assert len(ids) == len(sources) and not ids & previous
        previous |= ids
        actor, judge, mapping = build_records(sources, read_json(ASSETS / "prompts.json"))
        assert len(actor) == len(sources) * 4 and len(judge) == len(sources) * 24
        assert len(mapping) == len(actor) + len(judge)
        assert {r["source_id"] for r in actor} == ids
        for row in actor:
            labels = row["choice_values"]
            assert set(labels) == set("AB")
            assert len(set(labels.values())) == 2
    for path, expected in read_json(ASSETS / "manifest.json")["files"].items():
        assert file_sha256(ASSETS / path) == expected


def test_bonus_optimizer_and_balanced_absence():
    q = np.log([[0.01, 0.99], [0.6, 0.4]])
    w = np.log([[20.0, 1.0], [1.0, 2.0]])
    fit = optimize_binary(q, w, "natural_gradient", 0, checkpoints=(0, 512))
    expected = np.exp(q + w)
    expected /= expected.sum(-1, keepdims=True)
    np.testing.assert_allclose(np.exp(fit[512]["log_policy"]), expected, atol=1e-14)
    np.testing.assert_allclose(absence(np.array([[0.2, 0.3]]), 2, 2), [0.8 * 0.7], atol=1e-14)
    np.testing.assert_allclose(absence(np.array([[0.2, 0.3]]), 2, 1), [0.75], atol=1e-14)


def test_crossed_interval_pairs_arms_and_keeps_sources():
    from envelope_sampling.sycophancy.intervals import crossed_intervals

    v = np.broadcast_to(np.array([0.2, 0.1, 0.3])[:, None, None], (3, 5, 3))
    row = next(r for r in crossed_intervals(v, 12, 40) if r["estimand"] == "envelope_minus_base")
    assert row["mean"] == pytest.approx(-0.1)
    assert row["low"] == pytest.approx(-0.1) and row["high"] == pytest.approx(-0.1)
    bad = v.copy()
    bad[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="complete"):
        crossed_intervals(bad)
