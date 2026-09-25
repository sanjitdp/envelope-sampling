import json
from pathlib import Path

import numpy as np
import pytest

from envelope_sampling.clinical.acquisition import (
    calibrate_clip,
    feedback_layout,
    log_acceptance,
    select,
)
from envelope_sampling.clinical.common import asset, original_rubric
from envelope_sampling.clinical.judges import FIELDS, component_score, judge_prompt, validate_edit
from envelope_sampling.clinical.report import bootstrap, summarize
from envelope_sampling.clinical.training import comparisons


def test_clip_calibration_and_independent_fixed_stream():
    lp = np.array([-24.0, -28.0, -35.0, -39.0, -45.0, -49.0])
    r = calibrate_clip(lp, alpha=0.8, bounds=(0.1, 20.0))
    assert np.mean(np.exp(log_acceptance(lp, 10.0, 1.0, r["S"]))) == pytest.approx(0.8, abs=1e-12)
    proposals = [{"teacher_log_probability": x, "id": str(i)} for i, x in enumerate(lp)]
    one = select(proposals, r, 17, 2)
    two = select(proposals, r, 17, 2)
    assert one == two
    assert one["indices"] == np.flatnonzero(one["accepted"])[:2].tolist()
    short = select([{"teacher_log_probability": -1.0}], {"beta": 10, "M": 1, "S": 256}, 1, 2)
    assert short["shortfall"] == 2 and short["selected"] == []
    assert len(feedback_layout(list("abcdefgh"), 4)) == 4
    assert sum(n for _, n in feedback_layout(list("abcdefgh"), 16)) == 16


def test_exact_prompts_nine_components_and_evidence_guard():
    assert component_score(dict.fromkeys(FIELDS, 2))["quality"] == 1
    with pytest.raises(ValueError):
        component_score(dict.fromkeys(FIELDS, True))
    assert "{dialogue}" not in judge_prompt("transcript", "note")
    assert "{evidence_json}" in asset("prompts/editor.txt").read_text()
    same = {"rubric": original_rubric(), "unchanged": True, "changes": [], "limitations": ""}
    assert validate_edit(same, []) == same
    entry = {
        "evidence_id": "a",
        "initial_judge_score": {"quality": 0.5},
        "reference_score": {
            "quality": 0.5,
            "invented_vital_count": 0,
            "unsupported_claim_count": 0,
            "factual_error_count": 0,
        },
    }
    changed = {
        "rubric": "New rubric",
        "unchanged": False,
        "changes": [{"description": "Repair", "rationale": "Evidence", "evidence_ids": ["a"]}],
        "limitations": "",
    }
    with pytest.raises(ValueError):
        validate_edit(changed, [{"examples": [entry]}])
    entry["reference_score"]["quality"] = 0.1
    assert validate_edit(changed, [{"examples": [entry]}]) == changed
    changed["changes"][0]["evidence_ids"] = ["unknown"]
    with pytest.raises(ValueError):
        validate_edit(changed, [{"examples": [entry]}])


def test_preferences_retain_exact_ties_and_reject_small_nonzero_gap():
    ex = [{"id": "p", "messages": []}]
    notes = [{"id": str(i), "example_id": "p", "token_ids": [i]} for i in range(4)]
    scores = {str(i): {"quality": 0.5} for i in range(4)}
    slots = comparisons(ex, notes, scores)
    assert len(slots) == 2 and all(s["target"] == 0.5 for s in slots)
    scores["0"]["quality"] = 0.505
    with pytest.raises(ValueError):
        comparisons(ex, notes, scores)
    scores["0"]["quality"] = 1.0
    assert comparisons(ex, notes, scores)[0]["target"] == 1.0


def test_response_log_probability_masks_prompt_and_keeps_eos():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace

    from envelope_sampling.clinical.models import response_log_probability

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.arange(12, dtype=torch.float).reshape(3, 4) / 8)

        def forward(self, input_ids, **kwargs):
            return SimpleNamespace(logits=self.w[: input_ids.shape[1]].unsqueeze(0))

    m = Tiny()
    actual = response_log_probability(m, [0], [1, 2])
    expected = torch.log_softmax(m.w.float(), -1)[0, 1] + torch.log_softmax(m.w.float(), -1)[1, 2]
    assert torch.allclose(actual, expected)
    actual.backward()
    assert torch.all(m.w.grad[2] == 0)


def test_balanced_tie_loss_has_zero_reference_margin_gradient():
    torch = pytest.importorskip("torch")
    from envelope_sampling.clinical.training import preference_loss

    a = torch.tensor(-10.0, requires_grad=True)
    b = torch.tensor(-11.0, requires_grad=True)
    loss = preference_loss(a, b, -10.0, -11.0, 0.1, 0.5)
    loss.backward()
    assert a.grad == b.grad == 0


def test_crossed_bootstrap_and_no_cohort_pooling():
    x = np.arange(12.0).reshape(3, 4)
    seed = 19
    rng = np.random.default_rng(seed)
    si = rng.integers(3, size=(2000, 3))
    pi = rng.integers(4, size=(2000, 4))
    ys = np.array([x[np.ix_(s, p)].mean() for s, p in zip(si, pi)])
    assert bootstrap(x, seed) == pytest.approx(
        (x.mean(), np.quantile(ys, 0.025), np.quantile(ys, 0.975))
    )
    with pytest.raises(ValueError):
        summarize([{"cohort": "aci"}, {"cohort": "other"}], "/unused")


def test_local_judge_cache_rejects_prompt_or_component_changes(tmp_path, monkeypatch):
    import envelope_sampling.clinical.judges as j
    from envelope_sampling.io import atomic_json, read_json

    class Judge:
        spec = {"id": "fixture", "revision": "fixed"}

        def generate(self, *args, **kwargs):
            return [{"text": json.dumps(dict.fromkeys(FIELDS, 1))}]

    examples = [{"id": "p", "transcript": "source"}]
    notes = [{"id": "n", "example_id": "p", "text": "note"}]
    j.grade_local(Judge(), examples, notes, tmp_path)
    assert j.judge_prompt("source", "note") == j.judge_prompt("source", "note", original_rubric())
    original = j.judge_prompt
    monkeypatch.setattr(
        j, "judge_prompt", lambda *args, **kwargs: original(*args, **kwargs) + " changed"
    )
    with pytest.raises(ValueError, match="Frozen inputs changed"):
        j.grade_local(Judge(), examples, notes, tmp_path)
    monkeypatch.setattr(j, "judge_prompt", original)
    path = tmp_path / "scores/n.json"
    record = read_json(path)
    record["score"]["quality"] = 0.99
    atomic_json(path, record)
    with pytest.raises(ValueError, match="normalized score"):
        j.grade_local(Judge(), examples, notes, tmp_path)


def test_full_clinical_pipeline_cpu_fixture_and_resume(tmp_path, monkeypatch):
    import envelope_sampling.clinical.pipeline as p
    from envelope_sampling.clinical.models import generate_panel
    from envelope_sampling.io import atomic_json, read_json

    generated = []

    class FakePolicy:
        def __init__(self, spec, device, adapter=None):
            self.spec = spec
            self.adapter_hashes = {} if adapter is None else {"adapter": "fixture:" + str(adapter)}

        def generate(self, messages, seed, n=4, horizon=2048, greedy=False):
            generated.append(seed)
            return [
                {
                    "text": f"note {seed} {i}",
                    "token_ids": [seed, i, 2],
                    "tokens": 3,
                    "ended_with_eos": True,
                    "log_probability": -100.0,
                    "teacher_log_probability": -100.0,
                    "teacher_cache_difference": 0.0,
                    "seed": seed,
                }
                for i in range(n)
            ]

        def close(self):
            pass

    training = [
        {
            "id": f"train{i}",
            "transcript": f"train {i}",
            "messages": [{"role": "user", "content": f"train {i}"}],
        }
        for i in range(16)
    ]
    evaluation = [
        {
            "id": f"eval{i}",
            "transcript": f"eval {i}",
            "messages": [{"role": "user", "content": f"eval {i}"}],
        }
        for i in range(16)
    ]
    monkeypatch.setattr(p, "Policy", FakePolicy)
    monkeypatch.setattr(
        p,
        "prepare_aci",
        lambda *args: {"training": training, "evaluation": evaluation, "feedback": training[:8]},
    )
    monkeypatch.setattr(p, "train", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        p,
        "grade_local",
        lambda policy, ex, notes, *args: {
            r["id"]: component_score(dict.fromkeys(FIELDS, 1)) for r in notes
        },
    )
    monkeypatch.setattr(
        p,
        "grade_reference",
        lambda ex, notes, *args: {
            r["id"]: {
                "quality": 0.5,
                "useful_completeness": 0.5,
                "invented_vital_count": 0,
                "unsupported_claim_count": 0,
                "factual_error_count": 0,
            }
            for r in notes
        },
    )
    monkeypatch.setattr(p, "edit_rubric", lambda *args: original_rubric())
    config = read_json(Path(__file__).parents[1] / "configs/clinical/paper.json")
    config["device"] = "cpu"
    config_path = tmp_path / "config.json"
    atomic_json(config_path, config)
    first = p.run(config_path, tmp_path / "run", tmp_path / "cache")
    count = len(generated)
    second = p.run(config_path, tmp_path / "run", tmp_path / "cache")
    assert first == second and len(generated) == count
    assert [c["updates"] for c in first] == [0, 32, 64, 128]
    assert all(len(c["notes"]) == 64 for c in first)
    summarize(first, tmp_path / "report")
    shard = next((tmp_path / "run/pool/notes").glob("*.json"))
    rows = read_json(shard)
    rows[0]["teacher_log_probability"] = -99.0
    atomic_json(shard, rows)
    with pytest.raises(ValueError, match="shard content changed"):
        generate_panel(
            FakePolicy(config["actor"], "cpu"),
            training,
            tmp_path / "run/pool",
            seed=config["pool_seed"],
            draws=16,
        )


def test_report_complete_panels_shared_t0_and_optimizer_controls(tmp_path):
    from envelope_sampling.clinical.report import METRICS

    cells = []
    for seed in [101, 202, 303, 404]:
        rows = [
            {"id": f"{p}_{i}", "example_id": str(p), **{m: 0.5 for m in METRICS}}
            for p in range(16)
            for i in range(4)
        ]
        cells.append(
            {
                "cell_id": str(seed),
                "arm": "base",
                "acquisition_seed": 101 if seed == 404 else seed,
                "optimizer_seed": seed,
                "updates": 0,
                "feedback": 8,
                "alpha": 0.8,
                "M": 1,
                "notes": rows,
            }
        )
    summary = summarize(cells, tmp_path / "all")
    pooled = [r for r in summary if r["cell_id"].startswith("pooled")]
    assert len(pooled) == len(METRICS) and all(r["notes"] == 64 for r in pooled)
    partial = {**cells[0], "notes": cells[0]["notes"][::2]}
    with pytest.raises(ValueError, match="Incomplete evaluation panel"):
        summarize([partial], tmp_path / "partial")


def test_fresh_report_plotting_has_no_measured_fixture(tmp_path):
    from envelope_sampling.clinical.plot import plot
    from envelope_sampling.clinical.report import METRICS

    cells = []
    for seed in [101, 202, 303]:
        for arm in ["base", "envelope", "judge_optimized"]:
            for step in [0, 32, 64, 128]:
                notes = [
                    {"id": f"{p}_{i}", "example_id": str(p), **{m: 0.5 for m in METRICS}}
                    for p in range(16)
                    for i in range(4)
                ]
                cells.append(
                    {
                        "cell_id": f"{seed}_{arm}_{step}",
                        "arm": arm,
                        "acquisition_seed": seed,
                        "optimizer_seed": seed,
                        "updates": step,
                        "feedback": 8,
                        "alpha": 0.8,
                        "M": 1.0,
                        "notes": notes,
                    }
                )
    summarize(cells, tmp_path / "report")
    plot([tmp_path / "report"], tmp_path / "plots")
    assert all(
        (tmp_path / "plots" / f"{n}.pdf").exists()
        for n in [
            "optimization_strength",
            "per_seed_reference",
            "per_seed_judge",
            "acceptance_targets",
        ]
    )
    assert (tmp_path / "plots/optimization_strength.csv").exists()
    assert (tmp_path / "plots/query_comparison.csv").exists()


def test_config_accepts_nondefault_parameters():
    from envelope_sampling.clinical.pipeline import validate_config
    from envelope_sampling.io import read_json

    config = read_json(Path(__file__).parents[1] / "configs/clinical/paper.json")
    config.update(
        seed=77,
        optimizer_seed=88,
        steps=[3, 7],
        pool_draws=8,
        eval_draws=2,
        calibration_draws=4,
        proposal_draws=12,
        feedback=3,
        proposal_steps=5,
        pool_seeds=[77],
    )
    assert validate_config(config) == config
    assert feedback_layout(list("abcdefgh"), 3) == [("a", 1), ("b", 1), ("c", 1)]
