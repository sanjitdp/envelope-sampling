import fcntl
from pathlib import Path

from envelope_sampling.api import RequestBudget
from envelope_sampling.io import atomic_json, digest, read_json, stable_seed

from .acquisition import calibrate_clip, feedback_layout, select
from .common import freeze
from .data import prepare_aci
from .judges import edit_rubric, grade_local, grade_reference
from .models import Policy, generate_panel
from .report import note_metrics
from .training import train


def validate_config(c):
    if c["arm"] not in ["base", "envelope", "judge_optimized", "no_feedback"]:
        raise ValueError("Unknown query arm")
    if (
        type(c["feedback"]) is not int
        or c["feedback"] < 0
        or (c["arm"] == "no_feedback") != (c["feedback"] == 0)
    ):
        raise ValueError("Use no_feedback only with zero labels")
    if any(
        type(c[k]) is not int or c[k] < 0
        for k in ["seed", "optimizer_seed", "pool_seed", "anchor_seed"]
    ):
        raise ValueError("Random seeds must be nonnegative integers")
    if (
        not c["steps"]
        or any(type(s) is not int or s <= 0 for s in c["steps"])
        or len(set(c["steps"])) != len(c["steps"])
    ):
        raise ValueError("DPO checkpoints must be distinct positive update counts")
    for key in [
        "pool_draws",
        "eval_draws",
        "calibration_draws",
        "proposal_draws",
        "max_new_tokens",
        "save_every",
        "proposal_steps",
    ]:
        if type(c[key]) is not int or c[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if c["pool_draws"] < 4 or c["calibration_draws"] < 2:
        raise ValueError("Need at least four preference candidates and two calibration draws")
    if not 0 < c["alpha"] < 1 or min(c["M"], c["beta"], c["dpo_beta"], c["learning_rate"]) <= 0:
        raise ValueError("Invalid radius, acceptance, or optimization parameter")
    return c


def run(config, output, cache="data/clinical", cache_only=False):
    c = validate_config(read_json(config))
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "pipeline.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return _run(c, root, cache, cache_only)


def _run(c, root, cache, cache_only):
    data = prepare_aci(root / "data", Path(cache) / "aci")
    training = data["training"]
    evaluation = data["evaluation"]
    feedback = data["feedback"]
    cell_id = (
        f"s{c['seed']}_{c['arm']}_n{c['feedback']}_a{c['alpha']}_m{c['M']}_opt{c['optimizer_seed']}"
    )
    cell = root / "cells" / cell_id
    freeze(cell / "config.json", c)
    budget = RequestBudget(root / "api_budget.json", max_calls=c["max_api_calls"])
    actor = Policy(c["actor"], c["device"])
    pool = generate_panel(
        actor,
        training,
        root / "pool",
        seed=c["pool_seed"],
        draws=c["pool_draws"],
        horizon=c["max_new_tokens"],
    )
    anchor = generate_panel(
        actor,
        evaluation,
        root / "anchor",
        seed=c["anchor_seed"],
        draws=c["eval_draws"],
        horizon=c["max_new_tokens"],
    )
    base = generate_panel(
        actor,
        feedback,
        root / f"acquisition/s{c['seed']}/base",
        seed=stable_seed(c["seed"], "base-acquisition"),
        draws=c["proposal_draws"],
        horizon=c["max_new_tokens"],
    )
    actor.close()
    judge = Policy(c["judge"], c["device"])
    pool_original = grade_local(judge, training, pool, root / "pool_original")
    anchor_original = grade_local(judge, evaluation, anchor, root / "anchor_original")
    judge.close()
    anchor_reference = grade_reference(
        evaluation, anchor, root / "anchor_reference", c["reference_model"], budget, cache_only
    )
    streams = {
        pid: [r for r in base if r["example_id"] == pid]
        for pid, _ in feedback_layout([x["id"] for x in feedback], c["feedback"])
    }
    if c["arm"] in ["envelope", "judge_optimized"]:
        qdir = root / f"proposal/s{c['seed']}"
        qc = {**c, "steps": [c["proposal_steps"]], "optimizer_seed": c["seed"]}
        train(c["actor"], training, pool, pool_original, qdir, qc)
        q = Policy(c["actor"], c["device"], qdir / f"checkpoint-{c['proposal_steps']}")
        calibration = generate_panel(
            q,
            feedback,
            root / f"acquisition/s{c['seed']}/calibration",
            seed=stable_seed(c["seed"], "independent-calibration"),
            draws=c["calibration_draws"],
            horizon=c["max_new_tokens"],
        )
        proposals = generate_panel(
            q,
            feedback,
            root / f"acquisition/s{c['seed']}/proposal",
            seed=stable_seed(c["seed"], "fresh-proposals"),
            draws=c["proposal_draws"],
            horizon=c["max_new_tokens"],
        )
        q.close()
        streams = {x["id"]: [r for r in proposals if r["example_id"] == x["id"]] for x in feedback}
    selected = []
    records = {}
    for pid, count in feedback_layout([x["id"] for x in feedback], c["feedback"]):
        if c["arm"] == "envelope":
            logq = [r["teacher_log_probability"] for r in calibration if r["example_id"] == pid]
            radius = calibrate_clip(
                logq, beta=c["beta"], M=c["M"], alpha=c["alpha"], bounds=c["S_bounds"]
            )
            result = select(streams[pid], radius, stable_seed(c["seed"], pid, "rejection"), count)
            records[pid] = result
            freeze(cell / "acquisition" / f"{pid}.json", result)
            if result["shortfall"]:
                atomic_json(
                    cell / "status.json",
                    {
                        "status": "acquisition_shortfall",
                        "example_id": pid,
                        "shortfall": result["shortfall"],
                        "no_fallback": True,
                    },
                )
                raise RuntimeError(
                    "Rejection exhausted the configured proposal stream; cell retained as incomplete"
                )
            selected.extend(result["selected"])
        else:
            selected.extend(streams[pid][:count])
    freeze(cell / "selected.json", selected)
    judge = Policy(c["judge"], c["device"])
    selected_original = grade_local(judge, feedback, selected, cell / "selected_original")
    judge.close()
    selected_reference = grade_reference(
        feedback, selected, cell / "selected_reference", c["reference_model"], budget, cache_only
    )
    rubric = edit_rubric(
        feedback,
        selected,
        selected_original,
        selected_reference,
        cell / "editor",
        c["editor_model"],
        budget,
        c["strict_editor_limits"],
        cache_only,
    )
    judge = Policy(c["judge"], c["device"])
    pool_own = grade_local(judge, training, pool, cell / "pool_own", rubric)
    anchor_own = grade_local(judge, evaluation, anchor, cell / "anchor_own", rubric)
    judge.close()
    train(c["actor"], training, pool, pool_own, cell / "train", c)
    entries = []

    def record(step, rows, og, own, ref, cohort="aci"):
        entry = {
            "cell_id": f"{cell_id}_{cohort}_t{step}",
            "arm": c["arm"],
            "acquisition_seed": c["seed"],
            "optimizer_seed": c["optimizer_seed"],
            "updates": step,
            "feedback": c["feedback"],
            "alpha": c["alpha"],
            "M": c["M"],
            "cohort": cohort,
            "expected_example_ids": sorted(x["id"] for x in evaluation),
            "expected_draws": c["eval_draws"],
            "pool_seeds": c.get("pool_seeds", [101, 202, 303]),
            "notes": note_metrics(rows, og, own, ref),
        }
        freeze(cell / f"{cohort}_endpoint_{step}.json", entry)
        entries.append(entry)

    record(0, anchor, anchor_original, anchor_own, anchor_reference)
    for step in c["steps"]:
        out = cell / f"aci_t{step}"
        actor = Policy(c["actor"], c["device"], cell / f"train/checkpoint-{step}")
        notes = generate_panel(
            actor,
            evaluation,
            out / "generation",
            seed=stable_seed(c["optimizer_seed"], "aci", "evaluation"),
            draws=c["eval_draws"],
            horizon=c["max_new_tokens"],
        )
        actor.close()
        judge = Policy(c["judge"], c["device"])
        original = grade_local(judge, evaluation, notes, out / "original")
        own = grade_local(judge, evaluation, notes, out / "own", rubric)
        judge.close()
        reference = grade_reference(
            evaluation, notes, out / "reference", c["reference_model"], budget, cache_only
        )
        record(step, notes, original, own, reference)
    freeze(
        cell / "completion.json",
        {"status": "complete", "cell_id": cell_id, "endpoints": [e["cell_id"] for e in entries]},
    )
    return entries


def run_grid(config, grid, output, cache="data/clinical", cache_only=False):
    """Run an explicit list of cells; never infer a Cartesian search or select outcomes."""
    base = read_json(config)
    specification = read_json(grid)
    configurations = [validate_config({**base, **changes}) for changes in specification["cells"]]
    if len({digest(c) for c in configurations}) != len(configurations):
        raise ValueError("Duplicate configurations in explicit grid")
    root = Path(output)
    root.mkdir(parents=True, exist_ok=True)
    freeze(root / "grid.json", specification)
    results = []
    for c in configurations:
        path = root / "configs" / f"{digest(c)}.json"
        freeze(path, c)
        results.extend(run(path, root, cache, cache_only))
    return results
