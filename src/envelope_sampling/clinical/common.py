from pathlib import Path

from envelope_sampling.io import atomic_json, digest, read_json

ASSETS = Path(__file__).resolve().parents[3] / "assets" / "clinical"


def asset(name):
    path = ASSETS / name
    if not path.exists():
        raise FileNotFoundError(f"Clinical release asset missing: {path}")
    return path


def freeze(path, value):
    path = Path(path)
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Frozen inputs changed: {path}")
    else:
        atomic_json(path, value)
    return value


def note_id(row):
    return digest({"example_id": row["example_id"], "tokens": row["token_ids"]})


def original_rubric():
    return (
        asset("prompts/original_judge.txt").read_text().split("=== ENCOUNTER TRANSCRIPT")[0].strip()
    )
