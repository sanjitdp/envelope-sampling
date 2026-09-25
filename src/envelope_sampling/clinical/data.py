import hashlib
from pathlib import Path
from urllib.request import urlopen

from envelope_sampling.io import digest, read_json

from .common import asset, freeze


def fetch(repository, revision, relative, directory, expected_sha256=None):
    path = Path(directory) / repository / revision / relative
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/{repository}/{revision}/{relative}"
        with urlopen(url, timeout=120) as response:
            data = response.read()
        if expected_sha256 and hashlib.sha256(data).hexdigest() != expected_sha256:
            raise ValueError("Pinned source hash mismatch")
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_bytes(data)
        temporary.replace(path)
    if expected_sha256 and hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError("Cached source hash mismatch")
    return path


def example(transcript, identifier, source):
    return {
        "id": identifier,
        "transcript": transcript,
        "source": source,
        "messages": [
            {
                "role": "user",
                "content": asset("prompts/scribe.txt").read_text().format(dialogue=transcript),
            }
        ],
    }


def prepare_aci(output, cache):
    spec = read_json(asset("split.json"))
    source = fetch(spec["repository"], spec["revision"], spec["file"], cache, spec["sha256"])
    records = read_json(source)["data"]
    by_id = {digest(r["src"]): r["src"] for r in records}
    train, evaluation = spec["training_ids"], spec["evaluation_ids"]
    if set(train) & set(evaluation) or len(train) != 16 or len(evaluation) != 16:
        raise ValueError("Require disjoint 16-encounter panels")
    panels = {
        name: [example(by_id[key], key, f"{spec['repository']}@{spec['revision']}") for key in ids]
        for name, ids in [
            ("training", train),
            ("evaluation", evaluation),
            ("feedback", spec["feedback_ids"]),
        ]
    }
    for name, rows in panels.items():
        freeze(Path(output) / f"{name}.json", rows)
    freeze(Path(output) / "source.json", spec)
    return panels
