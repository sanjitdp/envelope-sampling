import fcntl
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from envelope_sampling.io import atomic_json, file_sha256, read_json, stable_seed


def cell_id(spec):
    return f"{stable_seed(*spec):016x}"


@contextmanager
def run_directory(output, config, modules):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        sources = {Path(module.__file__).name: file_sha256(module.__file__) for module in modules}
        manifest = {"config": config, "source_sha256": sources, "numpy": np.__version__}
        path = output / "manifest.json"
        if path.exists() and read_json(path) != manifest:
            raise ValueError("Existing output has a different configuration or implementation")
        if not path.exists():
            atomic_json(path, manifest)
        (output / "cells").mkdir(exist_ok=True)
        yield output


def completed_cell(path):
    receipt = path.with_suffix(".json")
    if not receipt.exists():
        return None
    meta = read_json(receipt)
    if not path.exists() or file_sha256(path) != meta["arrays_sha256"]:
        raise ValueError(f"Missing or changed result array: {path}")
    return meta


def save_cell(path, arrays, metadata):
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)
    atomic_json(path.with_suffix(".json"), metadata | {"arrays_sha256": file_sha256(path)})


def finish(output, count, expected, names):
    atomic_json(
        output / "completion.json",
        {
            "status": "complete" if count == expected else "partial",
            "completed_cells": count,
            "expected_cells": expected,
            "files_sha256": {name: file_sha256(output / name) for name in names},
        },
    )
