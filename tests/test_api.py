import json

import pytest

from envelope_sampling import api

SCHEMA = {
    "type": "object",
    "properties": {"score": {"type": "number"}},
    "required": ["score"],
    "additionalProperties": False,
}


def response(score=0.7, model="test-model"):
    return {
        "model": model,
        "status": "completed",
        "usage": {"input_tokens": 10},
        "output": [
            {
                "type": "message",
                "content": [{"type": "output_text", "text": json.dumps({"score": score})}],
            }
        ],
    }


def test_cache_is_bound_to_request_and_needs_no_credentials(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-key")
    monkeypatch.setattr(api, "_post", lambda *args: calls.append(args[1]) or response())
    budget = api.RequestBudget(tmp_path / "budget.json", 1)
    result = api.call_structured(
        "note", SCHEMA, tmp_path / "call", model="test-model", budget=budget
    )
    monkeypatch.delenv("OPENAI_API_KEY")
    assert (
        api.call_structured("note", SCHEMA, tmp_path / "call", model="test-model", cache_only=True)
        == result
    )
    assert calls == ["responses"]
    with pytest.raises(ValueError, match="changed"):
        api.call_structured("different note", SCHEMA, tmp_path / "call", model="test-model")


def test_invalid_response_consumes_attempt_and_cannot_escape_cap(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-key")
    monkeypatch.setattr(
        api, "_post", lambda *args: calls.append(args[1]) or response(model="wrong-model")
    )
    options = dict(
        model="test-model", max_attempts=2, budget=api.RequestBudget(tmp_path / "budget.json", 2)
    )
    with pytest.raises(RuntimeError, match="exhausted"):
        api.call_structured("note", SCHEMA, tmp_path / "call", **options)
    with pytest.raises(RuntimeError, match="exhausted"):
        api.call_structured("note", SCHEMA, tmp_path / "call", **options)
    assert calls == ["responses", "responses"]
    assert len(json.loads((tmp_path / "budget.json").read_text())) == 2


def test_input_cap_blocks_generation(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-key")
    monkeypatch.setattr(api, "_post", lambda *args: calls.append(args[1]) or {"input_tokens": 101})
    with pytest.raises(ValueError, match="limit"):
        api.call_structured(
            "note", SCHEMA, tmp_path / "call", model="test-model", max_input_tokens=100
        )
    assert calls == ["responses/input_tokens"]


def test_paid_response_recovered_after_outer_commit_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-key")
    monkeypatch.setattr(api, "_post", lambda *args: response())
    directory = tmp_path / "call"
    api.call_structured("note", SCHEMA, directory, model="test-model", max_attempts=1)
    (directory / "complete.json").unlink()
    monkeypatch.delenv("OPENAI_API_KEY")
    assert (
        api.call_structured("note", SCHEMA, directory, model="test-model", max_attempts=1)["data"][
            "score"
        ]
        == 0.7
    )


def test_global_budget_is_shared_across_output_directories(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-key")
    monkeypatch.setattr(api, "_post", lambda *args: calls.append(args[1]) or response())
    budget = api.RequestBudget(tmp_path / "budget.json", 1)
    api.call_structured("one", SCHEMA, tmp_path / "one", model="test-model", budget=budget)
    with pytest.raises(RuntimeError, match="limit reached"):
        api.call_structured("two", SCHEMA, tmp_path / "two", model="test-model", budget=budget)
    assert len(calls) == 1


@pytest.mark.parametrize("damage", ["missing_marker", "changed_attempt"])
def test_cache_rejects_missing_or_inconsistent_provenance(tmp_path, monkeypatch, damage):
    monkeypatch.setenv("OPENAI_API_KEY", "test-only-key")
    monkeypatch.setattr(api, "_post", lambda *args: response())
    directory = tmp_path / "call"
    api.call_structured("original prompt", SCHEMA, directory, model="test-model")
    if damage == "missing_marker":
        (directory / "identity.json").unlink()
    else:
        path = directory / "attempt-001" / "request.json"
        value = json.loads(path.read_text())
        value["request_sha256"] = "different"
        path.write_text(json.dumps(value))
    monkeypatch.delenv("OPENAI_API_KEY")
    with pytest.raises(ValueError, match="identity"):
        api.call_structured(
            "original prompt", SCHEMA, directory, model="test-model", cache_only=True
        )
