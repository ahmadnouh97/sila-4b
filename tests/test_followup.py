import json

import pytest

from sila.audit_leakage import run_audit
from sila.development import select_checkpoint, verified_checkpoint
from sila.evaluate_models import sha256
from sila.followup_data import build_splits, to_example
from sila.validate_stress_set import _check_schema, _check_value


def test_followup_is_deterministic_separate_and_schema_grounded() -> None:
    splits = build_splits()
    assert splits == build_splits()
    names = {}
    prompts = set()
    for split, rows in splits.items():
        names[split] = set()
        for row in rows:
            example = to_example(row)
            assert example.user_utterance not in prompts
            prompts.add(example.user_utterance)
            if split != "development":
                assert example.language == "ar"
            for tool in example.available_tools:
                names[split].add(tool.name)
                _check_schema(tool.parameters)
            if example.should_call_tool:
                tool = next(
                    t
                    for t in example.available_tools
                    if t.name == example.expected_tool_name
                )
                _check_value(example.expected_arguments, tool.parameters, "target")
                assert row["messages"][-1]["tool_calls"][0]["function"] == {
                    "name": tool.name,
                    "arguments": example.expected_arguments,
                }
            else:
                assert row["messages"][-1]["content"]
    assert not names["train"] & names["validation"]
    assert not names["train"] & names["development"]
    assert not names["validation"] & names["development"]
    assert {r["language"] for r in splits["development"]} == {"ar", "en"}
    assert sum(not r["should_call_tool"] for r in splits["train"]) > (
        len(splits["train"]) * 0.2
    )
    row = dict(splits["development"][0], expected_arguments={"bad": True})
    with pytest.raises(ValueError):
        to_example(row)
    modes = {tag for r in splits["development"] for tag in r["tags"]}
    assert {"outside", "unsupported", "contrast"} <= modes
    for row in splits["development"]:
        if row["tags"] == ["contrast"]:
            direct = next(
                r
                for r in splits["development"]
                if r["id"] == row["id"].replace("-contrast", "-direct")
            )
            assert (
                sum(
                    row["expected_arguments"][k] != v
                    for k, v in direct["expected_arguments"].items()
                )
                == 1
            )
    row = dict(splits["development"][0])
    row["messages"] = [row["messages"][0], {"role": "assistant", "content": "wrong"}]
    with pytest.raises(ValueError, match="target"):
        to_example(row)


def test_new_corpus_cannot_overwrite_historical_audit(tmp_path) -> None:
    with pytest.raises(ValueError, match="separate audit"):
        run_audit(data_dir=tmp_path)


def test_selection_requires_improvement_and_both_preservation_gates() -> None:
    base = {
        "ar": {"exact_tool_call_accuracy": 0.8, "negative_case_accuracy": 0.8},
        "en": {"exact_tool_call_accuracy": 0.9},
    }
    candidate = {
        "ar": {"exact_tool_call_accuracy": 0.85, "negative_case_accuracy": 0.8},
        "en": {"exact_tool_call_accuracy": 0.9},
    }
    assert select_checkpoint(base, {"checkpoint-110": candidate}) == "checkpoint-110"
    candidate["en"]["exact_tool_call_accuracy"] = 0.89
    assert select_checkpoint(base, {"checkpoint-110": candidate}) is None

    candidate["en"]["exact_tool_call_accuracy"] = 0.9
    candidate["ar"]["negative_case_accuracy"] = 0.79
    assert select_checkpoint(base, {"checkpoint-110": candidate}) is None
    candidate["ar"]["negative_case_accuracy"] = 0.8
    candidate["ar"]["exact_tool_call_accuracy"] = 0.81
    assert select_checkpoint(base, {"checkpoint-110": candidate}) is None


def test_selection_rejects_weights_changed_since_scoring(tmp_path) -> None:
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    weights = adapter / "adapter_model.safetensors"
    config = adapter / "adapter_config.json"
    weights.write_bytes(b"original")
    config.write_text("{}")
    record = {
        "adapter": str(adapter),
        "adapter_sha256": sha256(weights),
        "adapter_config_sha256": sha256(config),
    }
    (tmp_path / "run.json").write_text(json.dumps(record))
    assert verified_checkpoint(tmp_path) == record
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        verified_checkpoint(tmp_path)


def test_guarded_selection_requires_both_sets_without_diluting_old_gates() -> None:
    base = {
        "ar": {"exact_tool_call_accuracy": 0.8, "negative_case_accuracy": 0.75},
        "en": {"exact_tool_call_accuracy": 0.9, "negative_case_accuracy": 0.8},
    }
    improved = {
        "ar": {"exact_tool_call_accuracy": 0.85, "negative_case_accuracy": 1.0},
        "en": {"exact_tool_call_accuracy": 0.9, "negative_case_accuracy": 1.0},
    }
    guard_base = {
        "ar": {"exact_tool_call_accuracy": 0.9, "negative_case_accuracy": 1.0},
        "en": {"exact_tool_call_accuracy": 1.0, "negative_case_accuracy": 1.0},
    }
    from copy import deepcopy

    guarded = deepcopy(guard_base)
    kwargs = {"guard_base": guard_base, "guard_candidates": {"candidate": guarded}}
    assert select_checkpoint(base, {"candidate": improved}, **kwargs) == "candidate"
    for language in ("ar", "en"):
        for metric in ("exact_tool_call_accuracy", "negative_case_accuracy"):
            before = guarded[language][metric]
            guarded[language][metric] = before - 0.01
            assert select_checkpoint(base, {"candidate": improved}, **kwargs) is None
            guarded[language][metric] = before
    improved["en"]["exact_tool_call_accuracy"] = 0.89
    assert select_checkpoint(base, {"candidate": improved}, **kwargs) is None
    with pytest.raises(ValueError, match="paired"):
        select_checkpoint(base, {"candidate": improved}, guard_base=guard_base)


def test_guarded_cli_writes_new_destination_and_requires_quality_review(
    tmp_path, monkeypatch
) -> None:
    from sila.development import main

    weights = tmp_path / "adapter"
    weights.mkdir()
    (weights / "adapter_model.safetensors").write_bytes(b"weights")
    (weights / "adapter_config.json").write_text("{}")
    identity = {
        "adapter": str(weights),
        "adapter_sha256": sha256(weights / "adapter_model.safetensors"),
        "adapter_config_sha256": sha256(weights / "adapter_config.json"),
    }
    for name, rate, is_base in (
        ("base", 0.8, True),
        ("candidate", 0.9, False),
        ("guard-base", 0.9, True),
        ("guard-candidate", 0.9, False),
    ):
        folder = tmp_path / name
        folder.mkdir()
        summary = {
            "adapter": None if is_base else str(weights),
            "settings": {"data_sha256": "guard" if "guard" in name else "main"},
            "ar": {"exact_tool_call_accuracy": rate, "negative_case_accuracy": 1.0},
            "en": {"exact_tool_call_accuracy": 1.0, "negative_case_accuracy": 1.0},
        }
        (folder / "summary.json").write_text(json.dumps(summary))
        (folder / "hardware.json").write_text('{"gpu": "fixture"}')
        record = (
            dict(summary["settings"], adapter=None)
            if is_base
            else {**summary["settings"], **identity}
        )
        (folder / "run.json").write_text(json.dumps(record))
    output = tmp_path / "selection"
    monkeypatch.setattr(
        "sys.argv",
        [
            "development",
            "--output-dir",
            str(output),
            "--reference",
            str(tmp_path / "base"),
            "--select",
            str(tmp_path / "candidate"),
            "--guard-base",
            str(tmp_path / "guard-base"),
            "--guard-results",
            str(tmp_path / "guard-candidate"),
        ],
    )
    original = (tmp_path / "base/summary.json").read_bytes()
    main()
    result = json.loads((output / "selection.json").read_text())
    assert result["selected_adapter"] == str(weights)
    assert result["requires_response_quality_review"] is True
    assert result["promote_to_final_evaluation"] is False
    assert (tmp_path / "base/summary.json").read_bytes() == original
    changed = dict(identity, data_sha256="different")
    (tmp_path / "guard-candidate/run.json").write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="run record"):
        main()
    changed = dict(identity, adapter_config_sha256="changed")
    (tmp_path / "guard-candidate/run.json").write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="changed"):
        main()
