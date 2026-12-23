"""Acceptance rule for v1.12: the v1.11 gate plus a limit on unnecessary questions.

A missed call is a case that needs a tool call but got a reply without one. The
reference is the better of the plain and the prompted base for every number,
because the system prompt itself makes the base ask more questions.
"""

import argparse
import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from sila import prompted
from sila.evaluate_models import MODEL_ID, MODEL_REVISION, sha256
from sila.schemas import EvaluationExample

DATA = Path("data/followup-v1.12")
OUTPUT = Path("outputs/development-v1.12")
OLDER = ("v111", "v18", "v110")
OLDER_BASE = {
    "v111": Path("outputs/development-v1.11/base-prompt.raw.jsonl"),
    "v18": Path("outputs/development-system-prompt/regression.raw.jsonl"),
    "v110": Path("outputs/development-system-prompt/fresh.raw.jsonl"),
}
OLDER_PLAIN = Path("outputs/development-v1.11/base.raw.jsonl")
LANGUAGES = ("ar", "en")
SLACK = 0.02 + 1e-12


def missed_calls(examples: Sequence[EvaluationExample], rows: Sequence[dict]) -> dict:
    """Count needed calls that were answered without any attempt to call."""
    if [e.id for e in examples] != [r["example_id"] for r in rows]:
        raise ValueError("responses do not match the examples")
    counts = {language: [0, 0] for language in LANGUAGES}
    for example, row in zip(examples, rows, strict=True):
        if example.should_call_tool:
            cell = counts[example.language]
            cell[0] += "<tool_call>" not in row["generated_text"]
            cell[1] += 1
    return counts


def measure(examples: Sequence[EvaluationExample], rows: Sequence[dict]) -> dict:
    return {
        "counts": prompted.tally(examples, rows),
        "missed": missed_calls(examples, rows),
    }


def best(first: dict, second: dict) -> dict:
    """Keep the harder target for each number: more correct, fewer missed."""
    return {
        "counts": {
            m: max(first["counts"][m], second["counts"][m]) for m in prompted.METRICS
        },
        "missed": {x: min(first["missed"][x], second["missed"][x]) for x in LANGUAGES},
    }


def pool(*parts: dict) -> dict:
    return {
        "counts": prompted.add_counts(*(p["counts"] for p in parts)),
        "missed": {
            x: [sum(p["missed"][x][i] for p in parts) for i in (0, 1)]
            for x in LANGUAGES
        },
    }


def gate(reference: dict, candidate: dict, old: dict, old_candidate: dict) -> dict:
    """Apply the v1.11 rule, then allow at most 2 points more missed calls."""
    criteria = prompted.gate(
        reference["counts"],
        candidate["counts"],
        old["counts"],
        old_candidate["counts"],
    )["criteria"]
    for name, a, b in (
        ("new_set", reference, candidate),
        ("older", old, old_candidate),
    ):
        for language in LANGUAGES:
            (was, total), (now, cases) = a["missed"][language], b["missed"][language]
            if total != cases:
                raise ValueError("reference and candidate used different cases")
            criteria[f"{name}_{language}_missed_calls_limited"] = (
                now - was
            ) / total <= SLACK
    return {"criteria": criteria, "passed": all(criteria.values())}


def _load() -> dict:
    prompted.DEVELOPMENT_SETS.setdefault("v112", DATA / "development.jsonl")
    return prompted.load_sets(["v112", *OLDER])[0]


def freeze() -> dict:
    """Write the target once, from finished base scores and before any training."""
    from transformers import AutoTokenizer

    target = OUTPUT / "gate.json"
    if target.exists():
        raise RuntimeError("the v1.12 target is already frozen")
    if Path("outputs/qwen3-4b-arabic-qlora-v1.12").exists():
        raise RuntimeError("training output exists; the target must come first")
    sets = _load()
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, local_files_only=True
    )
    measured = {}
    for name, with_prompt in (("base", False), ("base-prompt", True)):
        rows = prompted.read_jsonl(OUTPUT / name / "v112" / "responses.raw.jsonl")
        for example, row in zip(sets["v112"], rows, strict=True):
            text = prompted.render(tokenizer, example, with_prompt)
            if hashlib.sha256(text.encode()).hexdigest() != row["prompt_sha256"]:
                raise ValueError(f"{name} was scored with another prompt: {example.id}")
        measured[name] = measure(sets["v112"], rows)
    older = {
        name: measure(sets[name], prompted.read_jsonl(path))
        for name, path in OLDER_BASE.items()
    }
    plain = measure(sets["v111"], prompted.read_jsonl(OLDER_PLAIN))
    older["v111"] = best(older["v111"], plain)
    record = {
        "frozen_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "development_sha256": sha256(DATA / "development.jsonl"),
        "system_prompt_sha256": prompted.SYSTEM_PROMPT_SHA256,
        "rule": "sila.gate_v112.gate",
        "rule_sha256": sha256(Path(__file__)),
        "checkpoint_choice": "among passing checkpoints, most Arabic exact calls on "
        "v112; ties go to fewer missed calls, then the earlier checkpoint",
        "reference": best(measured["base"], measured["base-prompt"]),
        "reference_note": "per number, the better of the plain and prompted base",
        "reference_older_sets": pool(*older.values()),
        "plain_base": measured["base"],
        "prompted_base": measured["base-prompt"],
    }
    target.write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def check(folder: Path) -> dict:
    """Judge one checkpoint from its saved responses on all four sets."""
    frozen = json.loads((OUTPUT / "gate.json").read_text(encoding="utf-8"))
    if frozen["development_sha256"] != sha256(DATA / "development.jsonl"):
        raise ValueError("the target was frozen for a different development set")
    scores = {
        name: measure(
            examples, prompted.read_jsonl(folder / name / "responses.raw.jsonl")
        )
        for name, examples in _load().items()
    }
    older = pool(*(scores[name] for name in OLDER))
    result = gate(
        frozen["reference"], scores["v112"], frozen["reference_older_sets"], older
    )
    return result | {"candidate": scores["v112"], "candidate_older_sets": older}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--freeze", action="store_true")
    action.add_argument("--check", type=Path, metavar="CHECKPOINT_SCORES")
    args = parser.parse_args()
    print(json.dumps(freeze() if args.freeze else check(args.check), indent=2))


if __name__ == "__main__":
    main()
