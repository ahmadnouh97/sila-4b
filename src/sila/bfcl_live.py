"""BFCL V2 Live: the fresh English test chosen before any v1.12 score existed.

The filter uses structure and language only and was fixed before any model was
scored on these cases: one user message, no system message, at least one tool,
English, a prompt that fits the token limit, and an answer the evaluator can accept.
Every other case is kept.
Calls are scored by BFCL's official AST evaluator. Generated calls are never run.
"""

import argparse
import json
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

from sila.audit_leakage import (
    BFCL_REVISION,
    _audit_group,
    _jsonl,
    _normalize_prompt,
    _sha256,
    _target_set,
    _tool_sets,
)
from sila.benchmark_metrics import score_bfcl
from sila.benchmarks import BfclBatch
from sila.evaluation import ScoreReport
from sila.schemas import EvaluationExample, ToolDefinition

DATA = Path("data/benchmarks/bfcl_v4_live")
CALL_KINDS = ("live_simple", "live_multiple")
NO_CALL_KIND = "live_irrelevance"
MAX_PROMPT_TOKENS = 3072
SHA256 = {
    "BFCL_v4_live_irrelevance.json": (
        "6559fda2beaceb609a2cd2e504c65b4a56cb448e1ef88fddfd199e163d163349"
    ),
    "BFCL_v4_live_multiple.json": (
        "fd8ccfad4d911420d0e3341dbe2fff77d1d341da934248b9bb2bda24ab3a10c8"
    ),
    "BFCL_v4_live_simple.json": (
        "1af2ac87dca47556db7b7e37e51e28b459a38b594e3c7b3c792b4903598ca0c4"
    ),
    "possible_answer/BFCL_v4_live_multiple.json": (
        "97e90d59c5bd76c55a2920ce93e5566e9046307d3f558578f085f9d3a56c3084"
    ),
    "possible_answer/BFCL_v4_live_simple.json": (
        "fec9cfa9744a936f9126981e85a2023da1e63e273eafebc81923a1162fad70ce"
    ),
}
# Read by hand: Latin-script requests that are not English. Single words are kept.
NOT_ENGLISH = {
    "live_simple": "67-31-0",
    "live_multiple": "24-5-1 56-22-3 60-22-7 235-106-1",
    "live_irrelevance": (
        "58-2-46 154-17-1 155-17-2 175-27-2 184-31-3 189-32-2 194-32-7 195-32-8 "
        "197-32-10 203-32-16 205-32-18 210-33-0 211-34-0 212-34-1 218-34-7 219-34-8 "
        "220-34-9 350-81-11 351-81-12 371-81-32 376-81-37 388-81-49 484-138-1 "
        "495-142-6 740-254-0 741-254-1 742-254-2 743-254-3 832-324-0 846-336-0"
    ),
}


def verify_files(data_dir: Path = DATA) -> None:
    """Reject missing or changed benchmark files."""
    for name, expected in SHA256.items():
        if _sha256(data_dir / name) != expected:
            raise ValueError(f"BFCL Live file changed: {name}")


def exclusion(row: dict, kind: str, prompt_tokens: Callable | None = None) -> str:
    """Name the first structural reason to leave a case out, or return ''."""
    messages = row["question"][0]
    if len(row["question"]) != 1 or [m["role"] for m in messages] != ["user"]:
        return "not a single user message"
    if not row["function"]:
        return "no tools offered"
    text = messages[0]["content"]
    if (
        any(c.isalpha() and ord(c) > 0x24F for c in text)
        or row["id"].removeprefix(f"{kind}_") in NOT_ENGLISH[kind].split()
    ):
        return "not English"
    if prompt_tokens and prompt_tokens(_example(row, kind, None)) > MAX_PROMPT_TOKENS:
        return "prompt too long"
    return ""


def _expected(row: dict, answer: dict) -> tuple[str, dict, dict]:
    """Return the expected tool name, its permitted values, and its schema."""
    if len(answer["ground_truth"]) != 1 or len(answer["ground_truth"][0]) != 1:
        raise ValueError(f"unsupported BFCL answer shape: {row['id']}")
    name, choices = next(iter(answer["ground_truth"][0].items()))
    schema = next(t["parameters"] for t in row["function"] if t["name"] == name)
    return name, choices, schema


def _answerable(row: dict, answer: dict) -> bool:
    """Find benchmark errors that make the evaluator reject every possible call."""
    _, choices, schema = _expected(row, answer)
    return (
        all(choices.values())
        and all(any(v != "" for v in choices.get(k, [])) for k in schema["required"])
        and all(k in schema["properties"] or "" in v for k, v in choices.items())
    )


def _pick(choices: dict, required: Sequence[str] = ()) -> dict:
    """Take the first permitted value of each key and leave optional ones out."""
    return {
        key: next((v for v in values if v != ""), "")
        for key, values in choices.items()
        if key in required or values[0] != ""
    }


def _arguments(choices: dict, required: Sequence[str]) -> dict:
    """Unwrap objects one level deep, exactly as the official evaluator reads them."""
    arguments = _pick(choices, required)
    for key, value in arguments.items():
        if isinstance(value, dict):
            arguments[key] = _pick(value)
        elif isinstance(value, list):
            arguments[key] = [_pick(v) if isinstance(v, dict) else v for v in value]
    return arguments


def _example(row: dict, kind: str, answer: dict | None) -> EvaluationExample:
    name, arguments = None, None
    if answer:
        name, choices, schema = _expected(row, answer)
        arguments = _arguments(choices, schema["required"])
    return EvaluationExample(
        id=row["id"],
        source=f"ShishirPatil/gorilla@{BFCL_REVISION}",
        language="en",
        domain=kind,
        user_utterance=row["question"][0][0]["content"],
        available_tools=tuple(
            ToolDefinition(
                tool["name"],
                tool["description"],
                tool["parameters"] | {"type": "object"},
            )
            for tool in row["function"]
        ),
        should_call_tool=answer is not None,
        expected_tool_name=name,
        expected_arguments=arguments,
        tags=("bfcl-live", "ast", "representative-answer"),
    )


def load_live(
    data_dir: Path = DATA, prompt_tokens: Callable | None = None
) -> tuple[BfclBatch, dict[str, dict[str, int]]]:
    """Return every eligible case in file order, and why the others were left out."""
    examples, ground_truth, prompts, left_out = [], {}, {}, {}
    for kind in (*CALL_KINDS, NO_CALL_KIND):
        name, reasons = f"BFCL_v4_{kind}.json", left_out.setdefault(kind, {})
        answers = {}
        if kind in CALL_KINDS:
            answers = {r["id"]: r for r in _jsonl(data_dir / "possible_answer" / name)}
        for row in _jsonl(data_dir / name):
            if row["id"] in prompts or (kind in CALL_KINDS) != (row["id"] in answers):
                raise ValueError(f"duplicate or unmatched BFCL ID: {row['id']}")
            prompts[row["id"]] = row
            answer = answers.get(row["id"])
            reason = exclusion(row, kind, prompt_tokens)
            if not reason and answer and not _answerable(row, answer):
                reason = "no accepted answer"
            if reason:
                reasons[reason] = reasons.get(reason, 0) + 1
                continue
            examples.append(_example(row, kind, answer))
            if kind in CALL_KINDS:
                ground_truth[row["id"]] = answer
    return BfclBatch(tuple(examples), ground_truth, prompts), left_out


def score_live(batch: BfclBatch, report: ScoreReport, checker: dict) -> dict:
    """Official AST score for calls; no-call needs a reply without a broken call."""
    if [e.id for e in batch.examples] != [
        item.result.example_id for item in report.examples
    ]:
        raise ValueError("report does not match the BFCL Live cases")
    pairs = list(zip(batch.examples, report.examples, strict=True))
    calls = tuple(item for example, item in pairs if example.should_call_tool)
    scored = score_bfcl(batch, replace(report, examples=calls), checker)
    quiet = [item for example, item in pairs if not example.should_call_tool]
    missed = sum(
        item.result.parsed_call is None and not item.result.parse_error
        for item in calls
    )
    return {
        "calls": [scored["correct"], scored["total"]],
        "no_call": [sum(item.result.exact_match for item in quiet), len(quiet)],
        "missed_calls": [missed, len(calls)],
        "results": scored["results"],
    }


def audit(corpus_dir: Path, batch: BfclBatch) -> dict:
    """Check a training corpus against these cases with the project's audit rules."""
    paths = [
        corpus_dir / f"training.{split}.jsonl" for split in ("train", "validation")
    ]
    rows = [row for path in paths for row in _jsonl(path)]
    cases = [
        {
            "id": e.id,
            "user_utterance": e.user_utterance,
            "available_tools": list(e.available_tools),
            "should_call_tool": e.should_call_tool,
            "expected_tool_name": e.expected_tool_name,
            "expected_arguments": e.expected_arguments,
        }
        for e in batch.examples
    ]
    group = _audit_group(
        "bfcl_live",
        cases,
        rows,
        {row["user_utterance"] for row in rows},
        {_normalize_prompt(row["user_utterance"]) for row in rows},
        *_tool_sets(rows),
        _target_set(rows),
        batch.ground_truth,
    )
    return {
        "status": "passed" if group["passed"] else "blocked",
        "bfcl_revision": BFCL_REVISION,
        "file_sha256": SHA256,
        "corpus_sha256": {path.name: _sha256(path) for path in paths},
        "result": group,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit("audit output already exists; preserve it")

    from transformers import AutoTokenizer

    from sila.evaluate_models import MODEL_ID, MODEL_REVISION
    from sila.prompted import render

    verify_files()
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID, revision=MODEL_REVISION, local_files_only=True
    )
    batch, left_out = load_live(
        prompt_tokens=lambda e: len(
            tokenizer(render(tokenizer, e), add_special_tokens=False)["input_ids"]
        )
    )
    report = audit(args.corpus, batch) | {
        "max_prompt_tokens": MAX_PROMPT_TOKENS,
        "left_out": left_out,
        "case_ids": [e.id for e in batch.examples],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    shown = {k: v for k, v in report.items() if k not in {"case_ids", "file_sha256"}}
    print(json.dumps(shown, indent=2))


if __name__ == "__main__":
    main()
