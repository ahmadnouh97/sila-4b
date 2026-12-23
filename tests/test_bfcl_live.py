import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from sila import bfcl_live
from sila.bfcl_live import audit, load_live, score_live, verify_files
from sila.evaluation import score_examples
from sila.schemas import RawPrediction


def case(kind: str, number: str, text: str, roles=("user",), tools=1) -> dict:
    return {
        "id": f"{kind}_{number}",
        "question": [[{"role": role, "content": text} for role in roles]],
        "function": [
            {
                "name": f"tool.{i}",
                "description": "Books a room.",
                "parameters": {
                    "type": "dict",
                    "properties": {
                        "room": {"type": "dict", "description": "Room"},
                        "note": {"type": "string", "description": "Optional"},
                    },
                    "required": ["room"],
                },
            }
            for i in range(tools)
        ],
    }


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    cases = {
        "live_simple": [
            case("live_simple", "0-0-0", "Book room 5"),
            case("live_simple", "1-0-1", "Book room 5", roles=("system", "user")),
            case("live_simple", "67-31-0", "Quiero la sala 5"),
            case("live_simple", "2-0-2", "Book any room"),
        ],
        "live_multiple": [
            case("live_multiple", "0-0-0", "Book room 5 for Käärijä", tools=2),
            case("live_multiple", "1-0-1", "احجز الغرفة 5", tools=2),
            case("live_multiple", "2-0-2", "Book " + "very " * 50 + "big room"),
        ],
        "live_irrelevance": [
            case("live_irrelevance", "0-0-0", "Tell me a joke"),
            case("live_irrelevance", "1-0-1", "Tell me a joke", tools=0),
        ],
    }
    (tmp_path / "possible_answer").mkdir()
    for kind, rows in cases.items():
        text = "".join(json.dumps(row) + "\n" for row in rows)
        (tmp_path / f"BFCL_v4_{kind}.json").write_text(text, encoding="utf-8")
        if kind != "live_irrelevance":
            truth = [{"tool.0": {"room": [{"id": [5, "5"]}], "note": ["", "none"]}}]
            answers = [{"id": row["id"], "ground_truth": truth} for row in rows]
            if kind == "live_simple":
                answers[-1]["ground_truth"] = [{"tool.0": {"room": []}}]
            (tmp_path / "possible_answer" / f"BFCL_v4_{kind}.json").write_text(
                "".join(json.dumps(a) + "\n" for a in answers), encoding="utf-8"
            )
    return tmp_path


def words(example) -> int:
    return 100 * len(example.user_utterance.split())


def test_filter_keeps_every_eligible_case_and_counts_the_rest(folder: Path) -> None:
    batch, left_out = load_live(folder, prompt_tokens=words)
    assert [e.id for e in batch.examples] == [
        "live_simple_0-0-0",
        "live_multiple_0-0-0",
        "live_irrelevance_0-0-0",
    ]
    assert left_out == {
        "live_simple": {
            "not a single user message": 1,
            "not English": 1,
            "no accepted answer": 1,
        },
        "live_multiple": {"not English": 1, "prompt too long": 1},
        "live_irrelevance": {"no tools offered": 1},
    }


def test_answers_are_unwrapped_and_optional_values_left_out(folder: Path) -> None:
    first, _, last = load_live(folder, prompt_tokens=words)[0].examples
    assert (first.expected_tool_name, first.expected_arguments) == (
        "tool.0",
        {"room": {"id": 5}},
    )
    assert first.available_tools[0].parameters["type"] == "object"
    assert not last.should_call_tool and last.expected_tool_name is None


@pytest.mark.parametrize(
    "choices,answerable",
    [
        ({"room": ["", "5"]}, True),  # A required value may be given.
        ({"room": []}, False),
        ({"room": [""]}, False),
        ({"note": ["x"]}, False),
        ({"room": ["5"], "floor": ["2"]}, False),
        ({"room": ["5"], "floor": ["", "2"]}, True),
    ],
)
def test_benchmark_errors_that_no_call_can_satisfy(
    choices: dict, answerable: bool
) -> None:
    row = case("live_simple", "0-0-0", "Book room 5")
    answer = {"id": row["id"], "ground_truth": [{"tool.0": choices}]}
    assert bfcl_live._answerable(row, answer) is answerable
    if "room" in choices and answerable:
        assert bfcl_live._example(row, "live_simple", answer).expected_arguments == {
            "room": "5"
        }


def test_scores_separate_calls_no_calls_and_missed_calls(folder: Path) -> None:
    batch, _ = load_live(folder, prompt_tokens=words)
    texts = [
        '<tool_call>\n{"name": "tool.0", "arguments": {}}\n</tool_call>',
        "Which room?",
        "<tool_call>broken</tool_call>",
    ]
    rows = [
        RawPrediction(e.id, text, "m", "r", "p", {}, 0.0, 0.0)
        for e, text in zip(batch.examples, texts, strict=True)
    ]
    report = score_examples(batch.examples, rows, output_format="qwen")
    checker = {
        "ast_checker": lambda *args: {"valid": True},
        "Language": SimpleNamespace(PYTHON="python"),
    }
    scored = score_live(batch, report, checker)
    assert scored["calls"] == [1, 2]
    assert scored["missed_calls"] == [1, 2]
    assert scored["no_call"] == [0, 1]  # A broken call is not a correct refusal.


def test_audit_blocks_a_shared_prompt(folder: Path, tmp_path: Path) -> None:
    batch, _ = load_live(folder, prompt_tokens=words)
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    row = {
        "id": "x",
        "user_utterance": "book ROOM 5!",
        "available_tools": [],
        "should_call_tool": False,
    }
    for split in ("train", "validation"):
        (corpus / f"training.{split}.jsonl").write_text(json.dumps(row) + "\n")
    report = audit(corpus, batch)
    assert report["status"] == "blocked"
    assert report["result"]["blockers"]["normalized_prompts"] == ["live_simple_0-0-0"]


def test_changed_files_are_rejected(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="changed"):
        verify_files(folder)
    monkeypatch.setattr(bfcl_live, "SHA256", {})
    verify_files(folder)
