import json
from pathlib import Path

import pytest

from sila.followup_data import to_example
from sila.prompted import SYSTEM_PROMPT, SYSTEM_PROMPT_SHA256, gate, render, tally

NOTEBOOK = Path(__file__).parents[1] / "notebooks/train_qwen_qlora_v111.ipynb"


class FakeTokenizer:
    def apply_chat_template(self, messages, *, tools, **_) -> str:
        names = ",".join(t["function"]["name"] for t in tools)
        system = "".join(
            m["content"] + "\n\n" for m in messages if m["role"] == "system"
        )
        return f"<s>{system}tools:{names}</s>{messages[-1]['content']}"


def row(identifier: str, call: bool) -> dict:
    tool = {
        "name": "set_lamp",
        "description": "Set a lamp.",
        "parameters": {
            "type": "object",
            "properties": {"level": {"type": "integer", "description": "Level"}},
            "required": ["level"],
            "additionalProperties": False,
        },
    }
    arguments = {"level": 3} if call else None
    reply = (
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": "set_lamp", "arguments": arguments},
                }
            ],
        }
        if call
        else {"role": "assistant", "content": "ما المستوى؟"}
    )
    return {
        "id": identifier,
        "language": "ar",
        "dialect": "msa",
        "domain": "set_lamp",
        "split": "development",
        "tags": ["direct"],
        "user_utterance": "اضبط المصباح",
        "available_tools": [tool],
        "should_call_tool": call,
        "expected_tool_name": "set_lamp" if call else None,
        "expected_arguments": arguments,
        "missing_argument": None if call else "level",
        "review_status": "ai_reviewed",
        "messages": [{"role": "user", "content": "اضبط المصباح"}, reply],
    }


def counts(ar_call=40, ar_no=30, en_call=45, en_no=30) -> dict:
    values = (ar_call, ar_no, en_call, en_no)
    names = ("ar_call", "ar_no_call", "en_call", "en_no_call")
    return {name: [value, 50] for name, value in zip(names, values)}


def test_prompt_is_pinned_and_only_adds_the_system_block() -> None:
    import hashlib

    assert hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest() == SYSTEM_PROMPT_SHA256
    example = to_example(row("a", True))
    plain = render(FakeTokenizer(), example, prompted=False)
    assert SYSTEM_PROMPT not in plain
    assert render(FakeTokenizer(), example) == plain.replace(
        "<s>", f"<s>{SYSTEM_PROMPT}\n\n"
    )


def test_tally_counts_exact_calls_and_plain_replies() -> None:
    examples = [to_example(row("a", True)), to_example(row("b", False))]
    call = '<tool_call>\n{"name": "set_lamp", "arguments": {"level": 3}}\n</tool_call>'
    rows = [
        {"example_id": "a", "generated_text": call},
        {"example_id": "b", "generated_text": "ما المستوى المطلوب؟"},
    ]
    assert tally(examples, rows)["ar_call"] == [1, 1]
    assert tally(examples, rows)["ar_no_call"] == [1, 1]
    rows[1]["generated_text"] = call
    assert tally(examples, rows)["ar_no_call"] == [0, 1]
    with pytest.raises(ValueError, match="do not match"):
        tally(examples, rows[::-1])


def test_gate_requires_arabic_gain_without_regressions() -> None:
    base = counts()
    assert not gate(base, base, base, base)["passed"]
    assert gate(base, counts(ar_call=43), base, base)["passed"]
    assert gate(base, counts(ar_call=43, en_call=44), base, base)["passed"]
    assert not gate(base, counts(ar_call=43, en_call=43), base, base)["passed"]
    assert not gate(base, counts(ar_call=43, ar_no=29), base, base)["passed"]
    assert not gate(base, counts(ar_call=43), base, counts(en_call=43))["passed"]
    smaller = {**base, "en_call": [45, 60]}
    with pytest.raises(ValueError, match="different cases"):
        gate(base, smaller, base, base)


def cells() -> list[str]:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]


@pytest.mark.parametrize("value,expected", [(None, False), ("1", False), ("v1.11", 1)])
def test_notebook_setup_is_disabled_by_default_and_preserves_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, value: str | None, expected: bool
) -> None:
    (tmp_path / "README.md").touch()
    python = tmp_path / ".venv/Scripts/python.exe"
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.setattr("sys.executable", str(python))
    monkeypatch.setattr("sys.path", [])
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SILA_TRAINING_AUTHORIZED", raising=False)
    if value:
        monkeypatch.setenv("SILA_TRAINING_AUTHORIZED", value)
    namespace: dict = {}
    exec(cells()[0], namespace)
    assert namespace["TRAINING_AUTHORIZED"] == bool(expected)
    output = tmp_path / "outputs/qwen3-4b-arabic-qlora-v1.11"
    output.mkdir(parents=True)
    (output / "run.json").write_text("saved run", encoding="utf-8")
    with pytest.raises(RuntimeError, match="preserve it"):
        exec(cells()[0], {})
    assert (output / "run.json").read_text(encoding="utf-8") == "saved run"


def test_notebook_refuses_loading_and_training_without_authorization() -> None:
    guarded = [
        c
        for c in cells()
        if "AutoModelForCausalLM.from_pretrained(" in c or "trainer.train(" in c
    ]
    assert len(guarded) == 2
    for cell in guarded:
        with pytest.raises(RuntimeError, match="explicitly authorized"):
            exec(cell, {"TRAINING_AUTHORIZED": False})
