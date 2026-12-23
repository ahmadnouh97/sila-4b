from types import SimpleNamespace

import pytest

from sila.gate_v112 import best, gate, missed_calls, pool


def scores(ar_call=50, ar_quiet=40, en_call=80, en_quiet=40, missed=(1, 0)) -> dict:
    return {
        "counts": {
            "ar_call": [ar_call, 100],
            "ar_no_call": [ar_quiet, 50],
            "en_call": [en_call, 100],
            "en_no_call": [en_quiet, 50],
        },
        "missed": {"ar": [missed[0], 100], "en": [missed[1], 100]},
    }


def test_better_scores_do_not_excuse_unnecessary_questions() -> None:
    reference = scores()
    good = scores(ar_call=80, en_call=90)
    assert gate(reference, good, reference, reference)["passed"]
    # v1.11's pattern: every accuracy number rises while English questions rise too.
    asks = scores(ar_call=80, en_call=90, missed=(1, 6))
    result = gate(reference, asks, reference, reference)
    assert not result["passed"]
    assert [k for k, ok in result["criteria"].items() if not ok] == [
        "new_set_en_missed_calls_limited"
    ]


@pytest.mark.parametrize("extra,passed", [(2, True), (3, False)])
def test_missed_call_limit_is_two_points_on_every_set(extra: int, passed: bool) -> None:
    reference, good = scores(), scores(ar_call=80)
    more = scores(ar_call=80, missed=(1 + extra, 0))
    assert gate(reference, more, reference, reference)["passed"] is passed
    old = scores(missed=(1, extra))
    assert gate(reference, good, reference, old)["passed"] is passed


def test_gate_keeps_the_v111_rule_and_rejects_different_cases() -> None:
    reference = scores()
    assert not gate(reference, scores(ar_call=52), reference, reference)["passed"]
    assert not gate(reference, scores(ar_call=80, en_call=77), reference, reference)[
        "passed"
    ]
    other = scores(ar_call=80)
    other["missed"]["en"][1] = 99
    with pytest.raises(ValueError, match="different cases"):
        gate(reference, other, reference, reference)


def test_reference_takes_the_harder_target_for_each_number() -> None:
    target = best(scores(ar_call=60, missed=(5, 6)), scores(en_call=85, missed=(2, 9)))
    assert target["counts"]["ar_call"] == [60, 100]
    assert target["counts"]["en_call"] == [85, 100]
    assert target["missed"] == {"ar": [2, 100], "en": [6, 100]}
    assert pool(target, scores())["missed"]["ar"] == [3, 200]


def test_missed_calls_ignore_attempts_and_no_call_cases() -> None:
    examples = [
        SimpleNamespace(id=str(i), language=language, should_call_tool=needed)
        for i, (language, needed) in enumerate(
            [("ar", True), ("ar", True), ("en", True), ("en", False)]
        )
    ]
    texts = ["ما التاريخ؟", '<tool_call>\n{"name": "x"}\n</tool_call>', "Which?", "No."]
    rows = [
        {"example_id": str(i), "generated_text": text} for i, text in enumerate(texts)
    ]
    assert missed_calls(examples, rows) == {"ar": [1, 2], "en": [1, 1]}
    with pytest.raises(ValueError, match="do not match"):
        missed_calls(examples, rows[:-1])
