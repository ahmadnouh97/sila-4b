"""Labels are re-derived from prompt text here, not read back from the generator."""

import random
import re
from collections import Counter, defaultdict
from datetime import date, timedelta

import pytest

from sila.followup_data import to_example
from sila.followup_v111 import CALLS, COUNTS, NO_CALLS, build_split, write_corpus
from sila.followup_v111_text import (
    arabic_words,
    count_phrase,
    date_phrase,
    english_words,
    minutes_phrase,
)
from sila.followup_v111_tools import SPLITS

RELATIVE_EN = {
    "the day after tomorrow": 2,
    "tomorrow": 1,
    "two weeks from today": 14,
    "a week from today": 7,
    "the day before yesterday": -2,
    "yesterday": -1,
    "a week ago": -7,
}


@pytest.fixture(scope="module")
def corpus() -> dict[str, list[dict]]:
    seen: set[str] = set()
    return {split: build_split(split, seen) for split in SPLITS}


def test_splits_are_sized_valid_and_independent(corpus: dict) -> None:
    prompts, ids = [], []
    for split, rows in corpus.items():
        by_language = Counter(r["language"] for r in rows)
        assert by_language == COUNTS[split]
        for row in rows:
            to_example(row)
            prompts.append(" ".join(row["user_utterance"].split()))
            ids.append(row["id"])
            offered = {t["name"] for t in row["available_tools"]}
            assert offered <= {t.name for t in SPLITS[split]}
            assert 1 <= len(offered) <= 4
    assert len(set(prompts)) == len(prompts)
    assert len(set(ids)) == len(ids)
    names = [{t.name for t in tools} for tools in SPLITS.values()]
    assert not (names[0] & names[1] or names[0] & names[2] or names[1] & names[2])


def test_labels_follow_the_category_and_mix(corpus: dict) -> None:
    for rows in corpus.values():
        for row in rows:
            assert row["should_call_tool"] == (row["tags"][0] in CALLS)
    train = corpus["train"]
    assert sum(r["should_call_tool"] for r in train) / len(train) == 0.68
    assert {r["tags"][0] for r in train} == CALLS.keys() | NO_CALLS.keys()
    dialects = Counter(r["dialect"] for r in train if r["language"] == "ar")
    assert len(dialects) == 6 and min(dialects.values()) >= 600


def test_prompts_never_name_parameters_or_enum_codes(corpus: dict) -> None:
    for rows in corpus.values():
        for row in rows:
            if row["tags"] == ["describe_tool"]:
                continue  # these questions name the tool itself on purpose
            for tool in row["available_tools"]:
                for key, prop in tool["parameters"]["properties"].items():
                    if "_" in key:
                        assert key not in row["user_utterance"]
                    for code in prop.get("enum", ()):
                        if re.fullmatch("[A-Z][0-9]", code):
                            assert not re.search(
                                rf"\b{code}\b", row["user_utterance"]
                            ), row["id"]


def test_opaque_codes_are_explained_and_vary(corpus: dict) -> None:
    mappings = defaultdict(set)
    for row in corpus["train"]:
        for tool in row["available_tools"]:
            for key, prop in tool["parameters"]["properties"].items():
                codes = [
                    c for c in prop.get("enum", ()) if re.fullmatch("[A-Z][0-9]", c)
                ]
                if codes:
                    assert all(f"{c} = " in prop["description"] for c in codes)
                    mappings[tool["name"], key].add(prop["description"])
    assert min(len(m) for m in mappings.values()) > 5


def test_relative_dates_match_an_independent_calendar_check(corpus: dict) -> None:
    checked = 0
    for rows in corpus.values():
        for row in rows:
            if row["language"] != "en" or "relative_date" not in row["tags"]:
                continue
            anchor = date.fromisoformat(row["reference_date"])
            prompt = row["user_utterance"]
            shown = f"{anchor:%B} {anchor.day}, {anchor.year}"
            assert shown in prompt or anchor.isoformat() in prompt
            text = prompt.lower()
            offsets = [n for phrase, n in RELATIVE_EN.items() if phrase in text][:1]
            offsets += [int(n) for n in re.findall(r"\bin (\d+) days", text)]
            offsets += [int(n) for n in re.findall(r"(\d+) days from now", text)]
            offsets += [-int(n) for n in re.findall(r"(\d+) days ago", text)]
            values = {
                v
                for v in row["expected_arguments"].values()
                if isinstance(v, str) and re.fullmatch(r"\d{4}-\d\d-\d\d", v)
            }
            for offset in offsets:
                assert (anchor + timedelta(days=offset)).isoformat() in values, row
                checked += 1
    assert checked > 200


def test_unanchored_relative_dates_ask_and_are_never_called(corpus: dict) -> None:
    words = re.compile(
        r"\b(بكرة|بكرا|باجر|باچر|غدًا|غدا|امبارح|مبارح|البارحة?|أمس)\b"
        "|yesterday|tomorrow|days ago|from today|from now"
    )
    for rows in corpus.values():
        for row in rows:
            tag, prompt = row["tags"][0], row["user_utterance"]
            anchor = date.fromisoformat(row["reference_date"])
            if tag == "date_without_anchor":
                assert str(anchor.year) not in prompt or not words.search(prompt)
                assert row["missing_argument"]
            elif row["should_call_tool"] and words.search(prompt):
                year = str(anchor.year)
                assert (
                    year in prompt
                    or year.translate(str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩"))
                    in prompt
                ), row["id"]


def test_text_arguments_and_codes_appear_verbatim(corpus: dict) -> None:
    for rows in corpus.values():
        for row in rows:
            if not row["should_call_tool"]:
                continue
            tool = next(
                t
                for t in row["available_tools"]
                if t["name"] == row["expected_tool_name"]
            )
            for key, value in row["expected_arguments"].items():
                prop = tool["parameters"]["properties"][key]
                if prop["type"] == "string" and not {"enum", "format"} & prop.keys():
                    assert value in row["user_utterance"], row["id"]


def test_missing_rows_ask_for_a_required_field_that_is_absent(corpus: dict) -> None:
    fields = defaultdict(set)
    for row in corpus["train"]:
        if row["tags"][0] not in {"missing", "missing_explicit"}:
            continue
        tool = next(t for t in row["available_tools"] if t["name"] == row["domain"])
        assert row["missing_argument"] in tool["parameters"]["required"]
        source = next(t for t in SPLITS["train"] if t.name == row["domain"])
        slot = next(s for s in source.slots if s.key == row["missing_argument"])
        label = slot.label_en if row["language"] == "en" else slot.label_ar
        assert label in row["messages"][-1]["content"]
        fields[row["domain"]].add(row["missing_argument"])
    assert len(fields) == len(SPLITS["train"])
    assert min(len(f) for f in fields.values()) >= 2


def test_outside_rows_hide_the_only_matching_tool(corpus: dict) -> None:
    for rows in corpus.values():
        for row in rows:
            if row["tags"] == ["outside"]:
                assert row["domain"] not in {t["name"] for t in row["available_tools"]}


def test_arabic_number_agreement() -> None:
    rng = random.Random(0)

    def say(n: int, noun: str) -> str:
        return count_phrase(n, noun, "ar", "msa", rng, True)

    assert say(1, "ticket") == "تذكرة واحدة"
    assert say(2, "day") == "يومين"
    assert say(3, "day") == "ثلاثة أيام"
    assert say(3, "page") == "ثلاث صفحات"
    assert say(11, "day") == "أحد عشر يومًا"
    assert say(12, "page") == "اثنتي عشرة صفحة"
    assert say(25, "day") == "خمسة وعشرين يومًا"
    assert say(100, "page") == "مئة صفحة"
    assert say(103, "day") == "مئة وثلاثة أيام"
    assert arabic_words(200, "m", "msa", True) == "مئتي"
    assert arabic_words(14, "m", "egyptian", True) is None


def test_english_numbers_durations_and_dates() -> None:
    rng = random.Random(0)
    assert english_words(1234) == "one thousand two hundred and thirty-four"
    assert english_words(4005) == "four thousand and five"
    assert minutes_phrase(45, "en", "msa", rng, True) == "forty-five minutes"
    sunday = date(2028, 2, 27)
    assert (
        date_phrase(("weekday", sunday), "en", "msa", rng, True) == "the nearest Sunday"
    )
    assert (
        date_phrase(("long", sunday), "en", "msa", rng, False) == "on February 27, 2028"
    )


def test_build_is_deterministic(corpus: dict) -> None:
    assert build_split("train") == corpus["train"]


def test_write_refuses_to_replace_a_corpus(tmp_path) -> None:
    def small(split: str, seen: set[str]) -> list[dict]:
        return [{"id": split}]

    manifest = write_corpus(tmp_path / "new", small)
    assert manifest["review_status"] == "pending"
    assert {p.name for p in (tmp_path / "new").iterdir()} == {
        "training.train.jsonl",
        "training.validation.jsonl",
        "development.jsonl",
        "training.manifest.json",
    }
    with pytest.raises(FileExistsError):
        write_corpus(tmp_path / "new", small)
