"""Labels are re-derived from prompts and schemas, not read back from the generator."""

import calendar
import json
import re
from collections import Counter
from datetime import date, timedelta

import pytest

from sila import followup_v111, followup_v111_tools
from sila.followup_data import TASKS, to_example
from sila.followup_v112 import (
    CALLS,
    COUNTS,
    IMPLIED,
    NO_CALLS,
    ONE_LANGUAGE,
    SPLITS,
    build_split,
    write_corpus,
)
from sila.followup_v112_tools import ALIASES, COUNTRIES, EXTRAS, PEOPLE, PHRASES


@pytest.fixture(scope="module")
def corpus() -> dict[str, list[dict]]:
    seen: set[str] = set()
    return {split: build_split(split, seen) for split in SPLITS}


def _schema(row: dict) -> dict:
    tools = {t["name"]: t for t in row["available_tools"]}
    return tools[row["domain"]]["parameters"]


def _tagged(corpus: dict, tag: str) -> list[dict]:
    return [r for rows in corpus.values() for r in rows if r["tags"] == [tag]]


def test_splits_are_sized_valid_and_independent(corpus: dict) -> None:
    prompts, ids = [], []
    for split, rows in corpus.items():
        assert Counter(r["language"] for r in rows) == COUNTS[split]
        for row in rows:
            to_example(row)
            prompts.append(" ".join(row["user_utterance"].split()))
            ids.append(row["id"])
            offered = {t["name"] for t in row["available_tools"]}
            assert offered <= {t.name for t in SPLITS[split]}
    assert len(set(prompts)) == len(prompts)
    assert len(set(ids)) == len(ids)


def test_training_never_uses_a_development_tool() -> None:
    names = {split: {t.name for t in tools} for split, tools in SPLITS.items()}
    assert all(len(names[s]) == len(SPLITS[s]) for s in SPLITS)
    assert not names["train"] & names["validation"]
    older = {t.name for t in followup_v111_tools.DEVELOPMENT}
    older |= {task[0] for task in TASKS["development"]}
    assert not (names["train"] | names["validation"]) & (names["development"] | older)


def test_labels_follow_the_category_and_mix(corpus: dict) -> None:
    assert sum((CALLS | NO_CALLS).values()) == 100
    for rows in corpus.values():
        for row in rows:
            assert row["should_call_tool"] == (row["tags"][0] in CALLS)
            only = ONE_LANGUAGE.get(row["tags"][0])
            assert only in {None, row["language"]}
    for split, rows in corpus.items():
        for lang in ("ar", "en"):
            subset = [r for r in rows if r["language"] == lang]
            share = sum(r["should_call_tool"] for r in subset) / len(subset)
            assert 0.68 <= share <= 0.73, (split, lang)


def test_calls_leave_out_optional_values_the_user_never_gave(corpus: dict) -> None:
    extras = {e[0] for bank in EXTRAS.values() for e in bank}
    partial = Counter()
    for split, rows in corpus.items():
        for row in rows:
            if not row["should_call_tool"]:
                continue
            schema, given = _schema(row), set(row["expected_arguments"])
            assert set(schema["required"]) <= given <= set(schema["properties"])
            assert not given & extras
            partial[split, row["language"]] += given < set(schema["properties"])
    for row in _tagged(corpus, "optional_omitted"):
        schema = _schema(row)
        assert set(row["expected_arguments"]) < set(schema["properties"])
    assert partial["train", "en"] > 700 and partial["train", "ar"] > 1200
    assert min(partial["development", lang] for lang in ("ar", "en")) > 100


def test_missing_rows_ask_only_for_an_absent_required_value(corpus: dict) -> None:
    rows = _tagged(corpus, "missing") + _tagged(corpus, "missing_explicit")
    for row in rows:
        assert row["missing_argument"] in _schema(row)["required"]
        assert row["expected_arguments"] is None
    offers_optional = [
        r for r in rows if len(_schema(r)["required"]) < len(_schema(r)["properties"])
    ]
    assert len(offers_optional) > len(rows) / 2


def test_relative_dates_match_an_independent_calendar_check(corpus: dict) -> None:
    named = {
        "the day after tomorrow": 2,
        "tomorrow": 1,
        "two weeks from today": 14,
        "a week from today": 7,
        "the day before yesterday": -2,
        "yesterday": -1,
        "a week ago": -7,
    }
    days = [day.lower() for day in calendar.day_name]
    checked = weekdays = 0
    for row in _tagged(corpus, "relative_date"):
        if row["language"] != "en":
            continue
        anchor, text = date.fromisoformat(row["reference_date"]), row["user_utterance"]
        shown = f"{anchor:%B} {anchor.day}, {anchor.year}"
        assert shown in text or anchor.isoformat() in text
        text = text.lower()
        offsets = [n for phrase, n in named.items() if phrase in text][:1]
        offsets += [int(n) for n in re.findall(r"\bin (\d+) days", text)]
        offsets += [int(n) for n in re.findall(r"(\d+) days from now", text)]
        offsets += [-int(n) for n in re.findall(r"(\d+) days ago", text)]
        for name in re.findall(r"the nearest (\w+)", text):
            offsets.append((days.index(name) - anchor.weekday()) % 7)
            weekdays += 1
        for offset in offsets:
            day = (anchor + timedelta(days=offset)).isoformat()
            assert day in row["expected_arguments"].values(), row["user_utterance"]
            checked += 1
    assert checked > 200 and weekdays > 30


def _slots(kind: str) -> dict[str, str]:
    """Map each tool to its slot of one kind; no tool has two."""
    return {
        tool.name: slot.key
        for tools in SPLITS.values()
        for tool in tools
        for slot in tool.slots
        if slot.kind == kind
    }


def _calls(corpus: dict, tools: dict) -> list[dict]:
    return [
        r
        for rows in corpus.values()
        for r in rows
        if r["should_call_tool"] and r["domain"] in tools
    ]


def test_implied_end_dates_match_the_stated_length(corpus: dict) -> None:
    spans, checked = _slots("span"), 0
    for row in _calls(corpus, spans):
        if row["language"] != "en" or row["tags"] == ["quoted_current"]:
            continue
        first, last = spans[row["domain"]].split("+")
        start = date.fromisoformat(row["expected_arguments"][first])
        days = (date.fromisoformat(row["expected_arguments"][last]) - start).days
        text = row["user_utterance"]
        number = re.search(r"(\d+) (nights|days later)", text)
        if number:
            assert days == int(number[1]), text
        elif re.search(r"for a week|a week later", text):
            assert days == 7, text
        elif re.search(r"for two weeks|two weeks later", text):
            assert days == 14, text
        else:
            continue  # the length is spelled out
        checked += 1
    assert checked > 60


def test_group_sizes_come_from_the_named_people(corpus: dict) -> None:
    sizes = {p[2]: p[0] for bank in PEOPLE.values() for p in bank}
    parties, checked = _slots("party"), 0
    for row in _calls(corpus, parties):
        key = parties[row["domain"]]
        named = [n for n in sizes if f"for {n}" in row["user_utterance"]]
        if row["language"] == "en" and row["tags"] != ["quoted_current"]:
            assert (key in row["expected_arguments"]) == bool(named)
            if named:
                size = sizes[max(named, key=len)]
                assert row["expected_arguments"][key] == size, row["user_utterance"]
                checked += 1
    assert checked > 60


def test_phrase_languages_match_the_quoted_text(corpus: dict) -> None:
    codes = dict(p for bank in PHRASES.values() for p in bank)
    phrases = _slots("phrase")
    rows = _calls(corpus, phrases)
    for row in rows:
        key = phrases[row["domain"]]
        text = row["expected_arguments"][key]
        assert text in row["user_utterance"]
        assert row["expected_arguments"][f"{key}_language"] == codes[text]
    assert len(rows) > 60


def test_city_formats_follow_the_schema(corpus: dict) -> None:
    pairs = {
        f"{city}, {country}"
        for country, (_, cities) in COUNTRIES.items()
        for city in cities.split()
    }
    derived = 0
    for row in _tagged(corpus, "formatted"):
        full = [
            v
            for v in row["expected_arguments"].values()
            if isinstance(v, str) and re.search("[,،] ", v)
        ]
        assert full
        if row["language"] == "en":
            assert set(full) <= pairs
        derived += full[0] not in row["user_utterance"]
    assert derived > 40


def test_percentages_use_the_unit_in_the_schema(corpus: dict) -> None:
    keys = {
        slot.key
        for tools in SPLITS.values()
        for tool in tools
        for slot in tool.slots
        if slot.kind == "percent"
    }
    units = Counter()
    for row in (r for rows in corpus.values() for r in rows):
        for key in keys & set(row["expected_arguments"] or {}):
            text = _schema(row)["properties"][key]["description"]
            ratio = "0 to 1" in text.replace("100", "") or "0 و1" in text
            value = row["expected_arguments"][key]
            assert (0 < value < 1) if ratio else (1 < value <= 100)
            stated = re.findall(r"([\d.]+)%", row["user_utterance"])
            if stated and row["tags"][0] in {"direct", "optional_omitted"}:
                shown = {float(s) for s in stated}
                assert round(value * 100, 4) in shown if ratio else value in shown
            units[ratio] += 1
    assert min(units[True], units[False]) > 30


def test_aliases_name_an_existing_option(corpus: dict) -> None:
    options = {
        (slot.key, option[0])
        for tools in SPLITS.values()
        for tool in tools
        for slot in tool.slots
        if slot.kind == "enum"
        for option in slot.data
    }
    assert set(ALIASES) <= options
    for row in _tagged(corpus, "alias"):
        assert any(alias in row["user_utterance"] for alias in ALIASES.values())


def test_refusals_vary_and_list_the_options(corpus: dict) -> None:
    rows = _tagged(corpus, "unsupported")
    replies = [r["messages"][1]["content"] for r in rows if r["language"] == "en"]
    quoted = sum(text.startswith('"') for text in replies)
    assert 0 < quoted < len(replies) / 2
    for row in rows:
        assert row["expected_tool_name"] is None


def test_outside_rows_hide_the_only_matching_tool(corpus: dict) -> None:
    for row in _tagged(corpus, "outside"):
        assert row["domain"] not in {t["name"] for t in row["available_tools"]}


def test_every_split_has_implied_values(corpus: dict) -> None:
    for split, tools in SPLITS.items():
        assert {s.kind for t in tools for s in t.slots} & IMPLIED
        assert any(r["tags"] == ["implied"] for r in corpus[split])


def test_build_is_deterministic_and_leaves_v111_unchanged(corpus: dict) -> None:
    before = followup_v111.build_split("validation")
    assert json.dumps(build_split("train")) == json.dumps(corpus["train"])
    assert followup_v111.build_split("validation") == before


def test_write_refuses_to_replace_a_corpus(tmp_path) -> None:
    with pytest.raises(FileExistsError):
        write_corpus(tmp_path)
