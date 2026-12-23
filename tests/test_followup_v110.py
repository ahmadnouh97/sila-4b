import json
from collections import Counter, defaultdict

import pytest

from sila.followup_data import build_splits, to_example


def test_revision_breaks_template_enum_shortcut_and_keeps_source() -> None:
    from sila.followup_v110 import revise_rows

    original = build_splits()["train"]
    frozen = json.dumps(original, ensure_ascii=False)
    rows = revise_rows(original, "train")
    assert json.dumps(original, ensure_ascii=False) == frozen
    assert len(rows) == 9060
    assert Counter(r["should_call_tool"] for r in rows) == {True: 6420, False: 2640}
    templates = defaultdict(Counter)
    omissions = defaultdict(Counter)
    ordinary = []
    for row in rows:
        to_example(row)
        if "quoted_old_current_call" in row.get("tags", []):
            tool = next(t for t in row["available_tools"] if t["name"] == row["domain"])
            enum_key = next(iter(tool["parameters"]["properties"]))
            intro = row["user_utterance"].split("«")[0]
            templates[row["domain"], intro][row["expected_arguments"][enum_key]] += 1
            old = row["user_utterance"].split("«")[1].split("»")[0]
            assert all(f"{k}:" in old for k in tool["parameters"]["required"])
        if "missing" in row.get("tags", []):
            tool = next(t for t in row["available_tools"] if t["name"] == row["domain"])
            absent = [
                k
                for k in tool["parameters"]["required"]
                if f"{k}:" not in row["user_utterance"]
            ]
            assert len(absent) == 1
            assert absent[0] in row["messages"][-1]["content"]
            omissions[row["domain"]][absent[0]] += 1
        if "plain_enum" in row.get("tags", []):
            ordinary.append(row)
    assert len(templates) == 9
    assert all(sorted(c.values()) == [10, 10, 10] for c in templates.values())
    assert all(sorted(c.values()) == [60, 60, 60] for c in omissions.values())
    assert len(ordinary) == 270


def test_schema_mapping_changes_the_call_for_the_same_natural_label() -> None:
    from sila.followup_v110 import revise_rows

    rows = revise_rows(build_splits()["train"], "train")
    examples = [
        r
        for r in rows
        if r["domain"] == "schedule_seed_assay"
        and "plain_enum" in r.get("tags", [])
        and "grain_code: قمح" in r["user_utterance"]
    ]
    assert {r["expected_arguments"]["grain_code"] for r in examples} == {
        "WHT",
        "MZE",
        "RCE",
    }
    for row in examples:
        tool = next(t for t in row["available_tools"] if t["name"] == row["domain"])
        description = tool["parameters"]["properties"]["grain_code"]["description"]
        assert f"قمح/wheat={row['expected_arguments']['grain_code']}" in description


def test_fresh_development_is_frozen_separate_and_has_schema_counterfactuals() -> None:
    from sila.followup_v110 import build_development, revise_rows

    rows = build_development()
    assert rows == build_development()
    assert len(rows) == 144
    assert Counter((r["language"], r["should_call_tool"]) for r in rows) == {
        ("ar", True): 45,
        ("ar", False): 27,
        ("en", True): 45,
        ("en", False): 27,
    }
    names = {t["name"] for r in rows for t in r["available_tools"]}
    prompts = defaultdict(list)
    for row in rows:
        to_example(row)
        if row["tags"][0] == "enum_mapping":
            prompts[row["language"], row["user_utterance"]].append(row)
    assert len(prompts) == 18
    for pair in prompts.values():
        assert len(pair) == 2
        assert pair[0]["expected_arguments"] != pair[1]["expected_arguments"]
        assert pair[0]["available_tools"] != pair[1]["available_tools"]
    splits = build_splits()
    for split in ("train", "validation"):
        revised = revise_rows(splits[split], split)
        assert not names & {t["name"] for r in revised for t in r["available_tools"]}
        assert all(r["language"] == "ar" for r in revised)
        assert {"plain_enum", "quoted_old_current_call"} <= {
            t for r in revised for t in r.get("tags", [])
        }


def test_corpus_writer_rejects_changed_source_and_existing_destination(
    tmp_path,
) -> None:
    from sila.followup_v110 import write_corpus

    source = tmp_path / "source"
    source.mkdir()
    (source / "training.manifest.json").write_text(
        json.dumps({"train_sha256": "wrong", "validation_sha256": "wrong"})
    )
    for split in ("train", "validation"):
        (source / f"training.{split}.jsonl").write_text("{}\n")
    destination = tmp_path / "new"
    with pytest.raises(ValueError, match="hash"):
        write_corpus(source, destination)
    assert not destination.exists()
    destination.mkdir()
    marker = destination / "keep"
    marker.write_text("original")
    with pytest.raises(FileExistsError):
        write_corpus(source, destination)
    assert marker.read_text() == "original"
