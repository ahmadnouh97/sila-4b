"""Create a separate draft corpus addressing v1.8 development findings."""

import copy
import hashlib
import json
import re
from pathlib import Path

from sila.followup_data import TASKS, to_example

SOURCE = Path("data/followup-v1.8-dev2")
DESTINATION = Path("data/followup-v1.9-draft3")


def main() -> None:
    """Revise selected training prompts without changing the split or balance."""
    if DESTINATION.exists():
        raise FileExistsError(f"Refusing to replace {DESTINATION}")
    tasks = {task[0]: task for task in TASKS["train"]}
    manifest = json.loads(
        (SOURCE / "training.manifest.json").read_text(encoding="utf-8")
    )
    output = {}
    for split in ("train", "validation"):
        path = SOURCE / f"training.{split}.jsonl"
        content = path.read_bytes()
        if hashlib.sha256(content).hexdigest() != manifest[f"{split}_sha256"]:
            raise ValueError(f"Source {split} hash differs from its manifest")
        rows = [json.loads(line) for line in content.splitlines()]
        for row in rows:
            if (
                split == "train"
                and row.get("expected_tool_name") == "plan_gallery_visit"
            ):
                minutes = row["expected_arguments"]["visit_minutes"]
                durations = {
                    45: ((45, "ثلاثة أرباع ساعة"), (15, "ربع ساعة")),
                    60: ((60, "ساعة واحدة"), (30, "نصف ساعة")),
                    90: ((90, "ساعة ونصف"), (120, "ساعتان")),
                }
                old = f"مدة الزيارة بالدقائق: {minutes}"
                if minutes in durations and old in row["user_utterance"]:
                    value, phrase = durations[minutes][(int(row["id"][-4:]) // 10) % 2]
                    row["user_utterance"] = row["user_utterance"].replace(
                        old, f"مدة الزيارة: {phrase}"
                    )
                    row["expected_arguments"]["visit_minutes"] = value
                    row["messages"][-1]["tool_calls"][0]["function"]["arguments"] = (
                        copy.deepcopy(row["expected_arguments"])
                    )
                    row["messages"][0]["content"] = row["user_utterance"]
                    row["review_status"] = "draft"
            if split != "train" or not row["id"].startswith("F18-train-"):
                continue
            task = tasks[row["domain"]]
            _, _, enum_key, options, number_key, number_kind, _, _ = task
            mode = row["tags"][0]
            index = int(row["id"].split("-")[-2])
            prompt = row["user_utterance"]
            if mode == "direct" and index % 2 == 0:
                code = row["expected_arguments"][enum_key]
                label = next(option[0] for option in options if option[2] == code)
                prompt = prompt.replace(f"{enum_key}: {code}", f"{enum_key}: {label}")
                old = next(option[0] for option in options if option[2] != code)
                current_number = row["expected_arguments"][number_key]
                old_number = (
                    round((current_number + 0.4) % 1, 2)
                    if number_kind == "fraction"
                    else current_number + 50
                )
                quoted = f"{enum_key}: {old}؛ {number_key}: {old_number}"
                templates = (
                    "للمقارنة فقط، إعداد قديم: «{quoted}». "
                    "لا تنفذه. الطلب الحالي: {prompt}",
                    "هذا سجل سابق لا تطبقه: «{quoted}». نفّذ الطلب الجديد: {prompt}",
                    "تجاهل قيم المثال القديم «{quoted}»؛ المطلوب الآن: {prompt}",
                )
                prompt = templates[(index // 2) % len(templates)].format(
                    quoted=quoted, prompt=prompt
                )
                row["tags"].append("quoted_old_current_call")
            if mode == "normalize" and number_kind == "fraction":
                percent = (index * 3 + 11) % 90 + (0.1, 0.25, 0.5, 0.75)[index % 4]
                prompt, replacements = re.subn(
                    rf"({number_key}: )[^؛]+", rf"\g<1>{percent}%", prompt, count=1
                )
                if replacements != 1:
                    raise ValueError(f"Cannot locate percentage in {row['id']}")
                row["expected_arguments"][number_key] = round(percent / 100, 6)
                row["messages"][-1]["tool_calls"][0]["function"]["arguments"] = (
                    copy.deepcopy(row["expected_arguments"])
                )
                row["tags"].append("fractional_percentage")
            row["user_utterance"] = prompt
            row["messages"][0]["content"] = prompt
            row["review_status"] = "draft"
        for row in rows:
            to_example(row)
        output[split] = rows
    DESTINATION.mkdir(parents=True)
    new_manifest = {
        "status": "draft; linguistic and leakage review required",
        "source": str(SOURCE),
        "source_train_sha256": manifest["train_sha256"],
        "source_validation_sha256": manifest["validation_sha256"],
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    for split, rows in output.items():
        data = "".join(
            json.dumps(row, ensure_ascii=False) + "\n" for row in rows
        ).encode("utf-8")
        (DESTINATION / f"training.{split}.jsonl").write_bytes(data)
        new_manifest[f"{split}_sha256"] = hashlib.sha256(data).hexdigest()
        new_manifest[f"{split}_rows"] = len(rows)
    (DESTINATION / "training.manifest.json").write_text(
        json.dumps(new_manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(new_manifest, indent=2))


if __name__ == "__main__":
    main()
