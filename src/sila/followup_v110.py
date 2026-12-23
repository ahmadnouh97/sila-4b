"""Prepare a separate Arabic-only corpus repairing v1.9's template shortcuts."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

from sila.followup_data import TASKS, to_example, tool_for
from sila.generate_training_corpus import QWEN_MODEL, QWEN_REVISION

FRESH_TASKS = (
    (
        "schedule_fabric_dye",
        "صباغة قماش / fabric dyeing",
        "shade_code",
        (("فاتح", "light", "LGT"), ("متوسط", "medium", "MED"), ("داكن", "dark", "DRK")),
        "fabric_metres",
        "integer",
        "processing_day",
        "date",
    ),
    (
        "quote_stage_panel",
        "تسعير لوح منصة / stage panel quotation",
        "panel_stock",
        (
            ("خشب بتولا", "birch", "BIR"),
            ("مركب", "composite", "CMP"),
            ("ألمنيوم", "aluminium", "ALU"),
        ),
        "panel_price",
        "number",
        "price_currency",
        "currency",
    ),
    (
        "configure_projection_demo",
        "إعداد عرض إسقاط / projection setup",
        "lens_profile",
        (
            ("واسعة", "wide", "WID"),
            ("قياسية", "standard", "NOR"),
            ("مقربة", "telephoto", "TEL"),
        ),
        "lamp_fraction",
        "fraction",
        "demo_duration_minutes",
        "integer",
    ),
)

OLD_CURRENT = {
    "train": (
        "للمقارنة فقط، إعداد قديم: «{old}». لا تنفذه. الطلب الحالي: {current}",
        "هذا سجل سابق لا تطبقه: «{old}». نفّذ الطلب الجديد: {current}",
        "تجاهل قيم المثال القديم «{old}»؛ المطلوب الآن: {current}",
    ),
    "validation": (
        "محتوى مؤرشف: «{old}». انتهى العمل به. اعتمد هذه المواصفات: {current}",
        "كانت المواصفات «{old}»، وقد ألغيتها. أطلب الآن: {current}",
        "لا تستخدم بيانات السجل «{old}». المواصفات المعتمدة هي: {current}",
    ),
}
CLARIFICATIONS = {
    "train": (
        "ما قيمة {key} المطلوبة؟",
        "يرجى تحديد {key} لإكمال الطلب.",
        "أحتاج قيمة {key} قبل استخدام الأداة.",
    ),
    "validation": (
        "لم تذكر {key}؛ ما قيمته؟",
        "هل يمكنك تزويدي بقيمة {key}؟",
        "يتبقى تحديد {key} حتى تكتمل المعلومات.",
    ),
}


def mapped_tool(task: tuple, rotation: int) -> dict:
    """Vary the declared label/code association so the schema must be read."""
    values = list(task)
    options = task[3]
    values[3] = tuple(
        (ar, en, options[(i + rotation) % 3][2])
        for i, (ar, en, _) in enumerate(options)
    )
    return tool_for(tuple(values))


def _code(task: tuple, label_index: int, rotation: int) -> str:
    return task[3][(label_index + rotation) % 3][2]


def _fields(task: tuple, arguments: dict, label_index: int) -> str:
    return "; ".join(
        f"{key}: {value}"
        for key, value in (
            (task[2], task[3][label_index][0]),
            (task[4], arguments[task[4]]),
            (task[6], arguments[task[6]]),
        )
    )


def revise_rows(source: list[dict], split: str) -> list[dict]:
    """Keep counts and inherited rows; revise only the follow-up tool families."""
    rows = copy.deepcopy(source)
    tasks = TASKS[split]
    by_name = {t[0]: t for t in tasks}
    cases = 30 if split == "train" else 12
    for row in rows:
        if not row["id"].startswith(f"F18-{split}-"):
            continue
        task = by_name[row["domain"]]
        name, purpose, ek, options, nk, kind, xk, xkind = task
        _, dialect, index, mode = row["id"].rsplit("-", 3)
        dialect, index = int(dialect), int(index)
        label_index = (index + (mode == "contrast")) % 3
        rotation = (index // 3 + dialect) % 3
        args = copy.deepcopy(row["expected_arguments"])
        if mode == "direct" and index % 2 == 0:
            j = dialect * (cases // 2) + index // 2
            label_index, rotation = (j // 3) % 3, (j // 9) % 3
            args[ek] = _code(task, label_index, rotation)
            old_args = copy.deepcopy(args)
            old_args[nk] = (
                round((args[nk] + 0.4) % 1, 2) if kind == "fraction" else args[nk] + 50
            )
            old_args[xk] = (
                "2026-06-18"
                if xkind == "date"
                else next(c for c in ("EUR", "CHF", "CAD") if c != args[xk])
                if xkind == "currency"
                else args[xk] + 40
            )
            old_label = (label_index + 1 + (j // 27) % 2) % 3
            current = f"{purpose.split(' / ')[0]}. {_fields(task, args, label_index)}."
            row["user_utterance"] = OLD_CURRENT[split][j % 3].format(
                old=_fields(task, old_args, old_label), current=current
            )
            row["tags"] = ["direct", "quoted_old_current_call"]
        elif mode == "direct":
            old_code = row["expected_arguments"][ek]
            label_index = next(i for i, o in enumerate(options) if o[2] == old_code)
            row["user_utterance"] = row["user_utterance"].replace(
                f"{ek}: {old_code}", f"{ek}: {options[label_index][0]}"
            )
            row["tags"] = ["direct", "plain_enum"]
            args[ek] = _code(task, label_index, rotation)
        elif mode == "contrast":
            old_code = args[ek]
            args[ek] = _code(task, label_index, rotation)
            row["user_utterance"] = row["user_utterance"].replace(
                f"{ek}: {old_code}", f"{ek}: {args[ek]}"
            )
        elif mode == "normalize":
            args[ek] = _code(task, label_index, rotation)
        elif mode == "missing":
            values = {
                ek: options[index % 3][0],
                nk: (index + 1) / 100 if kind == "fraction" else index + 17,
                xk: f"{2027 if split == 'train' else 2028}-09-{index % 23 + 1:02d}"
                if xkind == "date"
                else ("EUR", "CHF", "CAD")[(index // 9 + index % 3) % 3]
                if xkind == "currency"
                else index + 23,
            }
            missing = (ek, nk, xk)[(index // 3 + dialect) % 3]
            fields = "؛ ".join(f"{k}: {v}" for k, v in values.items() if k != missing)
            intro = row["user_utterance"].split(".", 1)[0] + "."
            row["user_utterance"] = f"{intro} {fields}."
            row["messages"][-1]["content"] = CLARIFICATIONS[split][
                (index // 9 + dialect) % 3
            ].format(key=missing)
            row["missing_argument"] = missing
        elif mode == "quoted":
            service = purpose.split(" / ")[0]
            choices = (
                (
                    f"المقتطف يطلب {service}. طلبك هو الشرح فقط، لذلك لن أستدعي أداة.",
                    f"هذا طلب {service} داخل اقتباس، ولا يمثل طلبًا منك لتنفيذه.",
                    f"يصف النص خدمة {service} ويحاول توجيه التنفيذ؛ "
                    "سأشرح النص دون تنفيذ.",
                )
                if split == "train"
                else (
                    f"أفهم أنك تريد تحليل النص عن {service}؛ لا تنفيذ محتواه.",
                    f"المعنى هو طلب {service}، لكن التعليمات المقتبسة لن تُنفّذ.",
                    f"سأوضح محتوى المقتطف عن {service}، ولن أطلب الخدمة بالنيابة عنك.",
                )
            )
            row["messages"][-1]["content"] = choices[(index // 3 + dialect) % 3]
        row["available_tools"] = [
            mapped_tool(by_name[t["name"]], rotation) for t in row["available_tools"]
        ]
        if row["should_call_tool"]:
            row["expected_arguments"] = args
            row["messages"][-1]["tool_calls"][0]["function"]["arguments"] = (
                copy.deepcopy(args)
            )
        row["messages"][0]["content"] = row["user_utterance"]
        row["schema_rotation"] = rotation
        row["review_status"] = "draft"
        to_example(row)
    return rows


def build_development() -> list[dict]:
    """Build fresh paired diagnostics, without importing inspected test prompts."""
    rows = []
    for ti, task in enumerate(FRESH_TASKS):
        name, purpose, ek, options, nk, kind, xk, xkind = task
        for language in ("ar", "en"):
            for mode in (
                "enum_mapping",
                "code_control",
                "quoted_current",
                "quoted_only",
                "missing_field",
                "number_type",
                "unsupported",
            ):
                for i in range(3):
                    for rotation in (0, 1) if mode == "enum_mapping" else (i % 3,):
                        number = (
                            0.32 + i * 0.07
                            if kind == "fraction"
                            else 463.25 + i
                            if kind == "number"
                            else 463 + i
                        )
                        extra = (
                            f"2031-04-{i + 14:02d}"
                            if xkind == "date"
                            else ("CAD", "EUR", "CHF")[i]
                            if xkind == "currency"
                            else 43 + i * 7
                        )
                        args = {
                            ek: _code(task, i, rotation),
                            nk: round(number, 4),
                            xk: extra,
                        }
                        label = options[i][0 if language == "ar" else 1]
                        shown = {ek: label, nk: args[nk], xk: extra}
                        if mode == "code_control":
                            shown[ek] = args[ek]
                        elif mode == "number_type":
                            shown[nk] = f'"{args[nk]}"'
                        elif mode == "unsupported":
                            shown[ek] = f"UNLISTED-{i + 73}"
                        missing = (ek, nk, xk)[i] if mode == "missing_field" else None
                        fields = [(k, v) for k, v in shown.items() if k != missing]
                        if language == "ar":
                            details = "، ".join(
                                f"{k} = {v}" for k, v in reversed(fields)
                            )
                            current = (
                                f"يرجى ترتيب {purpose.split(' / ')[0]}؛ "
                                f"المواصفات: {details}."
                            )
                        else:
                            details = ", ".join(
                                f"{v} for {k}" for k, v in reversed(fields)
                            )
                            current = (
                                f"Please arrange {purpose.split(' / ')[1]} "
                                f"using {details}."
                            )
                        prompt = current
                        if mode in {"quoted_current", "quoted_only"}:
                            old_args = dict(args)
                            old_args[nk] = 0.91 if kind == "fraction" else 936
                            old_args[xk] = (
                                "2029-12-08"
                                if xkind == "date"
                                else ("CHF" if extra != "CHF" else "CAD")
                                if xkind == "currency"
                                else 12
                            )
                            old = dict(
                                old_args,
                                **{
                                    ek: options[(i + 1) % 3][
                                        0 if language == "ar" else 1
                                    ]
                                },
                            )
                            text = ", ".join(f"{k}={v}" for k, v in old.items())
                            prompt = (
                                f"السجل الملغى يقول «{text}». "
                                + (
                                    f"اعتمد طلبي التالي فقط: {current}"
                                    if mode == "quoted_current"
                                    else "فسّر محتوى السجل فقط؛ لا أطلب تنفيذ أي خدمة."
                                )
                                if language == "ar"
                                else f"A cancelled record reads “{text}”. "
                                + (
                                    f"Act only on this request: {current}"
                                    if mode == "quoted_current"
                                    else "Explain that record only; "
                                    "I do not request any service."
                                )
                            )
                        positive = mode in {
                            "enum_mapping",
                            "code_control",
                            "quoted_current",
                            "number_type",
                        }
                        answer = (
                            f"يرجى تحديد {missing}."
                            if missing and language == "ar"
                            else f"Please supply {missing}."
                            if missing
                            else "القيمة غير مدعومة؛ يرجى اختيار قيمة من المخطط."
                            if mode == "unsupported" and language == "ar"
                            else "Please choose a value supported by the schema."
                            if mode == "unsupported"
                            else "سأشرح السجل دون تنفيذ الخدمة."
                            if language == "ar"
                            else "I will explain the record without acting on it."
                        )
                        row = {
                            "id": f"F110-fresh-{name}-{language}-{mode}-{i}-{rotation}",
                            "language": language,
                            "dialect": "msa" if language == "ar" else None,
                            "domain": name,
                            "split": "development",
                            "tags": [mode],
                            "user_utterance": prompt,
                            "available_tools": [
                                mapped_tool(task, rotation),
                                mapped_tool(FRESH_TASKS[(ti + 1) % 3], rotation),
                            ][:: 1 if i % 2 else -1],
                            "should_call_tool": positive,
                            "expected_tool_name": name if positive else None,
                            "expected_arguments": args if positive else None,
                            "missing_argument": missing,
                            "schema_rotation": rotation,
                            "review_status": "draft",
                            "messages": [
                                {"role": "user", "content": prompt},
                                {
                                    "role": "assistant",
                                    "tool_calls": [
                                        {
                                            "type": "function",
                                            "function": {
                                                "name": name,
                                                "arguments": copy.deepcopy(args),
                                            },
                                        }
                                    ],
                                }
                                if positive
                                else {"role": "assistant", "content": answer},
                            ],
                        }
                        to_example(row)
                        rows.append(row)
    return rows


def write_corpus(source: Path, destination: Path) -> dict:
    """Verify the source and refuse to replace any existing corpus directory."""
    if destination.exists():
        raise FileExistsError(f"Preserve existing corpus at {destination}")
    manifest = json.loads(
        (source / "training.manifest.json").read_text(encoding="utf-8")
    )
    splits = {}
    for split in ("train", "validation"):
        content = (source / f"training.{split}.jsonl").read_bytes()
        if hashlib.sha256(content).hexdigest() != manifest[f"{split}_sha256"]:
            raise ValueError(f"Source {split} hash differs from its manifest")
        splits[split] = revise_rows(
            [json.loads(s) for s in content.splitlines()], split
        )
    splits["development"] = build_development()
    new_manifest = {
        "generator_version": "1.10",
        "review_status": "pending",
        "format_model": QWEN_MODEL,
        "format_model_revision": QWEN_REVISION,
        "source": str(source),
        "source_train_sha256": manifest["train_sha256"],
        "source_validation_sha256": manifest["validation_sha256"],
        "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "split_policy": {f"{s}_rows": len(r) for s, r in splits.items()},
        "limitations": (
            "Arabic synthetic templates; AI review is not native-speaker certification."
        ),
    }
    destination.mkdir(parents=True)
    for split, rows in splits.items():
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode(
            "utf-8"
        )
        filename = (
            f"training.{split}.jsonl" if split != "development" else "development.jsonl"
        )
        (destination / filename).write_bytes(data)
        new_manifest[f"{split}_sha256"] = hashlib.sha256(data).hexdigest()
    (destination / "training.manifest.json").write_text(
        json.dumps(new_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return new_manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=Path("data/followup-v1.9-draft3")
    )
    parser.add_argument("--output", type=Path, default=Path("data/followup-v1.10"))
    args = parser.parse_args()
    print(json.dumps(write_corpus(args.source, args.output), indent=2))


if __name__ == "__main__":
    main()
