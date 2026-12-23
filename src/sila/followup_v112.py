"""Build the separate v1.12 bilingual corpus; no model calls.

v1.11 asked for optional details and for values the request already implied. This
corpus keeps its wording and training tools, and adds many tools with optional
parameters, implied values, and schema-defined formats. Missing required details
still need a question, so both sides of that choice are represented.
"""

import argparse
import hashlib
import json
import random
import re
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

from sila import followup_v111 as base
from sila import followup_v111_text as tx
from sila import followup_v111_tools as old_tools
from sila import followup_v112_tools as new
from sila.audit_leakage import _normalize_prompt
from sila.followup_data import to_example
from sila.followup_v111_tools import Slot, Tool
from sila.generate_training_corpus import QWEN_MODEL, QWEN_REVISION

SEED = 112
COUNTS = {
    "train": {"ar": 3900, "en": 2100},
    "validation": {"ar": 520, "en": 280},
    "development": {"ar": 320, "en": 320},
}
# v1.11's development tools stay unseen, so that set remains a regression check.
SPLITS = {
    "train": (*old_tools.TRAIN, *new.all_tools("train")),
    "validation": (*old_tools.VALIDATION, *new.all_tools("validation")),
    "development": new.all_tools("development"),
}
# Shares per 100 rows. The first group calls a tool; the second must not.
CALLS = {
    "direct": 10,
    "relative_date": 14,
    "number_words": 6,
    "correction": 4,
    "quoted_current": 2,
    "code_switch": 3,
    "noise": 3,
    "optional_omitted": 12,
    "implied": 8,
    "alias": 2,
    "formatted": 4,
    "similar_tools": 2,
}
NO_CALLS = {
    "missing": 10,
    "missing_explicit": 2,
    "date_without_anchor": 3,
    "unsupported": 6,
    "outside": 4,
    "text_task": 2,
    "cancelled": 1,
    "describe_tool": 1,
    "general": 1,
}
ONE_LANGUAGE = {"code_switch": "ar", "noise": "ar", "alias": "en"}
IMPLIED = {"span", "party", "phrase"}
CITY_POOLS = {"city", "city2", "port", "port2"}
# Facts about the user's situation; "no preference" would make no sense for them.
FACTS = {"quality", "belongings", "source", "heard_at", "vehicle_kind", "piano_type"}
LANGUAGE_CODES = ("ar", "en", "es", "fr", "tr")
# The user leaves an optional detail open, which is not a reason to ask.
NO_PREFERENCE = {
    "train": {
        "msa": "ليس لدي تفضيل بخصوص {}.",
        "egyptian": "معنديش تفضيل بخصوص {}.",
        "levantine": "ما عندي تفضيل بخصوص {}.",
        "gulf": "ما عندي تفضيل بخصوص {}.",
        "iraqi": "ما عندي تفضيل بخصوص {}.",
        "maghrebi": "ما عنديش تفضيل بخصوص {}.",
        "en": "I have no preference on {}.",
    },
    "held_out": {
        "msa": "أما {} فأي خيار يناسبني.",
        "egyptian": "و{} أي حاجة تمشي.",
        "levantine": "و{} أي شي بيمشي.",
        "gulf": "و{} أي شي يمشي.",
        "iraqi": "و{} أي شي يمشي.",
        "maghrebi": "و{} أي حاجة مزيانة.",
        "en": "As for {}, anything works.",
    },
}
UNAVAILABLE = {
    "ar": (
        "الخيار «{x}» غير متاح. الخيارات المتاحة: {all}. ماذا تفضل؟",
        "للأسف لا يتوفر «{x}». يمكنك الاختيار من: {all}.",
        "المتاح هو: {all}، وليس بينها «{x}». أيها تختار؟",
        "لا يمكنني اختيار «{x}»، فالخيارات هي: {all}. أيها يناسبك؟",
    ),
    "en": (
        '"{x}" is not available. The options are: {all}. Which would you like?',
        'Sorry, "{x}" is not one of the options. You can choose from: {all}.',
        'The options are: {all}. "{x}" is not among them. Which one suits you?',
        'I can\'t select "{x}". The choices are: {all}. Which do you prefer?',
    ),
}


def _is_arabic(text: str) -> bool:
    return bool(re.search("[\u0600-\u06ff]", text))


def _vary(tool: Tool, rng: random.Random) -> Tool:
    """Let the schema, not the tool, decide how a percentage is written."""
    return replace(
        tool,
        slots=tuple(
            replace(s, data=(rng.choice(("fraction", "percent")),))
            if s.kind == "percent"
            else s
            for s in tool.slots
        ),
    )


def _pick_date(
    anchor: date, past: bool, style: dict, rng: random.Random
) -> tuple[date, tuple]:
    relative = rng.random() < style["relative"]
    if relative and not past and rng.random() < 0.12:  # more weekdays than v1.11
        value = anchor + timedelta(days=rng.randint(2, 6))
        return value, ("weekday", value)
    return tx.pick_date(anchor, past, relative, rng)


def _pick_value(
    slot: Slot, anchor: date, rng: random.Random, style: dict, bank: str
) -> dict:
    """Choose one value; the implied kinds also derive what the user never states."""
    if slot.kind == "span":
        start, spec = _pick_date(anchor, False, style, rng)
        length = rng.choice((2, 3, 4, 5, 6, 7, 7, 8, 9, 10, 12, 14))
        first, last = slot.key.split("+")
        end = start + timedelta(days=length)
        return {
            "args": {first: start.isoformat(), last: end.isoformat()},
            "spec": (spec, length),
            "words": rng.random() < max(style["words"], 0.4),
            "needs_anchor": spec[0] in {"rel", "weekday"},
        }
    if slot.kind == "party":
        people = rng.choice(new.PEOPLE[bank])
        return {"args": {slot.key: people[0]}, "spec": people}
    if slot.kind == "phrase":
        text, code = rng.choice(new.PHRASES[bank])
        return {"args": {slot.key: text, f"{slot.key}_language": code}, "spec": text}
    if slot.kind in base.DATE_KINDS:
        value, spec = _pick_date(anchor, slot.kind == "past", style, rng)
        return {
            "args": {slot.key: value.isoformat()},
            "spec": spec,
            "needs_anchor": spec[0] in {"rel", "weekday"},
        }
    return base._pick_value(slot, anchor, rng, style)


def _surface(
    slot: Slot, value: dict, lang: str, dialect: str, rng: random.Random
) -> str:
    """Write an implied slot; a span without its length states only the start."""
    spec = value["spec"]
    if slot.kind == "phrase":
        return (slot.seg_en if lang == "en" else slot.seg_ar).replace("{}", spec)
    if slot.kind == "party":
        return f"for {spec[2]}" if lang == "en" else tx.pick(spec[1], dialect)
    frame = slot.seg_en if lang == "en" else tx.pick(slot.seg_ar, dialect)
    if value.get("open"):
        frame = "from {date}" if lang == "en" else "من {date}"
    before = frame.split("{date}")[0].split()
    bare = bool(before) and before[-1] in {"من", "from"}
    when, length = spec
    if length in {7, 14} and rng.random() < 0.5:
        phrases = {7: ("أسبوع", "a week"), 14: ("أسبوعين", "two weeks")}
        shown = phrases[length][lang == "en"]
    else:
        shown = tx.count_phrase(
            length, slot.data[0], lang, dialect, rng, value.get("words", False)
        )
        shown = shown if dialect == "msa" else shown.replace("ليالٍ", "ليالي")
    return frame.replace("{length}", shown).replace(
        "{date}", tx.date_phrase(when, lang, dialect, rng, bare)
    )


def _phrase(
    tool: Tool,
    values: dict[str, dict],
    lang: str,
    dialect: str,
    rng: random.Random,
    english_slot: str | None = None,
) -> tuple[str, dict[str, str]]:
    slots, shown = [], dict(values)
    for slot in tool.slots:
        if slot.kind in IMPLIED and slot.key in values:
            text = _surface(slot, values[slot.key], lang, dialect, rng)
            shown[slot.key] = {"spec": text}
            slot = replace(slot, seg_ar="{}", seg_en="{}")
        slots.append(slot)
    flat = replace(tool, slots=tuple(slots))
    text, segments = base._phrase(flat, shown, lang, dialect, rng, english_slot)
    # Moroccan "من هنا سيمانة" already opens with the preposition.
    return text.replace("من من هنا", "من هنا"), {
        key: value.replace("من من هنا", "من هنا") for key, value in segments.items()
    }


def _implied_properties(slot: Slot, arabic: bool) -> dict[str, dict]:
    label = (slot.label_ar if arabic else slot.label_en).removeprefix("the ")
    label = label.capitalize()
    if slot.kind == "span":
        names = (slot.data[1:3], slot.data[3:5])
        return {
            key: {
                "type": "string",
                "format": "date",
                "description": name[0] + "، YYYY-MM-DD"
                if arabic
                else name[1].removeprefix("the ").capitalize() + ", YYYY-MM-DD",
            }
            for key, name in zip(slot.key.split("+"), names)
        }
    if slot.kind == "party":
        return {slot.key: {"type": "integer", "description": label}}
    return {
        slot.key: {"type": "string", "description": label},
        f"{slot.key}_language": {
            "type": "string",
            "description": "رمز لغة النص" if arabic else "Language code of the text",
            "enum": list(LANGUAGE_CODES),
        },
    }


def build_schema(
    tool: Tool,
    rng: random.Random,
    bank: str,
    extras: int = 0,
    format_slot: str | None = None,
) -> tuple[dict, dict, list[tuple]]:
    """Return a schema, its enum value map, and the optional extras it offers."""
    plain = replace(tool, slots=tuple(s for s in tool.slots if s.kind not in IMPLIED))
    schema, mapping = base.build_schema(plain, rng)
    arabic = _is_arabic(schema["description"])
    known = schema["parameters"]["properties"]
    required = schema["parameters"]["required"]
    properties: dict[str, dict] = {}
    needed: list[str] = []
    for slot in tool.slots:
        if slot.kind in IMPLIED:
            added = _implied_properties(slot, arabic)
        else:
            keys = [slot.key, "currency"] if slot.kind == "money" else [slot.key]
            added = {key: known[key] for key in keys}
        properties |= added
        needed += [] if slot.optional else list(added)
    assert set(required) <= set(needed)
    if "currency" in properties and rng.random() < 0.3:
        properties["currency"] = {
            "type": "string",
            "description": "رمز العملة وفق ISO 4217"
            if arabic
            else "ISO 4217 currency code",
        }
    if format_slot:
        properties[format_slot]["description"] = (
            "المدينة والبلد بصيغة «المدينة، البلد» وبلغة المستخدم"
            if arabic
            else 'City and country in the user\'s language, as "City, Country"'
        )
    chosen = rng.sample(new.EXTRAS[bank], extras)
    items = list(properties.items())
    for key, kind, english, arabic_label in chosen:
        item = {"type": kind, "description": arabic_label if arabic else english}
        items.insert(rng.randint(0, len(items)), (key, item))
    if rng.random() < 0.4:  # otherwise only the required list tells them apart
        note = " (اختياري)" if arabic else " (optional)"
        items = [
            (k, p if k in needed else p | {"description": p["description"] + note})
            for k, p in items
        ]
    schema["parameters"]["properties"] = dict(items)
    schema["parameters"]["required"] = needed
    return schema, mapping, chosen


def _aliases(tool: Tool) -> list[Slot]:
    keys = {key for key, _ in new.ALIASES}
    return [s for s in tool.slots if s.kind == "enum" and s.key in keys]


def _alias_options(slot: Slot) -> list[tuple]:
    return [
        (value, arabic, new.ALIASES[slot.key, value])
        for value, arabic, _ in slot.data
        if (slot.key, value) in new.ALIASES
    ]


def _city_slots(tool: Tool) -> list[Slot]:
    return [s for s in tool.slots if s.kind == "text" and s.data[0] in CITY_POOLS]


def _eligible(tool: Tool, tag: str) -> bool:
    kinds = {s.kind for s in tool.slots}
    if tag == "implied":
        return bool(kinds & IMPLIED)
    if tag == "relative_date":
        return bool(kinds & {*base.DATE_KINDS, "span"})
    if tag == "alias":
        return any(_alias_options(s) for s in _aliases(tool))
    if tag == "formatted":
        return bool(_city_slots(tool))
    if tag == "text_task":  # "me and my parents" is unclear once quoted
        return not kinds & IMPLIED
    if tag in {"noise", "quoted_current"} and "phrase" in kinds:
        return False
    return base._eligible(tool, tag)


def _open_optionals(tool: Tool, values: dict) -> list[Slot]:
    """Unstated optional slots a user could plausibly leave open."""
    kinds = {"enum", "date", "time"}
    return [
        s
        for s in tool.slots
        if s.optional and s.key not in values and s.kind in kinds and s.key not in FACTS
    ]


def make_row(
    tool: Tool,
    tag: str,
    lang: str,
    dialect: str,
    split: str,
    rng: random.Random,
) -> dict:
    """Create one labelled conversation; the label follows from the chosen values."""
    bank = "train" if split == "train" else "held_out"
    if tag in {"describe_tool", "general"}:
        dialect = "msa"  # these prompts are only written in MSA
    voice = "en" if lang == "en" else dialect
    english = lang == "en"
    tool = _vary(tool, rng)
    anchor = date(2027, 1, 1) + timedelta(days=rng.randrange(720))
    if rng.random() < 0.3:  # exercise month and year boundaries
        anchor = anchor.replace(day=28) + timedelta(days=rng.randint(0, 3))
    relative = {"relative_date": 1.0, "date_without_anchor": 1.0, "quoted_current": 0.0}
    style = {
        "relative": relative.get(tag, 0.35),
        "words": 1.0 if tag == "number_words" else 0.2,
    }

    def pick(slot: Slot) -> dict:
        return _pick_value(slot, anchor, rng, style, bank)

    def label(slot: Slot) -> str:
        return slot.label_en if english else slot.label_ar

    required = [s for s in tool.slots if not s.optional]
    optional = [s for s in tool.slots if s.optional]
    if tag == "optional_omitted":  # leave out at least one, and often all of them
        kept = rng.sample(optional, rng.choice((0, 0, rng.randrange(len(optional)))))
    else:
        kept = [s for s in optional if rng.random() < 0.5]
    values = {s.key: pick(s) for s in tool.slots if s in required or s in kept}

    def ensure(slots: list[Slot]) -> Slot:
        """Return a stated slot from ``slots``, stating one when none is."""
        stated = [s for s in slots if s.key in values]
        slot = rng.choice(stated or slots)
        values.setdefault(slot.key, pick(slot))
        return slot

    dated = None
    if tag in {"relative_date", "date_without_anchor"}:
        kinds = base.DATE_KINDS | ({"span"} if tag == "relative_date" else set())
        dated = ensure([s for s in tool.slots if s.kind in kinds])
    elif tag == "number_words":
        kinds = {"count", "money", "percent", "minutes", "decimal"}
        ensure([s for s in tool.slots if s.kind in kinds])
    elif tag == "alias":
        slot = ensure([s for s in _aliases(tool) if _alias_options(s)])
        option = rng.choice(_alias_options(slot))
        values[slot.key] = {"args": {slot.key: option[0]}, "spec": option}

    format_slot = None
    if tag == "formatted":
        slot = ensure(_city_slots(tool))
        city = values[slot.key]["args"][slot.key]
        full = tuple(new.FULL_CITY[name] for name in city)
        form = rng.choice(("full", "full_with_format", "city_with_format"))
        values[slot.key] = {
            "args": {slot.key: full},
            "spec": city if form == "city_with_format" else full,
        }
        format_slot = slot.key if form != "full" else None

    missing = answer = old = english_slot = None
    if tag == "code_switch":
        english_slot = ensure([s for s in tool.slots if s.kind == "enum"]).key
    elif tag in {"missing", "missing_explicit"}:
        slot = rng.choice(required)
        missing, name = slot.key, label(slot)
        if slot.kind == "span":  # the start is known, the end cannot be derived
            values[slot.key] = {**values[slot.key], "open": True}
            missing = slot.key.split("+")[1]
            name = slot.data[4 if english else 3]
        else:
            del values[slot.key]
        answer = rng.choice(tx.QUESTIONS[voice]).replace("{}", name)
    elif tag == "unsupported":
        slot = rng.choice([s for s in tool.slots if s.other])
        values[slot.key] = {"args": {}, "spec": (None, *slot.other)}
        shown = base._plain(slot.other[1]) if english else slot.other[0]
        options = [
            base._plain(o[2]) if english else tx.pick(o[1], dialect) for o in slot.data
        ]
        answer = rng.choice(UNAVAILABLE[lang]).format(
            x=shown, all=(", " if english else "، ").join(options)
        )

    if tag == "correction":
        slot = rng.choice(base._correctable(tool))
        old = dict(values)
        while old[slot.key]["args"] == values[slot.key]["args"]:
            old[slot.key] = pick(slot)
        phrase, _ = _phrase(tool, old, lang, dialect, rng)
        _, segments = _phrase(tool, values, lang, dialect, rng)
        prompt = base._sentence(tool, phrase, lang, dialect, rng, bank)
        fix = rng.choice(tx.CORRECTIONS[bank][voice])
        prompt = f"{prompt} {fix.replace('{}', segments[slot.key])}"
    else:
        phrase, segments = _phrase(tool, values, lang, dialect, rng, english_slot)
        prompt = base._sentence(tool, phrase, lang, dialect, rng, bank)

    if tag == "missing_explicit":
        prompt = f"{prompt} {tx.UNDECIDED[bank][voice].replace('{}', name)}"
    elif tag == "optional_omitted":
        left_open = _open_optionals(tool, values)
        if left_open and rng.random() < 0.3:
            name = label(rng.choice(left_open))
            prompt = f"{prompt} {NO_PREFERENCE[bank][voice].replace('{}', name)}"
    elif tag == "quoted_current":
        previous = dict(values)
        while all(previous[k]["args"] == values[k]["args"] for k in values):
            previous = {s.key: pick(s) for s in tool.slots if s.key in values}
        quote, _ = _phrase(tool, previous, lang, "msa", rng)
        quote = f"{tool.verb} {quote}" if tool.verb and not english else quote
        prompt = rng.choice(tx.OLD_REQUESTS[bank][lang]).replace("{}", quote) + prompt
    elif tag == "outside":
        answer = (
            "None of the available tools can help with this request."
            if english
            else "لا تتوفر لدي أداة مناسبة لهذا الطلب ضمن الأدوات المتاحة."
        )
        if not english and rng.random() < 0.5:
            head = base.BARE_HEADS.get(tool.name)
            name = head[0] if head else tx.pick(tool.ar, "msa").replace("{}", "")
            answer = f"لا أملك أداة تساعد في {tool.verb or 'معرفة'} {name.strip()}."
    elif tag == "text_task":
        kind = rng.choice(("translate", "summary"))
        quote, _ = _phrase(tool, values, lang, "msa", rng)
        quoted = base._sentence(tool, quote, lang, "msa", rng, bank)
        prompt = tx.TEXT_TASKS[bank][kind][voice].replace("{}", quoted)
        target = lang if kind == "summary" else "ar" if english else "en"
        meaning, _ = _phrase(tool, values, target, "msa", rng)
        if kind == "translate":
            answer = base._sentence(tool, meaning, target, "msa", rng, "train")
        elif english:
            answer = f"The message asks {'to' if tool.verb else 'for'} {meaning}."
        else:
            answer = f"تطلب الرسالة {tool.verb or 'معرفة'} {meaning}."
    elif tag == "cancelled":
        if english:
            idea = phrase if tool.verb else f"check {phrase}"
            answer = "Understood. I won't take any action."
        else:
            know = tx.pick(tx.KNOW, dialect) if bank == "train" else "معرفة"
            idea = f"{tool.verb or know} {phrase}"
            answer = "حسنًا، لن أنفذ أي إجراء."
        prompt = tx.CANCELLED[bank][voice].replace("{}", idea)
    elif tag == "general":
        prompt, answer = base._general(lang, rng, bank)

    has_request = tag not in {"describe_tool", "general", "text_task"}
    needs_anchor = any(
        v.get("needs_anchor") for g in (values, old or {}) for v in g.values()
    )
    if tag == "date_without_anchor":
        frame = dated.seg_en if english else tx.pick(dated.seg_ar, dialect)
        before = frame.removeprefix("، ").split("{}")[0]
        spoken = segments[dated.key].removeprefix(before)
        answer = (
            f"I don't know today's date. Which date do you mean by \"{spoken}\"?"
            if english
            else f"لا أعرف تاريخ اليوم. ما التاريخ المقصود بـ«{spoken}»؟"
        )
        missing = dated.key
    elif has_request and (needs_anchor or rng.random() < 0.15):
        prompt = base._anchor_text(anchor, lang, dialect, rng, bank) + prompt

    most = 3 if tag == "optional_omitted" else 2
    extras = rng.randint(tag == "optional_omitted", most) if rng.random() < 0.7 else 0
    schema, mapping, unused = build_schema(tool, rng, bank, extras, format_slot)
    if tag == "describe_tool":
        prompt, answer = _describe(tool, unused, lang, bank, rng)
    if has_request and tag != "cancelled":
        prompt = rng.choice(tx.GREETINGS[bank][lang]) + prompt
    if tag == "noise":
        prompt = tx.add_noise(prompt, rng)

    others = [t for t in SPLITS[split] if t.name != tool.name]
    rng.shuffle(others)
    if tag == "similar_tools":
        others.sort(key=lambda t: t.verb != tool.verb)
    extra = 2 if tag == "similar_tools" else rng.choice((0, 1, 1, 1, 2, 2))
    offered = [] if tag == "outside" else [schema]
    for other in others[: max(extra, 1) if tag == "outside" else extra]:
        offered.append(build_schema(_vary(other, rng), rng, bank, rng.randint(0, 1))[0])
    text = prompt + (answer or "")
    while len(offered) > 1 and len(text + base._json(offered)) > base.MAX_CHARACTERS:
        offered.pop()  # keep every row under the 768-token training limit
    rng.shuffle(offered)

    call = tag in CALLS
    arguments = _arguments(tool, values, mapping, english) if call else None
    function = {"name": tool.name, "arguments": arguments}
    target = {"role": "assistant"} | (
        {"tool_calls": [{"type": "function", "function": function}]}
        if call
        else {"content": answer}
    )
    return {
        "language": lang,
        "dialect": None if english else dialect,
        "domain": tool.name,
        "split": split,
        "tags": [tag],
        "user_utterance": prompt,
        "available_tools": offered,
        "should_call_tool": call,
        "expected_tool_name": tool.name if call else None,
        "expected_arguments": arguments,
        "missing_argument": missing,
        "reference_date": anchor.isoformat(),
        "review_status": "draft",
        "messages": [{"role": "user", "content": prompt}, target],
    }


def _arguments(tool: Tool, values: dict, mapping: dict, english: bool) -> dict:
    """Collect stated values only, in schema form."""
    arguments = {}
    for slot in tool.slots:
        for key, value in values.get(slot.key, {"args": {}})["args"].items():
            if slot.kind == "text":
                value = value[english]
            elif slot.kind == "enum":
                value = mapping.get(key, {}).get(value, value)
            arguments[key] = value
    return arguments


def _describe(
    tool: Tool, extras: list[tuple], lang: str, bank: str, rng: random.Random
) -> tuple[str, str]:
    """Ask what a tool needs; the answer separates required from optional inputs."""
    english = lang == "en"

    def names(slots: list[Slot]) -> list[str]:
        out = []
        for slot in slots:
            out.append(slot.label_en if english else slot.label_ar)
            if slot.kind == "span":
                out.append(slot.data[4 if english else 3])
        return out

    needed = names([s for s in tool.slots if not s.optional])
    other = names([s for s in tool.slots if s.optional])
    other += [e[2].lower() if english else e[3] for e in extras]
    if english:
        prompts = (
            (
                f"What does {tool.name} need? Don't run it yet.",
                f"Just explain the inputs of {tool.name}, nothing else.",
            )
            if bank == "train"
            else (f"Before I use {tool.name}, which details should I prepare?",)
        )
        more = f" Optional: {', '.join(other)}." if other else ""
        return (
            rng.choice(prompts),
            f"It needs {', '.join(needed)}.{more} I have not run it.",
        )
    prompts = (
        (
            f"ما المعلومات التي تحتاجها أداة {tool.name}؟ لا تشغلها الآن.",
            f"أريد شرح مدخلات {tool.name} فقط من دون تشغيلها.",
        )
        if bank == "train"
        else (f"قبل أن أستخدم {tool.name}، ما البيانات التي علي تجهيزها؟",)
    )
    more = f" واختياريًا: {'، '.join(other)}." if other else ""
    return (
        rng.choice(prompts),
        f"تحتاج الأداة إلى: {'، '.join(needed)}.{more} لم أشغلها.",
    )


def _schedule(lang: str, count: int, rng: random.Random) -> list[str]:
    shares = dict(CALLS | NO_CALLS)
    for tag, only in ONE_LANGUAGE.items():
        if lang != only:
            shares["direct"] += shares.pop(tag)
    tags = [k for k, share in shares.items() for _ in range(count * share // 100)]
    tags += ["direct"] * (count - len(tags))
    rng.shuffle(tags)
    return tags


def build_split(split: str, seen: set[str] | None = None) -> list[dict]:
    """Build a deterministic split, balancing tools and dialects within each tag."""
    rng = random.Random(f"{SEED}-{split}")
    seen = set() if seen is None else seen
    tools = SPLITS[split]
    dialects = ["msa", "msa", *tuple(tx.DIALECTS)[1:]]
    used: dict[tuple, int] = {}
    rows = []
    for lang, count in COUNTS[split].items():
        for index, tag in enumerate(_schedule(lang, count, rng)):
            if not any(_eligible(t, tag) for t in tools):
                tag = "direct"  # this split has no tool for the category
            eligible = [t for t in tools if _eligible(t, tag)]
            low = min(used.get((lang, tag, t.name), 0) for t in eligible)
            tool = rng.choice(
                [t for t in eligible if used.get((lang, tag, t.name), 0) == low]
            )
            used[lang, tag, tool.name] = low + 1
            dialect = dialects[index % len(dialects)] if lang == "ar" else "msa"
            for _ in range(200):
                row = make_row(tool, tag, lang, dialect, split, rng)
                key = _normalize_prompt(row["user_utterance"])
                if key not in seen:
                    break
            else:
                raise RuntimeError(f"cannot create a new {tag} prompt for {tool.name}")
            seen.add(key)
            row = {"id": f"F112-{split}-{lang}-{index:05d}-{tag}", **row}
            to_example(row)
            rows.append(row)
    rng.shuffle(rows)
    return rows


def write_corpus(destination: Path, *, ai_reviewed: bool = False) -> dict:
    """Write all splits and a manifest; never replace an existing corpus."""
    if destination.exists():
        raise FileExistsError(f"Preserve existing corpus at {destination}")
    seen: set[str] = set()
    splits = {split: build_split(split, seen) for split in SPLITS}
    for row in (r for rows in splits.values() for r in rows if ai_reviewed):
        row["review_status"] = "ai_reviewed"
    sources = (
        "followup_v111.py",
        "followup_v111_text.py",
        "followup_v111_tools.py",
        "followup_v112.py",
        "followup_v112_tools.py",
    )
    count = sum(len(tools) for tools in SPLITS.values())
    manifest = {
        "generator_version": "1.12",
        "review_status": "ai_reviewed" if ai_reviewed else "pending",
        "linguistic_review": (
            f"AI review of samples from every category and all {count} tools, by the "
            "agent that wrote the generator; not every row, no native-speaker "
            "certification"
            if ai_reviewed
            else "not recorded"
        ),
        "format_model": QWEN_MODEL,
        "format_model_revision": QWEN_REVISION,
        "seed": SEED,
        "generator_sha256": {
            name: hashlib.sha256(
                Path(__file__).with_name(name).read_bytes()
            ).hexdigest()
            for name in sources
        },
        "split_policy": {f"{s}_rows": len(r) for s, r in splits.items()},
        "language_mix": "Bilingual: 65% Arabic, 35% English in training.",
        "design_basis": (
            "Aimed at error types seen in v1.11's final results, including BFCL: "
            "unneeded questions about optional or implied values, and value formats. "
            "No benchmark prompt, tool, or value was copied, but BFCL is no longer an "
            "untouched test for this version."
        ),
        "limitations": (
            "Synthetic templates; no native-speaker certification. Vocabulary from "
            "the reviewed Arabic evaluation errors was deliberately not added."
        ),
    }
    destination.mkdir(parents=True)
    for split, rows in splits.items():
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
        name = "development" if split == "development" else f"training.{split}"
        (destination / f"{name}.jsonl").write_bytes(data)
        manifest[f"{split}_sha256"] = hashlib.sha256(data).hexdigest()
    (destination / "training.manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/followup-v1.12"))
    parser.add_argument(
        "--ai-reviewed", action="store_true", help="record a completed AI review"
    )
    args = parser.parse_args()
    manifest = write_corpus(args.output, ai_reviewed=args.ai_reviewed)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
