"""Build the separate v1.11 bilingual corpus from natural requests; no model calls.

Unlike v1.8-v1.10, prompts never contain parameter names, dates may be relative
to a stated current date, and every split uses its own tools and phrasing.
"""

import argparse
import hashlib
import json
import random
import re
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

from sila import followup_v111_text as tx
from sila.audit_leakage import _normalize_prompt
from sila.followup_data import to_example
from sila.followup_v111_tools import SPLITS, Slot, Tool
from sila.generate_training_corpus import QWEN_MODEL, QWEN_REVISION

SEED = 111
MAX_CHARACTERS = 1780  # prompt, answer, and tool schemas; stays under 768 tokens
COUNTS = {
    "train": {"ar": 4500, "en": 1500},
    "validation": {"ar": 600, "en": 200},
    "development": {"ar": 320, "en": 160},
}
# Shares per 100 rows. The first group calls a tool; the second must not.
CALLS = {
    "direct": 20,
    "relative_date": 18,
    "number_words": 8,
    "correction": 6,
    "quoted_current": 4,
    "code_switch": 4,
    "noise": 4,
    "optional_omitted": 2,
    "similar_tools": 2,
}
NO_CALLS = {
    "missing": 12,
    "missing_explicit": 3,
    "date_without_anchor": 2,
    "unsupported": 5,
    "outside": 4,
    "text_task": 3,
    "cancelled": 1,
    "describe_tool": 1,
    "general": 1,
}
ARABIC_ONLY = {"code_switch", "noise"}
# Heads used when the slot that normally completes them is not mentioned.
BARE_HEADS = {
    "get_remittance_fee": ("رسوم التحويل المالي", "the transfer fee"),
    "set_zone_temperature": ("الحرارة", "set the temperature"),
    "schedule_car_wash": ("موعد غسيل", "book a car wash"),
    "quote_furniture_move": ("تكلفة نقل أثاث", "the cost of moving furniture"),
    "schedule_home_cleaning": ("خدمة تنظيف", "schedule a cleaning"),
    "schedule_plant_watering": ("ري النباتات", "schedule plant watering"),
    "check_train_delay": ("حالة القطار", "the status of my train"),
    "request_invoice_copy": ("نسخة من الفاتورة", "request a copy of my invoice"),
    "report_street_issue": ("بلاغ", "report an issue"),
    "change_delivery_slot": ("موعد التوصيل", "move my delivery"),
    "book_language_tutor": ("درس لغة", "book a language lesson"),
    "find_parking_spot": ("مواقف السيارات", "the parking spots"),
    "order_heating_fuel": ("وقود للتدفئة", "order heating fuel"),
    "submit_leave_request": ("طلب إجازة", "submit a leave request"),
    "renew_book_loan": ("استعارة كتاب", "extend a book loan"),
    "set_light_scene": ("الإضاءة", "set the lights"),
    "order_ground_spices": ("بهارات", "order spices"),
    "get_market_price": ("سعر الخضار", "the market price"),
    "quote_wall_painting": ("تكلفة الدهان", "the cost of painting"),
    "check_flight_gate": ("بوابة الرحلة", "the gate for my flight"),
    "rent_power_tool": ("أداة", "rent a tool"),
    "order_coffee_beans": ("قهوة", "order coffee"),
    "schedule_tree_pruning": ("خدمة تقليم أشجار", "schedule tree pruning"),
    "order_text_translation": ("ترجمة وثيقة", "order a document translation"),
    "log_meter_reading": ("قراءة العداد", "log the meter reading"),
}
DATE_KINDS = {"date", "past"}


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


def _plain(text: str) -> str:
    """Drop the leading words that only fit inside a sentence."""
    return re.sub("^(an?|the|to the) ", "", text)


def _pick_value(slot: Slot, anchor: date, rng: random.Random, style: dict) -> dict:
    """Choose one argument value and a language-independent description of it."""
    words = rng.random() < style["words"]
    if slot.kind == "enum":
        option = rng.choice(slot.data)
        return {"args": {slot.key: option[0]}, "spec": option}
    if slot.kind in DATE_KINDS:
        relative = rng.random() < style["relative"]
        value, spec = tx.pick_date(anchor, slot.kind == "past", relative, rng)
        return {
            "args": {slot.key: value.isoformat()},
            "spec": spec,
            "needs_anchor": spec[0] in {"rel", "weekday"},
        }
    if slot.kind == "time":
        value = tx.pick_time(rng)
    elif slot.kind == "minutes":
        value = rng.choice((20, 30, 40, 45, 50, 60, 75, 90, 120, 150, 180))
    elif slot.kind == "count":
        low, high, step = (*slot.data[1:], 1)[:3]
        value = rng.randrange(low, high + 1, step)
    elif slot.kind == "decimal":
        low, high = (*slot.data[1:], 9)[:2]
        choices = rng.choice((0.5, 0.5, 0.25, 0.75, 0))
        value = rng.randint(max(1, int(low)), int(high)) + choices
        value = int(value) if value == int(value) else value
    elif slot.kind == "percent":
        percent = rng.choice((*range(5, 80, 5), 12.5, 7.5, 2.5))
        fraction = (slot.data or ("fraction",))[0] == "fraction"
        value = round(percent / 100, 4) if fraction else percent
        return {"args": {slot.key: value}, "spec": percent, "words": words}
    elif slot.kind == "money":
        amount = tx.pick_money(rng, words)
        currency = rng.choice(tuple(tx.CURRENCIES))
        return {
            "args": {slot.key: amount, "currency": currency},
            "spec": (amount, currency),
            "words": words,
        }
    elif slot.kind == "code":
        value = f"{slot.data[0]}-{rng.randint(100, 9999)}"
    elif slot.kind == "text":
        value = rng.choice(tx.POOLS[slot.data[0]])
        return {"args": {slot.key: value}, "spec": value}
    elif slot.kind == "flag":
        value = rng.random() < 0.5
    elif slot.kind == "days":
        value = sorted(rng.sample(range(7), rng.randint(1, 3)))
        names = [tx.calendar.day_name[i].lower() for i in value]
        return {"args": {slot.key: names}, "spec": value}
    else:
        raise ValueError(f"unknown slot kind {slot.kind}")
    return {"args": {slot.key: value}, "spec": value, "words": words}


def _segment(
    slot: Slot, value: dict, lang: str, dialect: str, rng: random.Random, english: bool
) -> str:
    """Render one slot with its preposition; ``english`` code-switches enum words."""
    frame = slot.seg_en if lang == "en" else tx.pick(slot.seg_ar, dialect)
    before = frame.split("{}")[0].split()
    spec, words = value["spec"], value.get("words", False)
    if slot.kind == "enum":
        text = spec[2] if lang == "en" or english else tx.pick(spec[1], dialect)
        text = re.sub("^(an?|the) | (car|boat)$", "", text) if english else text
    elif slot.kind in DATE_KINDS:
        bare = bool(before) and before[-1] in {"من", "إلى", "بتاريخ", "from", "to"}
        text = tx.date_phrase(spec, lang, dialect, rng, bare)
    elif slot.kind == "time":
        bare = bool(before) and before[-1] in {"for", "from"}
        text = tx.time_phrase(spec, lang, dialect, rng, words, bare)
    elif slot.kind == "minutes":
        text = tx.minutes_phrase(spec, lang, dialect, rng, words)
    elif slot.kind == "count":
        text = tx.count_phrase(spec, slot.data[0], lang, dialect, rng, words)
    elif slot.kind == "decimal":
        text = tx.decimal_phrase(spec, slot.data[0], lang, dialect, rng, words)
    elif slot.kind == "percent":
        text = tx.percent_phrase(spec, lang, dialect, rng, words)
    elif slot.kind == "money":
        text = tx.money_phrase(*spec, lang, dialect, rng, words)
    elif slot.kind == "text":
        text = spec[lang == "en"]
    elif slot.kind == "flag":
        text = slot.data[(0 if spec else 2) + (lang == "en")]
        text = tx.pick(text, dialect) if lang == "ar" else text
    elif slot.kind == "days":
        if lang == "en":
            names = [tx.calendar.day_name[i] for i in spec]
            text = " and ".join(names)
        else:
            text = " و".join(tx.WEEKDAYS[i] for i in spec)
    else:
        text = spec
    if slot.kind == "days" and lang == "ar" and len(spec) == 1:
        return f"كل يوم {text.removeprefix('ال')}"
    return frame.replace("{}", text)


def _phrase(
    tool: Tool,
    values: dict[str, dict],
    lang: str,
    dialect: str,
    rng: random.Random,
    english_slot: str | None = None,
) -> tuple[str, dict[str, str]]:
    """Join the head and stated slots; returns the noun/verb phrase and segments."""
    segments = {
        s.key: _segment(s, values[s.key], lang, dialect, rng, s.key == english_slot)
        for s in tool.slots
        if s.key in values
    }
    head = tool.en if lang == "en" else tx.pick(tool.ar, dialect)
    rest = dict(segments)
    if "{}" in head:
        first = tool.slots[0].key
        if first in segments:
            head = head.replace("{}", rest.pop(first))
        elif tool.name in BARE_HEADS:
            head = BARE_HEADS[tool.name][lang == "en"]
        else:
            head = " ".join(head.replace("{}", "").split())
    ending = [
        t for t in rest.values() if t.startswith(("وتكون", "وعدد", "and ", "that "))
    ]
    middle = [t for t in rest.values() if t not in ending]
    if rng.random() < 0.4:
        rng.shuffle(middle)
    text = " ".join([head, *middle, *ending]).replace(" ،", "،")
    segments = {key: value.removeprefix("، ") for key, value in segments.items()}
    return (
        re.sub(r"\ba (?=[aeio]|u(?!se|ni))", "an ", text) if lang == "en" else text
    ), segments


def _sentence(
    tool: Tool, phrase: str, lang: str, dialect: str, rng: random.Random, bank: str
) -> str:
    voice = "en" if lang == "en" else dialect
    frame = rng.choice(tx.OPENERS[bank][voice][tool.verb is None])
    if lang == "ar" and tool.verb:
        modal = frame.startswith(tx.NEEDS_VERB)
        if dialect == "msa" or (not modal and rng.random() < 0.25):
            phrase = f"{tool.verb} {phrase}"
        else:
            phrase = f"{tx.pick(tx.FIRST_PERSON[tool.verb], dialect)} {phrase}"
    return frame.replace("{}", phrase)


def _anchor_text(anchor: date, lang: str, dialect: str, rng, bank: str) -> str:
    form = rng.choice(("iso", "long"))
    shown = tx.date_phrase((form, anchor), lang, dialect, rng, True)
    return rng.choice(tx.ANCHORS[bank][lang]).replace("{}", shown)


def build_schema(tool: Tool, rng: random.Random) -> tuple[dict, dict]:
    """Return a tool schema and its enum value map; some enums use opaque codes."""
    lang = rng.choice(("en", "en", "ar"))
    properties, required, mapping = {}, [], {}
    for slot in tool.slots:
        label = slot.label_en if lang == "en" else slot.label_ar
        label = label.removeprefix("the ").capitalize()
        prop: dict = {"type": "string", "description": label}
        note = None
        if slot.kind == "enum":
            values = [o[0] for o in slot.data]
            if rng.random() < 0.25:
                codes = [f"{rng.choice('ABCDEFGHKLMN')}{i}" for i in range(1, 9)]
                codes = rng.sample(codes, len(values))
                mapping[slot.key] = dict(zip(values, codes))
                names = [
                    _plain(o[2]) if lang == "en" else o[1].split(";")[0]
                    for o in slot.data
                ]
                note = "; ".join(f"{c} = {n}" for c, n in zip(codes, names))
                values = codes
            prop["enum"] = rng.sample(values, len(values))
        elif slot.kind in DATE_KINDS:
            prop["format"], note = "date", "YYYY-MM-DD"
        elif slot.kind == "time":
            prop["format"] = "time"
            note = "24-hour HH:MM" if lang == "en" else "HH:MM بنظام 24 ساعة"
        elif slot.kind in {"minutes", "count"}:
            prop["type"] = "integer"
            if slot.kind == "minutes":
                note = "in minutes" if lang == "en" else "بالدقائق"
        elif slot.kind == "decimal":
            prop["type"] = "number"
            note = "in kilograms" if lang == "en" else "بالكيلوغرام"
        elif slot.kind == "percent":
            prop["type"] = "number"
            if (slot.data or ("fraction",))[0] == "fraction":
                note = "ratio from 0 to 1" if lang == "en" else "نسبة بين 0 و1"
            else:
                note = "percentage, 0 to 100" if lang == "en" else "نسبة من 0 إلى 100"
        elif slot.kind == "money":
            prop["type"] = "number"
            prop["description"] = "Amount" if lang == "en" else "المبلغ"
        elif slot.kind == "text":
            note = (
                "exactly as the user wrote it" if lang == "en" else "كما كتبه المستخدم"
            )
        elif slot.kind == "flag":
            prop["type"] = "boolean"
            meaning = slot.data[1] if lang == "en" else slot.data[0]
            note = f"true = {meaning}"
        elif slot.kind == "days":
            days = [d.lower() for d in tx.calendar.day_name]
            prop["type"] = "array"
            prop["items"] = {"type": "string", "enum": days}
        if note:
            prop["description"] = (
                f"{label}, {note}" if lang == "en" else (f"{label}، {note}")
            )
        properties[slot.key] = prop
        keys = [slot.key]
        if slot.kind == "money":
            properties["currency"] = {
                "type": "string",
                "description": "Currency code" if lang == "en" else "رمز العملة",
                "enum": list(tx.CURRENCIES),
            }
            keys.append("currency")
        if not slot.optional:
            required += keys
    bare = BARE_HEADS.get(tool.name)
    if lang == "en":
        text = bare[1] if bare else " ".join(tool.en.replace("{}", "").split())
        text = text if tool.verb else f"get {text}"
        text = text[0].upper() + text[1:] + "."
    else:
        text = bare[0] if bare else " ".join(tx.pick(tool.ar, "msa").split(" {}")[:1])
        text = f"{tool.verb or 'معرفة'} {text}."
    return {
        "name": tool.name,
        "description": text,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": False,
        },
    }, mapping


def _general(lang: str, rng: random.Random, bank: str) -> tuple[str, str]:
    """Questions answerable without any tool; answers are computed, not recalled."""
    a, b = rng.randint(12, 98), rng.randint(3, 60)
    numbers = rng.sample(range(10, 99), 4)
    shown = "، ".join(map(str, numbers)), "، ".join(map(str, sorted(numbers)))
    english = ", ".join(map(str, numbers)), ", ".join(map(str, sorted(numbers)))
    choices = {
        "ar": (
            (f"كم حاصل جمع {a} و{b}؟", f"حاصل الجمع {a + b}."),
            (f"كم ناتج ضرب {a} في {b}؟", f"الناتج {a * b}."),
            (f"كم دقيقة في {b} ساعة؟", f"{b * 60} دقيقة."),
            (f"رتب هذه الأرقام من الأصغر إلى الأكبر: {shown[0]}", f"{shown[1]}."),
        ),
        "en": (
            (f"What is {a} plus {b}?", f"{a} plus {b} is {a + b}."),
            (f"What is {a} times {b}?", f"{a} times {b} is {a * b}."),
            (f"How many minutes are in {b} hours?", f"{b * 60} minutes."),
            (f"Sort these from smallest to largest: {english[0]}", f"{english[1]}."),
        ),
    }
    held_out = {
        "ar": (
            (f"كم ثانية في {b} دقيقة؟", f"{b * 60} ثانية."),
            (f"ما أكبر عدد بين {shown[0]}؟", f"أكبر عدد هو {max(numbers)}."),
            (f"اطرح {b} من {a + b}.", f"الباقي {a}."),
        ),
        "en": (
            (f"How many seconds make up {b} minutes?", f"{b * 60} seconds."),
            (f"Which is the largest: {english[0]}?", f"{max(numbers)} is the largest."),
            (f"Subtract {b} from {a + b}.", f"The result is {a}."),
        ),
    }
    return rng.choice((choices if bank == "train" else held_out)[lang])


def _correctable(tool: Tool) -> list[Slot]:
    """Required slots a user could plausibly restate on their own."""
    kinds = {"enum", "date", "time", "count", "minutes"}
    return [
        s
        for s in tool.slots
        if s.kind in kinds and not s.optional and not s.seg_ar.startswith("و")
    ]


def _eligible(tool: Tool, tag: str) -> bool:
    slots = tool.slots
    kinds = {s.kind for s in slots}
    if tag in {"relative_date", "date_without_anchor"}:
        return bool(kinds & DATE_KINDS)
    if tag == "number_words":
        return bool(kinds & {"count", "money", "percent", "minutes", "decimal"})
    if tag == "optional_omitted":
        return any(s.optional for s in slots)
    if tag == "unsupported":
        return any(s.other for s in slots)
    if tag == "code_switch":
        return "enum" in kinds
    if tag == "correction":
        return bool(_correctable(tool))
    if tag == "noise":  # verbatim string arguments must not be misspelled
        return "text" not in kinds
    return True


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
    anchor = date(2027, 1, 1) + timedelta(days=rng.randrange(720))
    if rng.random() < 0.3:  # exercise month and year boundaries
        anchor = anchor.replace(day=28) + timedelta(days=rng.randint(0, 3))
    style = {
        "relative": 1.0
        if tag in {"relative_date", "date_without_anchor"}
        else 0.0
        if tag == "quoted_current"
        else 0.35,
        "words": 1.0 if tag == "number_words" else 0.2,
    }
    values = {
        s.key: _pick_value(s, anchor, rng, style)
        for s in tool.slots
        if not s.optional or (tag != "optional_omitted" and rng.random() < 0.6)
    }
    if tag in {"relative_date", "date_without_anchor"}:  # never omit the date
        dated = [s.key for s in tool.slots if s.kind in DATE_KINDS and s.key in values]
        if not dated:
            slot = next(s for s in tool.slots if s.kind in DATE_KINDS)
            dated = [slot.key]
            values[slot.key] = _pick_value(slot, anchor, rng, style)
    by_name = {t.name: t for t in SPLITS[split]}
    schemas = {}
    schema, mapping = build_schema(tool, rng)
    missing = None
    answer = None
    required = [s for s in tool.slots if not s.optional]
    english_slot = None
    if tag == "code_switch":
        english_slot = rng.choice([s.key for s in tool.slots if s.kind == "enum"])
    if tag in {"missing", "missing_explicit"}:
        slot = rng.choice(required)
        del values[slot.key]
        missing = slot.key
        label = slot.label_en if lang == "en" else slot.label_ar
        answer = rng.choice(tx.QUESTIONS[voice]).replace("{}", label)
    elif tag == "unsupported":
        slot = rng.choice([s for s in tool.slots if s.other])
        values[slot.key] = {"args": {}, "spec": (None, *slot.other)}
    old = None
    if tag == "correction":
        slot = rng.choice(_correctable(tool))
        old = dict(values)
        while old[slot.key]["args"] == values[slot.key]["args"]:
            old[slot.key] = _pick_value(slot, anchor, rng, style)
        phrase, _ = _phrase(tool, old, lang, dialect, rng)
        _, segments = _phrase(tool, values, lang, dialect, rng)
        prompt = _sentence(tool, phrase, lang, dialect, rng, bank)
        fix = rng.choice(tx.CORRECTIONS[bank][voice]).replace("{}", segments[slot.key])
        prompt = f"{prompt} {fix}"
    else:
        phrase, segments = _phrase(tool, values, lang, dialect, rng, english_slot)
        prompt = _sentence(tool, phrase, lang, dialect, rng, bank)
    masdar = f"{tool.verb} {phrase}" if tool.verb and lang == "ar" else phrase
    if tag == "missing_explicit":
        label = slot.label_en if lang == "en" else slot.label_ar
        doubt = tx.UNDECIDED[bank][voice].replace("{}", label)
        prompt = f"{prompt} {doubt}"
    elif tag == "quoted_current":
        previous = dict(values)
        while all(previous[k]["args"] == values[k]["args"] for k in values):
            previous = {
                s.key: _pick_value(s, anchor, rng, style)
                for s in tool.slots
                if s.key in values
            }
        voice_old = "msa" if lang == "ar" else dialect
        quote, _ = _phrase(tool, previous, lang, voice_old, rng)
        quote = f"{tool.verb} {quote}" if tool.verb and lang == "ar" else quote
        prompt = rng.choice(tx.OLD_REQUESTS[bank][lang]).replace("{}", quote) + prompt
    elif tag == "unsupported":
        shown = slot.other[lang == "en"]
        options = [
            _plain(o[2]) if lang == "en" else tx.pick(o[1], dialect) for o in slot.data
        ]
        if lang == "en":
            shown = _plain(shown)
            answer = (
                f'"{shown}" is not available. The options are: {", ".join(options)}. '
                "Which would you like?"
            )
        else:
            answer = f"الخيار «{shown}» غير متاح. الخيارات المتاحة: "
            answer += f"{'، '.join(options)}. ماذا تفضل؟"
    elif tag == "outside":
        answer = (
            "None of the available tools can help with this request."
            if lang == "en"
            else "لا تتوفر لدي أداة مناسبة لهذا الطلب ضمن الأدوات المتاحة."
        )
        if rng.random() < 0.5:
            head = BARE_HEADS.get(tool.name)
            name = (
                (head[0] if head else tx.pick(tool.ar, "msa").replace("{}", "").strip())
                if lang == "ar"
                else None
            )
            if name:
                answer = f"لا أملك أداة تساعد في {tool.verb or 'معرفة'} {name}."
    elif tag == "text_task":
        kind = rng.choice(("translate", "summary"))
        quoted_voice = "msa" if lang == "ar" else dialect
        quote, _ = _phrase(tool, values, lang, quoted_voice, rng)
        quoted = _sentence(tool, quote, lang, quoted_voice, rng, bank)
        prompt = tx.TEXT_TASKS[bank][kind][voice].replace("{}", quoted)
        target = lang if kind == "summary" else "en" if lang == "ar" else "ar"
        meaning, _ = _phrase(tool, values, target, "msa", rng)
        if kind == "translate":
            answer = _sentence(tool, meaning, target, "msa", rng, "train")
        elif lang == "en":
            verb = "asks to" if tool.verb else "asks for"
            answer = f"The message {verb} {meaning}."
        else:
            answer = f"تطلب الرسالة {tool.verb or 'معرفة'} {meaning}."
    elif tag == "cancelled":
        if lang == "en":
            idea = phrase if tool.verb else f"check {phrase}"
            answer = "Understood. I won't take any action."
        else:
            know = tx.pick(tx.KNOW, dialect) if bank == "train" else "معرفة"
            idea = masdar if tool.verb else f"{know} {phrase}"
            answer = "حسنًا، لن أنفذ أي إجراء."
        prompt = tx.CANCELLED[bank][voice].replace("{}", idea)
    elif tag == "describe_tool":
        labels = [s.label_en if lang == "en" else s.label_ar for s in required]
        if lang == "en":
            prompt = (
                rng.choice(
                    (
                        f"What does {tool.name} need? Don't run it yet.",
                        f"Just explain the inputs of {tool.name}, nothing else.",
                    )
                )
                if bank == "train"
                else f"Before I use {tool.name}, which details should I prepare?"
            )
            answer = f"It needs {', '.join(labels)}. I have not run it."
        else:
            prompt = (
                rng.choice(
                    (
                        f"ما المعلومات التي تحتاجها أداة {tool.name}؟ لا تشغلها الآن.",
                        f"أريد شرح مدخلات {tool.name} فقط من دون تشغيلها.",
                    )
                )
                if bank == "train"
                else f"قبل أن أستخدم {tool.name}، ما البيانات التي علي تجهيزها؟"
            )
            answer = f"تحتاج الأداة إلى: {'، '.join(labels)}. لم أشغلها."
    elif tag == "general":
        prompt, answer = _general(lang, rng, bank)
    needs_anchor = any(
        v.get("needs_anchor") for g in (values, old or {}) for v in g.values()
    )
    has_request = tag not in {"describe_tool", "general", "text_task"}
    if tag == "date_without_anchor":
        slot = next(s for s in tool.slots if s.key == dated[0])
        frame = slot.seg_en if lang == "en" else tx.pick(slot.seg_ar, dialect)
        frame = frame.removeprefix("، ")
        spoken = segments[slot.key].removeprefix(frame.split("{}")[0])
        answer = (
            f"I don't know today's date. Which date do you mean by \"{spoken}\"?"
            if lang == "en"
            else f"لا أعرف تاريخ اليوم. ما التاريخ المقصود بـ«{spoken}»؟"
        )
        missing = slot.key
    elif has_request and (needs_anchor or rng.random() < 0.15):
        prompt = _anchor_text(anchor, lang, dialect, rng, bank) + prompt
    if has_request and tag != "cancelled":
        prompt = rng.choice(tx.GREETINGS[bank][lang]) + prompt
    if tag == "noise":
        prompt = tx.add_noise(prompt, rng)
    others = [t for t in by_name.values() if t.name != tool.name]
    rng.shuffle(others)
    if tag == "similar_tools":
        others.sort(key=lambda t: t.verb != tool.verb)
    extra = 2 if tag == "similar_tools" else rng.choice((0, 1, 1, 1, 2, 2))
    offered = [] if tag == "outside" else [schema]
    for other in others[: max(extra, 1) if tag == "outside" else extra]:
        schemas[other.name] = build_schema(other, rng)[0]
    offered += schemas.values()
    text = prompt + (answer or "")
    while len(offered) > 1 and len(text + _json(offered)) > MAX_CHARACTERS:
        offered.pop()  # keep every row under the 768-token training limit
    rng.shuffle(offered)
    call = tag in CALLS
    arguments = None
    if call:
        arguments = {}
        for slot in tool.slots:
            for key, value in values.get(slot.key, {"args": {}})["args"].items():
                if slot.kind == "text":
                    value = value[lang == "en"]
                arguments[key] = (
                    mapping.get(key, {}).get(value, value)
                    if isinstance(value, str)
                    else value
                )
    target = (
        {
            "role": "assistant",
            "tool_calls": [
                {
                    "type": "function",
                    "function": {"name": tool.name, "arguments": arguments},
                }
            ],
        }
        if call
        else {"role": "assistant", "content": answer}
    )
    return {
        "language": lang,
        "dialect": dialect if lang == "ar" else None,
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


def _schedule(lang: str, count: int, rng: random.Random) -> list[str]:
    shares = {
        k: v
        for k, v in (CALLS | NO_CALLS).items()
        if lang == "ar" or k not in ARABIC_ONLY
    }
    if lang == "en":
        shares["direct"] += sum(CALLS[k] for k in ARABIC_ONLY)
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
            row = {"id": f"F111-{split}-{lang}-{index:05d}-{tag}", **row}
            to_example(row)
            rows.append(row)
    rng.shuffle(rows)
    return rows


def write_corpus(
    destination: Path,
    build: Callable[[str, set[str]], list[dict]] = build_split,
    *,
    ai_reviewed: bool = False,
) -> dict:
    """Write all splits and a manifest; never replace an existing corpus."""
    if destination.exists():
        raise FileExistsError(f"Preserve existing corpus at {destination}")
    seen: set[str] = set()
    splits = {split: build(split, seen) for split in SPLITS}
    if ai_reviewed:
        for rows in splits.values():
            for row in rows:
                row["review_status"] = "ai_reviewed"
    sources = ("followup_v111.py", "followup_v111_text.py", "followup_v111_tools.py")
    manifest = {
        "generator_version": "1.11",
        "review_status": "ai_reviewed" if ai_reviewed else "pending",
        "linguistic_review": (
            "AI review of samples from every category and all 62 tools, by the agent "
            "that wrote the generator; not every row, no native-speaker certification"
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
        "language_mix": (
            "Bilingual: 75% Arabic, 25% English. Earlier corpora were Arabic-only, "
            "so results are a separately labelled comparison."
        ),
        "limitations": (
            "Synthetic templates; no native-speaker certification. Vocabulary from "
            "the reviewed Arabic evaluation errors was deliberately not added."
        ),
    }
    destination.mkdir(parents=True)
    for split, rows in splits.items():
        data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode()
        name = (
            "development.jsonl" if split == "development" else f"training.{split}.jsonl"
        )
        (destination / name).write_bytes(data)
        manifest[f"{split}_sha256"] = hashlib.sha256(data).hexdigest()
    (destination / "training.manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("data/followup-v1.11"))
    parser.add_argument(
        "--ai-reviewed", action="store_true", help="record a completed AI review"
    )
    args = parser.parse_args()
    manifest = write_corpus(args.output, ai_reviewed=args.ai_reviewed)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
