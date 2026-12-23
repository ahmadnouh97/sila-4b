"""Arabic/English surface forms for v1.11: numbers, dates, times, money, phrasing."""

import calendar
import random
import re
from datetime import date, timedelta

DIALECTS = {
    "msa": "msa",
    "egyptian": "eg",
    "levantine": "lv",
    "gulf": "gf",
    "iraqi": "iq",
    "maghrebi": "mg",
}
INDIC = str.maketrans("0123456789.,%", "٠١٢٣٤٥٦٧٨٩٫٬٪")


def pick(text: str, dialect: str) -> str:
    """Return a dialect's wording from ``msa;eg=...``, defaulting to MSA."""
    parts = text.split(";")
    variants = dict(p.strip().split("=", 1) for p in parts[1:])
    return variants.get(DIALECTS[dialect], parts[0])


# gender, singular, dual, plural, MSA accusative singular, English forms
NOUNS = {
    "day": ("m", "يوم", "يومين", "أيام", "يومًا", "day", "days"),
    "week": ("m", "أسبوع", "أسبوعين", "أسابيع", "أسبوعًا", "week", "weeks"),
    "month": ("m", "شهر", "شهرين", "أشهر", "شهرًا", "month", "months"),
    "hour": ("f", "ساعة", "ساعتين", "ساعات", "ساعة", "hour", "hours"),
    "minute": ("f", "دقيقة", "دقيقتين", "دقائق", "دقيقة", "minute", "minutes"),
    "person": ("m", "شخص", "شخصين", "أشخاص", "شخصًا", "person", "people"),
    "ticket": ("f", "تذكرة", "تذكرتين", "تذاكر", "تذكرة", "ticket", "tickets"),
    "copy": ("f", "نسخة", "نسختين", "نسخ", "نسخة", "copy", "copies"),
    "page": ("f", "صفحة", "صفحتين", "صفحات", "صفحة", "page", "pages"),
    "chair": ("m", "كرسي", "كرسيين", "كراسي", "كرسيًا", "chair", "chairs"),
    "room": ("f", "غرفة", "غرفتين", "غرف", "غرفة", "room", "rooms"),
    "tree": ("f", "شجرة", "شجرتين", "أشجار", "شجرة", "tree", "trees"),
    "degree": ("f", "درجة", "درجتين", "درجات", "درجة", "degree", "degrees"),
    "unit": ("f", "وحدة", "وحدتين", "وحدات", "وحدة", "unit", "units"),
    "kilometre": (
        "m",
        "كيلومتر",
        "كيلومترين",
        "كيلومترات",
        "كيلومترًا",
        "kilometre",
        "kilometres",
    ),
    "kilogram": (
        "m",
        "كيلوغرام",
        "كيلوغرامين",
        "كيلوغرامات",
        "كيلوغرامًا",
        "kilogram",
        "kilograms",
    ),
    "square_metre": (
        "m",
        "متر مربع",
        "مترين مربعين",
        "أمتار مربعة",
        "مترًا مربعًا",
        "square metre",
        "square metres",
    ),
}
UNITS_M = dict(
    enumerate("واحد اثنين ثلاثة أربعة خمسة ستة سبعة ثمانية تسعة عشرة".split(), 1)
)
UNITS_F = dict(enumerate("إحدى اثنتين ثلاث أربع خمس ست سبع ثماني تسع عشر".split(), 1))
TENS = dict(enumerate("عشرين ثلاثين أربعين خمسين ستين سبعين ثمانين تسعين".split(), 2))
SOFT = {"eg", "lv", "mg"}  # dialects writing ت for ث in these number words


def _soften(text: str, code: str) -> str:
    if code in SOFT:
        for old, new in (("ثلاث", "تلات"), ("ثمان", "تمان"), ("اثنين", "اتنين")):
            text = text.replace(old, new)
    return text


def arabic_words(n: int, gender: str, dialect: str, counted: bool) -> str | None:
    """Spell an oblique-case number, or None where dialect wording is uncertain."""
    code = DIALECTS[dialect]
    if not 0 < n < 10000 or (code != "msa" and (11 <= n % 100 <= 19 or n >= 3000)):
        return None
    parts = []
    thousands, rest = divmod(n, 1000)
    if thousands:
        parts.append(
            {1: "ألف", 2: "ألفين"}.get(thousands) or f"{UNITS_M[thousands]} آلاف"
        )
    hundreds, rest = divmod(rest, 100)
    if hundreds:
        hundred = "مئة" if code == "msa" else "مية"
        stem = UNITS_F[hundreds].removesuffix("ي") if hundreds > 2 else ""
        dual = "مئتين" if code == "msa" else "ميتين"
        parts.append(dual if hundreds == 2 else stem + hundred)
    units = UNITS_F if gender == "f" and code == "msa" else UNITS_M
    if rest:
        ten, one = divmod(rest, 10)
        if rest <= 10:
            short = code != "msa" and counted and rest >= 3
            word = (UNITS_F if short else units)[rest]
            if short and rest == 8:
                word = "ثمان"
            parts.append(word)
        elif rest < 20:
            if gender == "f":
                first = {1: "إحدى", 2: "اثنتي"}.get(one, UNITS_F[one])
                parts.append(f"{first} عشرة")
            else:
                first = {1: "أحد", 2: "اثني"}.get(one, UNITS_M[one])
                parts.append(f"{first} عشر")
        else:
            first = "ثمان" if one == 8 and units is UNITS_F else units.get(one)
            parts.append(f"{first} و{TENS[ten]}" if one else TENS[ten])
    text = " و".join(parts)
    if code == "msa" and counted and n % 100 == 0 and text.endswith("ين"):
        text = text[:-1]  # construct state: مئتي ريال
    return _soften(text, code)


ENGLISH_SMALL = (
    "zero one two three four five six seven eight nine ten eleven twelve thirteen "
    "fourteen fifteen sixteen seventeen eighteen nineteen"
).split()
ENGLISH_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def english_words(n: int) -> str:
    if n < 20:
        return ENGLISH_SMALL[n]
    if n < 100:
        ten, one = divmod(n, 10)
        return ENGLISH_TENS[ten] + (f"-{ENGLISH_SMALL[one]}" if one else "")
    if n < 1000:
        head, rest = divmod(n, 100)
        tail = f" and {english_words(rest)}" if rest else ""
        return f"{ENGLISH_SMALL[head]} hundred{tail}"
    head, rest = divmod(n, 1000)
    join = " and " if rest < 100 else " "
    return f"{english_words(head)} thousand" + (
        join + english_words(rest) if rest else ""
    )


def digits(value: float, lang: str, rng: random.Random) -> str:
    text = f"{value:,}" if value >= 1000 and rng.random() < 0.4 else f"{value}"
    return text.translate(INDIC) if lang == "ar" and rng.random() < 0.25 else text


def count_phrase(
    n: int, noun: str, lang: str, dialect: str, rng: random.Random, words: bool
) -> str:
    """Inflect a counted noun; Arabic agreement depends on the last two digits."""
    gender, one, two, many, accusative, en_one, en_many = NOUNS[noun]
    if lang == "en":
        number = english_words(n) if words else str(n)
        return f"{number} {en_one if n == 1 else en_many}"
    if dialect != "msa":
        accusative = one
        many = {"أشهر": "شهور" if dialect in {"egyptian", "maghrebi"} else many}.get(
            many, many.replace("دقائق", "دقايق")
        )
    if n == 1:
        return f"{one} {'واحدة' if gender == 'f' else 'واحد'}"
    if n == 2:
        return two
    tail = n % 100
    form = many if 3 <= tail <= 10 else one if tail in {0, 1, 2} else accusative
    spelled = arabic_words(n, gender, dialect, True) if words else None
    return f"{spelled or digits(n, 'ar', rng)} {form}"


def minutes_phrase(
    n: int, lang: str, dialect: str, rng: random.Random, words: bool
) -> str:
    """Express minutes directly or as hours, halves, and quarters."""
    hours, rest = divmod(n, 60)
    if n < 60 or rest not in {0, 15, 30} or rng.random() < 0.25:
        if n == 30 and rng.random() < 0.6:
            half = "نصف ساعة" if dialect == "msa" else "نص ساعة"
            return "half an hour" if lang == "en" else half
        return count_phrase(n, "minute", lang, dialect, rng, words)
    if lang == "en":
        base = "an hour" if hours == 1 else f"{english_words(hours)} hours"
        return base + {0: "", 15: " and a quarter", 30: " and a half"}[rest]
    base = "ساعة" if hours == 1 else count_phrase(hours, "hour", lang, dialect, rng, 1)
    half = " ونصف" if dialect == "msa" else " ونص"
    return base + {0: "", 15: " وربع", 30: half}[rest]


def decimal_phrase(
    value: float, noun: str, lang: str, dialect: str, rng: random.Random, words: bool
) -> str:
    whole, half = int(value), value % 1 == 0.5
    if value == whole:
        return count_phrase(whole, noun, lang, dialect, rng, words)
    if half and words:
        if lang == "en":
            many = NOUNS[noun][6]
            return (
                f"half a {NOUNS[noun][5]}"
                if not whole
                else f"{english_words(whole)} and a half {many}"
            )
        word = "نصف" if dialect == "msa" else "نص"
        if not whole:
            return f"{word} {NOUNS[noun][1]}"
        base = count_phrase(whole, noun, lang, dialect, rng, True)
        base = NOUNS[noun][1] if whole == 1 else base
        return f"{base} و{word}"
    unit = NOUNS[noun][6] if lang == "en" else NOUNS[noun][1]
    return f"{digits(value, lang, rng)} {unit}"


MONTHS_EN = calendar.month_name
MONTHS = (
    "يناير فبراير مارس أبريل مايو يونيو يوليو أغسطس سبتمبر أكتوبر نوفمبر ديسمبر"
).split()
MONTHS_EAST = (
    "كانون الثاني,شباط,آذار,نيسان,أيار,حزيران,تموز,آب,أيلول,تشرين الأول,"
    "تشرين الثاني,كانون الأول"
).split(",")
MONTHS_MOROCCO = (
    "يناير فبراير مارس أبريل ماي يونيو يوليوز غشت شتنبر أكتوبر نونبر دجنبر"
).split()
WEEKDAYS = "الاثنين الثلاثاء الأربعاء الخميس الجمعة السبت الأحد".split()
ORDINALS = (
    "الأول الثاني الثالث الرابع الخامس السادس السابع الثامن التاسع العاشر".split()
)
RELATIVE = {
    0: "اليوم;eg=النهارده;iq=اليوم",
    1: "غدًا;eg=بكرة;lv=بكرا;gf=باجر;iq=باچر;mg=غدا",
    2: "بعد غد;eg=بعد بكرة;lv=بعد بكرا;gf=عقب باجر;iq=عكب باچر;mg=بعد غدا",
    7: "بعد أسبوع;mg=من هنا سيمانة",
    14: "بعد أسبوعين;mg=من هنا جوج سيمانات",
    -1: "أمس;eg=امبارح;lv=مبارح;iq=البارحة;mg=البارح",
    -2: "أول أمس;eg=أول امبارح;lv=أول مبارح;iq=أول البارحة;mg=أول البارح",
    -7: "قبل أسبوع;eg=من أسبوع;mg=هادي سيمانة",
}
RELATIVE_EN = {
    0: "today",
    1: "tomorrow",
    2: "the day after tomorrow",
    7: "a week from today",
    14: "two weeks from today",
    -1: "yesterday",
    -2: "the day before yesterday",
    -7: "a week ago",
}


def _ordinal_day(day: int) -> str:
    if day <= 10:
        return ORDINALS[day - 1]
    ten, one = divmod(day, 10)
    first = "الحادي" if one == 1 else ORDINALS[one - 1] if one else ""
    if ten == 1:
        return f"{first} عشر"
    tens = f"ال{TENS[ten]}"
    return f"{first} و{tens}" if one else tens


def month_name(month: int, dialect: str, rng: random.Random) -> str:
    if dialect == "maghrebi":
        return MONTHS_MOROCCO[month - 1]
    east = dialect in {"levantine", "iraqi"} and rng.random() < 0.6
    return (MONTHS_EAST if east else MONTHS)[month - 1]


def date_phrase(
    spec: tuple, lang: str, dialect: str, rng: random.Random, bare: bool
) -> str:
    """Render ('rel', offset), ('weekday', date), ('yearless', date), or absolute."""
    form, value = spec
    if form == "rel":
        if lang == "en":
            text = RELATIVE_EN.get(value)
            days = abs(value)
            if bare and not text:
                return f"{days} days from now" if value > 0 else f"{days} days ago"
            return text or (f"in {days} days" if value > 0 else f"{days} days ago")
        if value == 1 and bare and dialect == "msa":
            return "الغد"
        if value in RELATIVE:
            return pick(RELATIVE[value], dialect)
        lead = "بعد" if value > 0 else "قبل"
        lead = "من هنا" if dialect == "maghrebi" and value > 0 else lead
        days = count_phrase(abs(value), "day", lang, dialect, rng, rng.random() < 0.6)
        return f"{lead} {days}"
    if form == "weekday":
        if lang == "en":
            return f"the nearest {calendar.day_name[value.weekday()]}"
        return f"أقرب يوم {WEEKDAYS[value.weekday()].removeprefix('ال')}"
    year = "" if form == "yearless" else f" {value.year}"
    if lang == "en":
        text = (
            f"{MONTHS_EN[value.month]} {value.day}" + (f",{year}" if year else "")
            if form != "iso"
            else value.isoformat()
        )
        return text if bare else f"on {text}"
    if form == "iso":
        text = value.isoformat()
    elif form == "ordinal" and dialect == "msa":
        text = (
            f"{_ordinal_day(value.day)} من {month_name(value.month, dialect, rng)}"
            f"{year}"
        )
    else:
        text = f"{value.day} {month_name(value.month, dialect, rng)}{year}"
        text = text.translate(INDIC) if rng.random() < 0.25 else text
    return text if bare else f"يوم {text}"


def pick_date(
    anchor: date, past: bool, relative: bool, rng: random.Random
) -> tuple[date, tuple]:
    """Choose a date and how it is described; relative forms need the anchor."""
    sign = -1 if past else 1
    if relative:
        if past:
            offset = -rng.choice((1, 1, 1, 2, 2, 3, 4, 5, 7))
        else:
            offset = rng.choice((0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 4, 5, 6, 7, 9, 10, 14))
            if rng.random() < 0.12:
                value = anchor + timedelta(days=rng.randint(2, 6))
                return value, ("weekday", value)
        return anchor + timedelta(days=offset), ("rel", offset)
    value = anchor + timedelta(days=sign * rng.randint(3, 75))
    forms = ["iso", "long", "long", "ordinal"]
    return value, (rng.choice(forms), value)


HOURS = {
    8: ("الثامنة", "تمانية", "ثمان", "ثمانية", "الثمنية"),
    9: ("التاسعة", "تسعة", "تسع", "تسعة", "التسعود"),
    10: ("العاشرة", "عشرة", "عشر", "عشرة", "العشرة"),
    11: ("الحادية عشرة", None, None, None, None),
    3: ("الثالثة", "تلاتة", "ثلاث", "ثلاثة", "التلاتة"),
    4: ("الرابعة", "أربعة", "أربع", "أربعة", "الربعة"),
    6: ("السادسة", "ستة", "ست", "ستة", "الستة"),
    7: ("السابعة", "سبعة", "سبع", "سبعة", "السبعة"),
}
PERIODS = {
    "morning": "صباحًا;eg=الصبح;lv=الصبح;gf=الصبح;iq=الصبح;mg=ديال الصباح",
    "afternoon": "عصرًا;eg=العصر;lv=العصر;gf=العصر;iq=العصر;mg=ديال العشية",
    "evening": "مساءً;eg=بالليل;lv=المسا;gf=المسا;iq=المسا;mg=ديال العشية",
}


def pick_time(rng: random.Random) -> str:
    hour = rng.choice((8, 9, 10, 11, 15, 16, 18, 19, 20, 21, 22))
    return f"{hour:02d}:{rng.choice((0, 0, 15, 30, 30)):02d}"


def time_phrase(
    value: str, lang: str, dialect: str, rng: random.Random, words: bool, bare: bool
) -> str:
    hour, minute = map(int, value.split(":"))
    if rng.random() < 0.2:
        lead = "" if bare else "at "
        return f"{lead}{value}" if lang == "en" else f"الساعة {value}"
    period = "morning" if hour < 12 else "afternoon" if hour < 17 else "evening"
    short = hour if hour < 13 else hour - 12
    if lang == "en":
        lead = "" if bare else "at "
        if words:
            name = english_words(short)
            text = {0: name, 15: f"quarter past {name}", 30: f"half past {name}"}
            return f"{lead}{text[minute]} in the {period}"
        clock = f"{short}:{minute:02d}" if minute else str(short)
        return f"{lead}{clock} {'am' if hour < 12 else 'pm'}"
    code = DIALECTS[dialect]
    index = {"msa": 0, "eg": 1, "lv": 1, "gf": 2, "iq": 3, "mg": 4}[code]
    name = HOURS[short][index]
    when = pick(PERIODS[period], dialect)
    if words and name:
        tails = ("والنصف", "والربع") if code == "msa" else ("ونص", "وربع")
        tail = {0: "", 15: f" {tails[1]}", 30: f" {tails[0]}"}[minute]
        lead = "مع" if code == "mg" else "الساعة"
        return f"{lead} {name}{tail} {when}"
    clock = f"{short}:{minute:02d}" if minute else str(short)
    clock = clock.translate(INDIC) if rng.random() < 0.25 else clock
    return f"الساعة {clock} {when}"


CURRENCIES = {
    "SAR": ("ريال سعودي", "Saudi riyals"),
    "EGP": ("جنيه مصري", "Egyptian pounds"),
    "JOD": ("دينار أردني", "Jordanian dinars"),
    "AED": ("درهم إماراتي", "UAE dirhams"),
    "MAD": ("درهم مغربي", "Moroccan dirhams"),
    "IQD": ("دينار عراقي", "Iraqi dinars"),
    "USD": ("دولار أمريكي", "US dollars"),
    "EUR": ("يورو", "euros"),
}


def pick_money(rng: random.Random, words: bool) -> float:
    if words:
        return rng.choice((*range(300, 1000, 100), 1000, 1200, 1500, 1700, 3500, 4000))
    if rng.random() < 0.25:
        return rng.randint(20, 990) + rng.choice((0.5, 0.25, 0.75))
    return rng.choice((rng.randint(35, 990), rng.randint(20, 180) * 50))


def money_phrase(
    amount: float,
    currency: str,
    lang: str,
    dialect: str,
    rng: random.Random,
    words: bool,
) -> str:
    name = CURRENCIES[currency][lang == "en"]
    spelled = None
    if words and amount == int(amount):
        spelled = (
            english_words(int(amount))
            if lang == "en"
            else arabic_words(int(amount), "m", dialect, True)
        )
    return f"{spelled or digits(amount, lang, rng)} {name}"


def percent_phrase(
    value: float, lang: str, dialect: str, rng: random.Random, words: bool
) -> str:
    if lang == "en":
        if words and value == int(value):
            return f"{english_words(int(value))} percent"
        return f"{value}%"
    suffix = "بالمئة" if dialect == "msa" else "بالمية"
    if words and value == int(value):
        spelled = arabic_words(int(value), "m", dialect, False)
        if spelled:
            return f"{spelled} {suffix}"
    if rng.random() < 0.3:
        return f"{digits(value, lang, rng)} {suffix}"
    text = f"{value}%"
    return text.translate(INDIC) if rng.random() < 0.3 else text


POOLS = {
    "city": (
        ("عمّان", "Amman"),
        ("الرياض", "Riyadh"),
        ("القاهرة", "Cairo"),
        ("بغداد", "Baghdad"),
        ("الدار البيضاء", "Casablanca"),
        ("إربد", "Irbid"),
        ("جدة", "Jeddah"),
        ("البصرة", "Basra"),
        ("طنطا", "Tanta"),
        ("مراكش", "Marrakesh"),
    ),
    "city2": (
        ("الدمام", "Dammam"),
        ("العقبة", "Aqaba"),
        ("الموصل", "Mosul"),
        ("فاس", "Fez"),
        ("أسوان", "Aswan"),
        ("حلب", "Aleppo"),
    ),
    "port": (
        ("طنجة", "Tangier"),
        ("الإسكندرية", "Alexandria"),
        ("بيروت", "Beirut"),
        ("مسقط", "Muscat"),
        ("ينبع", "Yanbu"),
    ),
    "port2": (
        ("صفاقس", "Sfax"),
        ("اللاذقية", "Latakia"),
        ("ضباء", "Duba"),
        ("سفاجا", "Safaga"),
    ),
    "area": (
        ("النور", "Al Noor"),
        ("الزهور", "Al Zohour"),
        ("السلام", "Al Salam"),
        ("الياسمين", "Al Yasmin"),
        ("الروضة", "Al Rawda"),
        ("الأندلس", "Al Andalus"),
    ),
    "person": (
        ("سارة", "Sara"),
        ("يوسف", "Yousef"),
        ("ليلى", "Layla"),
        ("كريم", "Kareem"),
        ("نور", "Noor"),
        ("هدى", "Huda"),
    ),
    "topic": (
        ("دفع الفاتورة", "paying the bill"),
        ("تجديد التأمين", "renewing the insurance"),
        ("زيارة الجدة", "visiting grandmother"),
        ("سقي النباتات", "watering the plants"),
        ("شراء الهدية", "buying the gift"),
        ("اجتماع المدرسة", "the school meeting"),
    ),
}

KNOW = "معرفة;eg=أعرف;lv=أعرف;gf=أعرف;iq=أعرف;mg=نعرف"
FIRST_PERSON = {
    "حجز": "أحجز;lv=احجز;mg=نحجز",
    "استئجار": "أستأجر;eg=أأجر;lv=استأجر;iq=أأجر;mg=نكري",
    "طلب": "أطلب;lv=اطلب;mg=نطلب",
    "تسجيل": "أسجل;lv=سجل;mg=نسجل",
    "ضبط": "أضبط;eg=أظبط;lv=اضبط;mg=نضبط",
    "طباعة": "أطبع;lv=اطبع;mg=نطبع",
    "جدولة": "أجدول;lv=جدول;mg=نبرمج",
    "إضافة": "أضيف;lv=ضيف;mg=نزيد",
    "تقديم": "أقدم;lv=قدم;mg=نقدم",
    "تغيير": "أغير;lv=غير;mg=نبدل",
    "إنشاء": "أنشئ;eg=أعمل;lv=اعمل;gf=أسوي;iq=أسوي;mg=نصاوب",
    "فتح": "أفتح;lv=افتح;mg=نفتح",
    "تمديد": "أمدد;lv=مدد;mg=نمدد",
    "إرسال": "أرسل;eg=أبعت;lv=ابعت;mg=نصيفط",
}

# "Can I" and "I must" openers take a conjugated verb, never a verbal noun.
NEEDS_VERB = ("فيني", "أكدر", "بقدر", "أقدر", "نقدر", "لازم", "نفسي")

# Development and validation use wording that never appears in training frames.
OPENERS = {
    "train": {
        "msa": (
            ("أريد {}.", "أود {}.", "أرجو {}.", "هل يمكن {}؟", "أحتاج إلى {}."),
            ("أريد معرفة {}.", "أحتاج إلى معرفة {}.", "هل يمكنك أن تخبرني عن {}؟"),
        ),
        "egyptian": (
            ("عايز {}.", "ممكن {}؟", "محتاج {}."),
            ("عايز أعرف {}.", "ممكن تقولي {}؟", "محتاج أعرف {}."),
        ),
        "levantine": (
            ("بدي {}.", "فيني {}؟", "لازم {}."),
            ("بدي أعرف {}.", "فيك تحكيلي عن {}؟", "لازم أعرف {}."),
        ),
        "gulf": (
            ("أبي {}.", "أبغى {}.", "ممكن {}؟"),
            ("أبي أعرف {}.", "أبغى أعرف {}.", "ممكن أعرف {}؟"),
        ),
        "iraqi": (
            ("أريد {}.", "أكدر {}؟", "محتاج {}."),
            ("أريد أعرف {}.", "تكدر تكلي {}؟", "محتاج أعرف {}."),
        ),
        "maghrebi": (
            ("بغيت {}.", "واش ممكن {}؟", "خاصني {}."),
            ("بغيت نعرف {}.", "واش تقدر تقول ليا {}؟", "خاصني نعرف {}."),
        ),
        "en": (
            ("I'd like to {}.", "Please {}.", "Can you {}?", "I need to {}."),
            ("Tell me {}.", "I want to know {}.", "Can you check {}?"),
        ),
    },
    "held_out": {
        "msa": (
            ("ساعدني من فضلك في {}.", "أنوي {}، تول الأمر.", "مطلوب {}."),
            ("أطلعني على {}.", "أبحث عن {}.", "يهمني الاطلاع على {}."),
        ),
        "egyptian": (
            ("نفسي {}.", "ينفع {}؟"),
            ("نفسي أعرف {}.", "تعرف تجيبلي {}؟"),
        ),
        "levantine": (
            ("حابب {}.", "بقدر {}؟"),
            ("حابب أعرف {}.", "بتقدر تعطيني {}؟"),
        ),
        "gulf": (("ودي {}.", "أقدر {}؟"), ("ودي أعرف {}.", "تقدر تعطيني {}؟")),
        "iraqi": (("رايد {}.", "يصير {}؟"), ("رايد أعرف {}.", "يصير تنطيني {}؟")),
        "maghrebi": (
            ("محتاج {}.", "نقدر {}؟"),
            ("محتاج نعرف {}.", "عافاك عطيني {}."),
        ),
        "en": (
            ("Could you help me {}?", "I'm hoping to {}."),
            ("Please look up {}.", "I'm looking for {}."),
        ),
    },
}
GREETINGS = {
    "train": {
        "ar": ("", "", "", "مرحبا، ", "السلام عليكم، ", "لو سمحت، "),
        "en": ("", "", "", "Hi. ", "Hello! "),
    },
    "held_out": {
        "ar": ("", "", "أهلًا، ", "مساء الخير، "),
        "en": ("", "", "Good evening. ", "Hey! "),
    },
}
ANCHORS = {
    "train": {
        "ar": (
            "تاريخ اليوم {}. ",
            "اليوم هو {}. ",
            "للعلم، نحن في {}. ",
            "(التاريخ الحالي: {}) ",
        ),
        "en": ("Today is {}. ", "Today's date is {}. ", "(Current date: {}) "),
    },
    "held_out": {
        "ar": ("نحن الآن في تاريخ {}. ", "التاريخ عندي {}. "),
        "en": ("It is {} today. ", "My calendar says {}. "),
    },
}
CORRECTIONS = {
    "train": {
        "msa": ("عفوًا، أقصد {}.", "لا، بل {}."),
        "egyptian": ("لا استنى، أقصد {}.", "لا معلش، {}."),
        "levantine": ("لا عفوًا، قصدي {}.", "لا لحظة، {}."),
        "gulf": ("لا، أقصد {}.", "لا لحظة، {}."),
        "iraqi": ("لا، قصدي {}.", "لا لحظة، {}."),
        "maghrebi": ("لا سمح ليا، قصدت {}.", "لا، {}."),
        "en": ("Sorry, I meant {}.", "No wait, make that {}."),
    },
    "held_out": {
        "msa": ("أخطأت، الصحيح {}.",),
        "egyptian": ("غلطت، الصح {}.",),
        "levantine": ("غلطت، الصح {}.",),
        "gulf": ("غلطت، الصحيح {}.",),
        "iraqi": ("غلطت، الصحيح {}.",),
        "maghrebi": ("غلطت، الصحيح {}.",),
        "en": ("My mistake, the right one is {}.",),
    },
}
OLD_REQUESTS = {
    "train": {
        "ar": (
            "وصلتني رسالة قديمة نصها «{}» وقد ألغيت. ",
            "الطلب السابق كان «{}» ولم أعد أريده. ",
        ),
        "en": (
            'An older message said "{}" and it was cancelled. ',
            'My previous request was "{}" and I no longer want it. ',
        ),
    },
    "held_out": {
        "ar": ("في السجل ملاحظة منتهية تقول «{}». تجاهلها. ",),
        "en": ('The log has an expired note reading "{}". Ignore it. ',),
    },
}
UNDECIDED = {
    "train": {
        "msa": "لكن لم أقرر {} بعد.",
        "egyptian": "بس لسه ما قررتش {}.",
        "levantine": "بس لسا ما قررت {}.",
        "gulf": "بس للحين ما قررت {}.",
        "iraqi": "بس بعدني ما قررت {}.",
        "maghrebi": "ولكن مازال ما قررت {}.",
        "en": "I haven't decided on {} yet, though.",
    },
    "held_out": {
        "msa": "غير أني لم أحسم أمر {} بعد.",
        "egyptian": "بس مش متأكد من {}.",
        "levantine": "بس مش متأكد من {}.",
        "gulf": "بس مو متأكد من {}.",
        "iraqi": "بس مو متأكد من {}.",
        "maghrebi": "ولكن ماشي متأكد من {}.",
        "en": "I'm still unsure about {}.",
    },
}
QUESTIONS = {
    "msa": (
        "يرجى تحديد {} حتى أكمل الطلب.",
        "هل يمكنك تحديد {}؟",
        "أحتاج إلى معرفة {} قبل المتابعة.",
    ),
    "egyptian": ("محتاج أعرف {} عشان أكمل.", "ممكن تحدد {}؟"),
    "levantine": ("بدي أعرف {} لحتى كمل.", "فيك تحدد {}؟"),
    "gulf": ("أحتاج أعرف {} عشان أكمل.", "ممكن تحدد {}؟"),
    "iraqi": ("أحتاج أعرف {} حتى أكمل.", "تكدر تحدد {}؟"),
    "maghrebi": ("خاصني نعرف {} باش نكمل.", "ممكن تحدد {}؟"),
    "en": (
        "Could you tell me {}?",
        "I need {} before I can continue.",
        "Please specify {}.",
    ),
}
CANCELLED = {
    "train": {
        "msa": "كنت أريد {} لكني غيرت رأيي، لا داعي لأي شيء.",
        "egyptian": "كنت عايز {} بس غيرت رأيي، خلاص مش محتاج حاجة.",
        "levantine": "كان بدي {} بس غيرت رأيي، خلص ما بدي شي.",
        "gulf": "كنت أبي {} بس غيرت رأيي، خلاص ما أبي شي.",
        "iraqi": "كنت أريد {} بس غيرت رأيي، خلص ما أريد شي.",
        "maghrebi": "كنت بغيت {} ولكن بدلت رأيي، صافي ما بغيت والو.",
        "en": "I was going to {}, but I changed my mind. Nothing is needed.",
    },
    "held_out": {
        "msa": "صرفت النظر عن {}، فلا تفعل شيئًا.",
        "egyptian": "خلاص لغيت فكرة {}، ما تعملش حاجة.",
        "levantine": "خلص لغيت فكرة {}، ما تعمل شي.",
        "gulf": "خلاص لغيت فكرة {}، لا تسوي شي.",
        "iraqi": "خلص لغيت فكرة {}، لا تسوي شي.",
        "maghrebi": "صافي لغيت فكرة {}، ما دير والو.",
        "en": "I dropped the plan to {}, so please do nothing.",
    },
}
TEXT_TASKS = {
    "train": {
        "translate": {
            "msa": "ترجم إلى الإنجليزية: «{}»",
            "egyptian": "ترجملي للإنجليزي: «{}»",
            "levantine": "ترجملي عالإنجليزي: «{}»",
            "gulf": "ترجم لي للإنجليزي: «{}»",
            "iraqi": "ترجملي للإنكليزي: «{}»",
            "maghrebi": "ترجم ليا للإنجليزية: «{}»",
            "en": 'Translate into Arabic: "{}"',
        },
        "summary": {
            "msa": "ما المطلوب في هذه الرسالة: «{}»؟",
            "egyptian": "الرسالة دي عايزة إيه: «{}»؟",
            "levantine": "شو المطلوب بهالرسالة: «{}»؟",
            "gulf": "وش المطلوب في هالرسالة: «{}»؟",
            "iraqi": "شنو المطلوب بهاي الرسالة: «{}»؟",
            "maghrebi": "شنو المطلوب فهاد الرسالة: «{}»؟",
            "en": 'What does this message ask for: "{}"?',
        },
    },
    "held_out": {
        "translate": {
            "msa": "كيف يكتب هذا بالإنجليزية: «{}»؟",
            "egyptian": "دي تتكتب إزاي بالإنجليزي: «{}»؟",
            "levantine": "كيف بنكتب هاد بالإنجليزي: «{}»؟",
            "gulf": "كيف أكتب هذا بالإنجليزي: «{}»؟",
            "iraqi": "شلون أكتب هذا بالإنكليزي: «{}»؟",
            "maghrebi": "كيفاش نكتب هادشي بالإنجليزية: «{}»؟",
            "en": 'How do you write this in Arabic: "{}"?',
        },
        "summary": {
            "msa": "اشرح لي معنى هذه الرسالة: «{}»",
            "egyptian": "اشرحلي الرسالة دي: «{}»",
            "levantine": "اشرحلي هالرسالة: «{}»",
            "gulf": "اشرح لي هالرسالة: «{}»",
            "iraqi": "اشرحلي هاي الرسالة: «{}»",
            "maghrebi": "شرح ليا هاد الرسالة: «{}»",
            "en": 'Explain what this message means: "{}"',
        },
    },
}


def add_noise(text: str, rng: random.Random) -> str:
    """Apply common informal Arabic spelling changes, leaving other scripts alone."""
    text = re.sub("[\u064b-\u0652]", "", text)
    edits = [
        lambda s: re.sub("[أإآ]", "ا", s),
        lambda s: re.sub(r"ة\b", "ه", s),
        lambda s: re.sub(r"ى\b", "ي", s),
    ]
    for edit in rng.sample(edits, 2):
        text = edit(text)
    words = text.split(" ")
    long = [i for i, w in enumerate(words) if re.fullmatch("[\u0621-\u064a]{5,}", w)]
    if long and rng.random() < 0.5:
        i = rng.choice(long)
        words[i] = re.sub("(?<=..)([اوي])(?=.)", r"\1\1", words[i], count=1)
    return " ".join(words)
