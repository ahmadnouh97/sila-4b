"""New v1.12 tools, most with several optional parameters; each split has its own.

The slot language is the one in ``followup_v111_tools``. Three slot kinds are new
and imply a value the user never states as such: ``span`` (a start and a length
give the end date), ``party`` (named people give a count), and ``phrase`` (quoted
text gives its own language). Domains were chosen to differ from the final sets.
"""

from dataclasses import replace

from sila import followup_v111_text as tx
from sila.followup_v111_tools import (
    CITY,
    B,
    D,
    E,
    M,
    N,
    P,
    R,
    S,
    Slot,
    T,
    Tool,
    U,
    X,
    do,
    know,
)

# Additive entries only, so v1.11 output cannot change.
tx.NOUNS.update(
    {
        "night": ("f", "ليلة", "ليلتين", "ليالٍ", "ليلة", "night", "nights"),
        "card": ("f", "بطاقة", "بطاقتين", "بطاقات", "بطاقة", "card", "cards"),
        "centimetre": (
            "m",
            "سنتيمتر",
            "سنتيمترين",
            "سنتيمترات",
            "سنتيمترًا",
            "centimetre",
            "centimetres",
        ),
        "gigabyte": (
            "m",
            "غيغابايت",
            "غيغابايت",
            "غيغابايت",
            "غيغابايت",
            "gigabyte",
            "gigabytes",
        ),
        "megabit": (
            "m",
            "ميغابت",
            "ميغابت",
            "ميغابت",
            "ميغابت",
            "megabit",
            "megabits",
        ),
    }
)
tx.POOLS.update(
    {
        "podcast": (
            ("تربية النحل", "beekeeping"),
            ("تاريخ الأندلس", "the history of Al-Andalus"),
            ("ريادة الأعمال", "starting a business"),
            ("النوم الصحي", "healthy sleep"),
            ("الزراعة المنزلية", "home gardening"),
            ("السفر الاقتصادي", "budget travel"),
        ),
        "friend": (
            ("رامي", "Rami"),
            ("دانا", "Dana"),
            ("سلمى", "Salma"),
            ("فارس", "Faris"),
            ("مريم", "Maryam"),
        ),
    }
)
COUNTRIES = {
    "Jordan": ("الأردن", "Amman Irbid Aqaba"),
    "Saudi Arabia": ("السعودية", "Riyadh Jeddah Dammam Yanbu Duba"),
    "Egypt": ("مصر", "Cairo Tanta Aswan Alexandria Safaga"),
    "Iraq": ("العراق", "Baghdad Basra Mosul"),
    "Morocco": ("المغرب", "Casablanca Marrakesh Fez Tangier"),
    "Syria": ("سوريا", "Aleppo Latakia"),
    "Lebanon": ("لبنان", "Beirut"),
    "Oman": ("عُمان", "Muscat"),
    "Tunisia": ("تونس", "Sfax"),
}
_CITY_NAMES = {
    english: arabic
    for pool in ("city", "city2", "port", "port2")
    for arabic, english in tx.POOLS[pool]
}
FULL_CITY = {
    name: full
    for country, (arabic_country, cities) in COUNTRIES.items()
    for city in cities.split()
    for name, full in (
        (city, f"{city}, {country}"),
        (_CITY_NAMES[city], f"{_CITY_NAMES[city]}، {arabic_country}"),
    )
}
# Everyday English words for an existing option, never a new option.
ALIASES = {
    ("bike_type", "kids"): "children's",
    ("seating_area", "indoor"): "inside",
    ("seating_area", "window"): "next to the window",
    ("package", "exterior"): "an outside",
    ("package", "interior"): "an inside",
    ("package", "full"): "a complete",
    ("vehicle_size", "van"): "a minivan",
    ("furniture_item", "sofa"): "a couch",
    ("furniture_item", "fridge"): "a refrigerator",
    ("furniture_item", "wardrobe"): "a closet",
    ("fuel_type", "petrol"): "a gasoline",
    ("file_format", "excel"): "as a spreadsheet",
    ("file_format", "paper"): "as a printed copy",
    ("issue_type", "garbage"): "uncollected trash",
    ("issue_type", "pothole"): "a hole in the road",
    ("occasion", "newborn"): "baby",
    ("problem", "slow_internet"): "a slow connection",
    ("problem", "router_fault"): "a broken router",
    ("visitor_group", "children"): "for kids",
    ("vehicle", "truck"): "a lorry",
    ("vehicle", "motorcycle"): "a motorbike",
    ("activity", "running"): "jogging",
    ("activity", "weights"): "weightlifting",
    ("booth_position", "centre"): "in the middle",
    ("room", "hallway"): "corridor",
    ("produce", "eggplant"): "aubergine",
    # Development tools.
    ("genre", "trivia"): "quiz",
    ("genre", "cooperative"): "co-op",
    ("activity", "diving"): "for scuba diving",
    ("design", "floral"): "a flower",
    ("design", "classic"): "a traditional",
    ("source", "construction"): "building work",
}


def opt(slot: Slot) -> Slot:
    return replace(slot, optional=True)


def span(first: str, last: str, seg_ar: str, seg_en: str, noun: str, *names) -> Slot:
    """Start date plus a length; the end date is implied. names: ar/en labels."""
    return Slot(
        f"{first}+{last}", "span", names[0], names[1], seg_ar, seg_en, (noun, *names)
    )


def party(key: str, label_ar: str, label_en: str) -> Slot:
    return Slot(key, "party", label_ar, label_en, "{}", "for {}")


def phrase(key: str, label_ar: str, label_en: str, seg_ar: str, seg_en: str) -> Slot:
    return Slot(key, "phrase", label_ar, label_en, seg_ar, seg_en)


AREA = ("في حي {}", "in {}", "area")
CAP_AR, CAP_EN = "بسعر لا يتجاوز {}", "for no more than {}"

TRAIN = (
    know(
        "estimate_fuel_cost",
        "تكلفة الوقود",
        "the fuel cost",
        N(
            "distance_km",
            "المسافة",
            "the distance",
            "لمسافة {}",
            "for {}",
            "kilometre",
            12,
            900,
        ),
        opt(
            E(
                "fuel_grade",
                "نوع الوقود",
                "the fuel grade",
                (
                    ("petrol_91", "بنزين 91", "91 petrol"),
                    ("petrol_95", "بنزين 95", "95 petrol"),
                    ("diesel", "الديزل", "diesel"),
                ),
                "باستخدام {}",
                "using {}",
            )
        ),
        opt(S("city", "المدينة", "the city", "في {}", "in {}", "city")),
    ),
    know(
        "find_hiking_trails",
        "مسارات المشي الجبلي",
        "the hiking trails",
        S(
            "near_city",
            "المدينة القريبة",
            "the nearby city",
            "قرب {}",
            "near {}",
            "city",
        ),
        opt(
            E(
                "difficulty",
                "مستوى الصعوبة",
                "the difficulty",
                (
                    ("easy", "السهل", "an easy"),
                    ("moderate", "المتوسط", "a moderate"),
                    ("hard", "الصعب", "a hard"),
                ),
                "من المستوى {}",
                "at {} level",
            )
        ),
        N(
            "max_length_km",
            "أقصى طول",
            "the maximum length",
            "بطول لا يتجاوز {}",
            "no longer than {}",
            "kilometre",
            3,
            25,
            optional=True,
        ),
        B(
            "dogs_allowed",
            "السماح بالكلاب",
            "whether dogs are allowed",
            "{}",
            "{}",
            "حيث يُسمح بالكلاب",
            "where dogs are allowed",
            "حيث لا يُسمح بالكلاب",
            "where dogs are not allowed",
        ),
    ),
    know(
        "split_restaurant_bill",
        "حصة كل شخص من الفاتورة",
        "each person's share of the bill",
        M(
            "total",
            "المبلغ الإجمالي والعملة",
            "the total amount and currency",
            "بمبلغ {}",
            "on a total of {}",
        ),
        N(
            "people",
            "عدد الأشخاص",
            "the number of people",
            "مقسومة على {}",
            "split between {}",
            "person",
            3,
            14,
        ),
        R(
            "tip",
            "الإكرامية",
            "the tip",
            "مع إكرامية {}",
            "with a tip of {}",
            "percent",
            optional=True,
        ),
    ),
    know(
        "count_floor_tiles",
        "عدد البلاط المطلوب",
        "the number of floor tiles needed",
        N(
            "floor_area",
            "مساحة الأرضية",
            "the floor area",
            "لمساحة {}",
            "for {}",
            "square_metre",
            6,
            180,
        ),
        opt(
            E(
                "tile_size",
                "مقاس البلاط",
                "the tile size",
                (
                    ("30x30", "30 في 30", "30 by 30"),
                    ("60x60", "60 في 60", "60 by 60"),
                    ("80x80", "80 في 80", "80 by 80"),
                ),
                "بمقاس {}",
                "in {} size",
            )
        ),
        R(
            "waste",
            "نسبة الهدر",
            "the waste allowance",
            "مع هدر {}",
            "allowing {} for waste",
            "fraction",
            optional=True,
        ),
    ),
    know(
        "find_podcast_episodes",
        "حلقات البودكاست",
        "podcast episodes",
        S("subject", "الموضوع", "the subject", "عن {}", "about {}", "podcast"),
        opt(
            E(
                "language",
                "اللغة",
                "the language",
                (
                    ("ar", "بالعربية", "in Arabic"),
                    ("en", "بالإنجليزية", "in English"),
                    ("fr", "بالفرنسية", "in French"),
                ),
            )
        ),
        U(
            "max_minutes",
            "أقصى مدة",
            "the maximum length",
            "لا تتجاوز {}",
            "no longer than {}",
            optional=True,
        ),
    ),
    know(
        "get_pollen_level",
        "مستوى حبوب اللقاح",
        "the pollen level",
        S(*CITY),
        opt(
            E(
                "plant",
                "نوع النبات",
                "the plant",
                (
                    ("grass", "الأعشاب", "grass"),
                    ("olive", "الزيتون", "olive trees"),
                    ("cypress", "السرو", "cypress trees"),
                ),
                "من {}",
                "from {}",
            )
        ),
        D("reading_date", "التاريخ", "the date", optional=True),
    ),
    do(
        "reserve_coworking_desk",
        "حجز",
        "مكتب في مساحة عمل مشتركة",
        "book a coworking desk",
        S(*CITY),
        D("work_date", "يوم العمل", "the date"),
        opt(
            E(
                "desk_zone",
                "موقع المكتب",
                "the desk location",
                (
                    ("quiet", "في المنطقة الهادئة", "in the quiet zone"),
                    ("open", "في القاعة المفتوحة", "in the open hall"),
                    ("private", "في غرفة خاصة", "in a private room"),
                ),
                other=("في الحديقة", "in the garden"),
            )
        ),
        B(
            "extra_screen",
            "شاشة إضافية",
            "an extra screen",
            "{}",
            "{}",
            "مع شاشة إضافية",
            "with an extra screen",
            "من دون شاشة إضافية",
            "without an extra screen",
        ),
    ),
    do(
        "order_garden_soil",
        "طلب",
        "تربة زراعية",
        "order garden soil",
        X(
            "weight_kg",
            "الوزن",
            "the weight",
            "بوزن {}",
            "weighing {}",
            "kilogram",
            3,
            40,
        ),
        S("city", "المدينة", "the city", "إلى {}", "to {}", "city"),
        opt(
            E(
                "soil_use",
                "الاستخدام",
                "the intended use",
                (
                    ("pots", "للأصص", "for pots"),
                    ("lawn", "للعشب", "for a lawn"),
                    ("vegetables", "للخضار", "for vegetables"),
                ),
                other=("للصبار", "for cacti"),
            )
        ),
        D("delivery_date", "موعد التوصيل", "the delivery date", optional=True),
    ),
    know(
        "find_volunteer_events",
        "فرص التطوع",
        "volunteer opportunities",
        S(*CITY),
        opt(
            E(
                "cause",
                "المجال",
                "the cause",
                (
                    ("environment", "البيئة", "the environment"),
                    ("health", "الصحة", "health"),
                    ("education", "التعليم", "education"),
                ),
                "في مجال {}",
                "related to {}",
                other=("الرياضة", "sports"),
            )
        ),
        D("event_date", "اليوم", "the day", optional=True),
    ),
    know(
        "calculate_reading_days",
        "عدد الأيام اللازمة للقراءة",
        "the number of days needed to read",
        N(
            "book_pages",
            "عدد الصفحات",
            "the number of pages",
            "لكتاب من {}",
            "for a book of {}",
            "page",
            80,
            900,
        ),
        N(
            "pages_per_day",
            "الصفحات اليومية",
            "the daily pages",
            "بمعدل {} في اليوم",
            "at {} a day",
            "page",
            5,
            60,
            optional=True,
        ),
    ),
    know(
        "search_handmade_gifts",
        "الهدايا اليدوية",
        "handmade gifts",
        E(
            "recipient",
            "صاحب الهدية",
            "the gift recipient",
            (
                ("parent", "للوالدين", "for parents"),
                ("friend", "للأصدقاء", "for friends"),
                ("child", "للأطفال", "for children"),
            ),
            other=("للمدير", "for a manager"),
        ),
        M("max_price", "أقصى سعر", "the maximum price", CAP_AR, CAP_EN, optional=True),
        opt(S(*CITY)),
    ),
    know(
        "check_visa_slots",
        "مواعيد التأشيرة المتاحة",
        "the available visa appointments",
        E(
            "country",
            "البلد",
            "the country",
            (
                ("FR", "لفرنسا", "for France"),
                ("IT", "لإيطاليا", "for Italy"),
                ("TR", "لتركيا", "for Türkiye"),
            ),
            other=("لليابان", "for Japan"),
        ),
        opt(S(*CITY)),
        D(
            "earliest_date",
            "أقرب تاريخ مناسب",
            "the earliest date",
            "ابتداءً من {}",
            "starting from {}",
            optional=True,
        ),
    ),
    do(
        "create_study_timer",
        "إنشاء",
        "مؤقت للدراسة",
        "create a study timer",
        U("focus_minutes", "مدة التركيز", "the focus time", "لمدة {}", "for {}"),
        U(
            "break_minutes",
            "مدة الاستراحة",
            "the break length",
            "مع استراحة {}",
            "with a break of {}",
            optional=True,
        ),
        T("start_time", "وقت البدء", "the start time", optional=True),
    ),
    do(
        "print_business_cards",
        "طباعة",
        "بطاقات عمل",
        "print business cards",
        N(
            "quantity",
            "الكمية",
            "the quantity",
            "بكمية {}",
            "in a batch of {}",
            "card",
            50,
            950,
            50,
        ),
        opt(
            E(
                "finish",
                "نوع التشطيب",
                "the finish",
                (
                    ("gloss", "لامع", "a glossy"),
                    ("matte", "مطفي", "a matte"),
                    ("textured", "محبب", "a textured"),
                ),
                "بتشطيب {}",
                "with {} finish",
                other=("ذهبي", "a gold"),
            )
        ),
        D("pickup_date", "موعد الاستلام", "the pickup date", optional=True),
    ),
    know(
        "get_pool_hours",
        "مواعيد المسبح",
        "the swimming pool hours",
        S("district", "الحي", "the district", *AREA),
        opt(
            E(
                "session",
                "الفئة",
                "the session",
                (
                    ("women", "للنساء", "for women"),
                    ("families", "للعائلات", "for families"),
                    ("children", "للأطفال", "for children"),
                ),
            )
        ),
        D("visit_date", "اليوم", "the day", optional=True),
    ),
    do(
        "send_meeting_invite",
        "إرسال",
        "دعوة اجتماع",
        "send a meeting invitation",
        S("recipient", "المدعو", "the recipient", "إلى {}", "to {}", "person"),
        D("meeting_date", "موعد الاجتماع", "the meeting date"),
        T("meeting_time", "وقت الاجتماع", "the meeting time"),
        U(
            "length_minutes",
            "مدة الاجتماع",
            "the meeting length",
            "مدته {}",
            "lasting {}",
            optional=True,
        ),
        opt(
            E(
                "place",
                "مكان الاجتماع",
                "the meeting place",
                (
                    ("online", "عبر الإنترنت", "online"),
                    ("office", "في المكتب", "at the office"),
                    ("cafe", "في المقهى", "at the café"),
                ),
            )
        ),
    ),
    know(
        "estimate_moving_boxes",
        "عدد صناديق النقل اللازمة",
        "the number of moving boxes needed",
        N(
            "rooms",
            "عدد الغرف",
            "the number of rooms",
            "لبيت من {}",
            "for a home with {}",
            "room",
            2,
            7,
        ),
        opt(
            E(
                "belongings",
                "كمية الأغراض",
                "the amount of belongings",
                (
                    ("few", "قليلة", "few"),
                    ("average", "متوسطة", "an average amount of"),
                    ("many", "كثيرة", "a lot of"),
                ),
                "بأغراض {}",
                "with {} belongings",
            )
        ),
    ),
    know(
        "compare_phone_plans",
        "باقات الهاتف",
        "the phone plans",
        M(
            "max_monthly",
            "أقصى سعر شهري والعملة",
            "the maximum monthly price and currency",
            "بسعر شهري لا يتجاوز {}",
            "costing up to {} a month",
        ),
        N(
            "data_gb",
            "حجم البيانات",
            "the data allowance",
            "مع {} من الإنترنت",
            "with {} of data",
            "gigabyte",
            5,
            100,
            5,
            optional=True,
        ),
        opt(
            E(
                "billing",
                "طريقة الدفع",
                "the billing type",
                (
                    ("prepaid", "مسبق", "a prepaid"),
                    ("postpaid", "لاحق", "a postpaid"),
                ),
                "بدفع {}",
                "on {} contract",
            )
        ),
    ),
    do(
        "log_nap",
        "تسجيل",
        "قيلولة",
        "log a nap",
        U("nap_minutes", "مدة القيلولة", "the nap length", "لمدة {}", "lasting {}"),
        P("nap_date", "التاريخ", "the date", optional=True),
        opt(
            E(
                "quality",
                "جودة النوم",
                "the sleep quality",
                (
                    ("good", "جيدة", "good"),
                    ("fair", "متوسطة", "average"),
                    ("poor", "سيئة", "poor"),
                ),
                "بجودة {}",
                "with {} quality",
            )
        ),
    ),
    do(
        "set_fridge_temperature",
        "ضبط",
        "حرارة الثلاجة",
        "set the fridge temperature",
        N("celsius", "الدرجة", "the temperature", "على {}", "to {}", "degree", 2, 9),
        opt(
            E(
                "section",
                "القسم",
                "the section",
                (
                    ("vegetables", "لدرج الخضار", "for the vegetable drawer"),
                    ("main", "للقسم الرئيسي", "for the main section"),
                    ("door", "لرفوف الباب", "for the door shelves"),
                ),
                other=("للمجمد", "for the freezer"),
            )
        ),
        U("hold_minutes", "المدة", "the duration", "لمدة {}", "for {}", optional=True),
    ),
    do(
        "rent_costume",
        "استئجار",
        "زي تنكري",
        "rent a costume",
        E(
            "character",
            "الشخصية",
            "the character",
            (
                ("pirate", "لشخصية قرصان", "a pirate"),
                ("astronaut", "لشخصية رائد فضاء", "an astronaut"),
                ("king", "لشخصية ملك", "a king"),
            ),
            seg_en="for {} character",
            other=("لشخصية طباخ", "a chef"),
        ),
        D("event_date", "تاريخ المناسبة", "the event date"),
        opt(
            E(
                "size",
                "المقاس",
                "the size",
                (
                    ("S", "صغير", "a small"),
                    ("M", "متوسط", "a medium"),
                    ("L", "كبير", "a large"),
                ),
                "بمقاس {}",
                "in {} size",
            )
        ),
        N(
            "days",
            "عدد الأيام",
            "the number of days",
            "لمدة {}",
            "for {}",
            "day",
            1,
            10,
            optional=True,
        ),
    ),
    do(
        "request_parking_permit",
        "طلب",
        "تصريح وقوف",
        "request a parking permit",
        S("district", "الحي", "the district", *AREA),
        N("months", "المدة", "the duration", "لمدة {}", "for {}", "month", 1, 12),
        D(
            "valid_from",
            "بداية السريان",
            "the first valid day",
            "ابتداءً من {}",
            "starting from {}",
            optional=True,
        ),
        opt(
            E(
                "vehicle_kind",
                "نوع المركبة",
                "the vehicle type",
                (
                    ("car", "لسيارة", "for a car"),
                    ("motorbike", "لدراجة نارية", "for a motorbike"),
                    ("trailer", "لمقطورة", "for a trailer"),
                ),
                other=("لقارب", "for a boat"),
            )
        ),
    ),
    do(
        "submit_lost_item",
        "تقديم",
        "بلاغ فقدان",
        "submit a lost item report",
        E(
            "item",
            "الغرض المفقود",
            "the lost item",
            (
                ("keys", "مفاتيح", "keys"),
                ("wallet", "محفظة", "a wallet"),
                ("umbrella", "مظلة", "an umbrella"),
            ),
            "عن {}",
            "for {}",
            other=("نظارة", "glasses"),
        ),
        P("lost_on", "تاريخ الفقدان", "the day it was lost"),
        opt(S("district", "الحي", "the district", *AREA)),
        M(
            "reward",
            "المكافأة",
            "the reward",
            "مع مكافأة {}",
            "with a reward of {}",
            optional=True,
        ),
    ),
)

VALIDATION = (
    do(
        "book_pottery_class",
        "حجز",
        "حصة فخار",
        "book a pottery class",
        D("class_date", "موعد الحصة", "the class date"),
        S(*CITY),
        N(
            "seats",
            "عدد المقاعد",
            "the number of seats",
            "لعدد {}",
            "for {}",
            "person",
            3,
            9,
            optional=True,
        ),
        opt(
            E(
                "level",
                "المستوى",
                "the level",
                (
                    ("starter", "للمبتدئين", "for beginners"),
                    ("expert", "للمحترفين", "for experts"),
                ),
            )
        ),
    ),
    know(
        "estimate_cement_bags",
        "عدد أكياس الإسمنت اللازمة",
        "the number of cement bags needed",
        N(
            "area",
            "المساحة",
            "the area",
            "لمساحة {}",
            "for {}",
            "square_metre",
            5,
            120,
        ),
        N(
            "depth_cm",
            "السماكة",
            "the depth",
            "بسماكة {}",
            "at a depth of {}",
            "centimetre",
            4,
            30,
            optional=True,
        ),
    ),
    know(
        "find_art_supplies",
        "أدوات الرسم",
        "art supplies",
        E(
            "medium",
            "نوع الرسم",
            "the medium",
            (
                ("oil", "الزيتي", "oil painting"),
                ("watercolour", "المائي", "watercolour"),
                ("charcoal", "بالفحم", "charcoal drawing"),
            ),
            "للرسم {}",
            "for {}",
            other=("الرقمي", "digital art"),
        ),
        M("max_price", "أقصى سعر", "the maximum price", CAP_AR, CAP_EN, optional=True),
        opt(S(*CITY)),
    ),
)

DEVELOPMENT = (
    know(
        "find_fishing_spots",
        "أماكن صيد السمك",
        "the fishing spots",
        S(
            "coast_city",
            "المدينة الساحلية",
            "the coastal city",
            "قرب {}",
            "near {}",
            "port",
        ),
        N(
            "max_distance_km",
            "أقصى مسافة",
            "the maximum distance",
            "على مسافة لا تتجاوز {}",
            "within {}",
            "kilometre",
            3,
            60,
            optional=True,
        ),
        B(
            "boat_access",
            "إمكانية وصول القوارب",
            "boat access",
            "{}",
            "{}",
            "مع إمكانية وصول القوارب",
            "with boat access",
            "من دون وصول القوارب",
            "without boat access",
        ),
    ),
    know(
        "estimate_curtain_fabric",
        "كمية القماش اللازمة للستائر",
        "the amount of curtain fabric needed",
        N(
            "window_width_cm",
            "عرض النافذة",
            "the window width",
            "لنافذة عرضها {}",
            "for a window with a width of {}",
            "centimetre",
            80,
            320,
            5,
        ),
        N(
            "drop_cm",
            "طول الستارة",
            "the curtain length",
            "بطول {}",
            "with a drop of {}",
            "centimetre",
            120,
            300,
            5,
            optional=True,
        ),
        opt(
            E(
                "fabric",
                "نوع القماش",
                "the fabric",
                (
                    ("linen", "الكتان", "linen"),
                    ("velvet", "المخمل", "velvet"),
                    ("cotton", "القطن", "cotton"),
                ),
                "من {}",
                "in {}",
                other=("الحرير", "silk"),
            )
        ),
    ),
    know(
        "split_trip_cost",
        "نصيب كل مسافر من تكلفة الرحلة",
        "each traveller's share of the trip cost",
        M(
            "trip_total",
            "التكلفة الإجمالية والعملة",
            "the total cost and currency",
            "بإجمالي {}",
            "on a total of {}",
        ),
        N(
            "travellers",
            "عدد المسافرين",
            "the number of travellers",
            "موزعة على {}",
            "shared by {}",
            "person",
            3,
            20,
        ),
        R(
            "service_fee",
            "رسوم الخدمة",
            "the service fee",
            "مع رسوم خدمة {}",
            "plus a service fee of {}",
            "fraction",
            optional=True,
        ),
    ),
    know(
        "search_board_games",
        "ألعاب الطاولة",
        "board games",
        N(
            "players",
            "عدد اللاعبين",
            "the number of players",
            "المناسبة لعدد {}",
            "for {}",
            "person",
            3,
            10,
        ),
        U(
            "max_minutes",
            "أقصى مدة للعب",
            "the maximum playing time",
            "بمدة لا تتجاوز {}",
            "lasting no more than {}",
            optional=True,
        ),
        opt(
            E(
                "genre",
                "نوع اللعبة",
                "the genre",
                (
                    ("strategy", "الاستراتيجية", "strategy"),
                    ("trivia", "المعلومات العامة", "trivia"),
                    ("cooperative", "التعاون", "cooperative"),
                ),
                "من فئة {}",
                "in the {} category",
                other=("الكلمات", "word game"),
            )
        ),
        M("max_price", "أقصى سعر", "the maximum price", CAP_AR, CAP_EN, optional=True),
    ),
    know(
        "get_beach_conditions",
        "حالة الشاطئ",
        "the beach conditions",
        S("beach_city", "المدينة", "the city", "في {}", "in {}", "port"),
        opt(
            E(
                "activity",
                "النشاط",
                "the activity",
                (
                    ("swimming", "للسباحة", "for swimming"),
                    ("surfing", "لركوب الأمواج", "for surfing"),
                    ("diving", "للغوص", "for diving"),
                ),
                other=("للتجديف", "for rowing"),
            )
        ),
        D("on_date", "اليوم", "the day", optional=True),
    ),
    do(
        "book_rehearsal_room",
        "حجز",
        "قاعة تدريب موسيقي",
        "book a rehearsal room",
        D("rehearsal_date", "يوم التدريب", "the rehearsal date"),
        T("start_time", "وقت البدء", "the start time"),
        U("length_minutes", "المدة", "the length", "لمدة {}", "for {}", optional=True),
        opt(
            E(
                "instrument",
                "الآلة المطلوبة",
                "the instrument",
                (
                    ("drums", "طبول", "drums"),
                    ("piano", "بيانو", "a piano"),
                    ("oud", "عود", "an oud"),
                ),
                "مع {}",
                "with {}",
                other=("كمان", "a violin"),
            )
        ),
    ),
    do(
        "rent_kayak",
        "استئجار",
        "قارب كاياك",
        "rent a kayak",
        S("lake_city", "المدينة", "the city", "في {}", "in {}", "port2"),
        D("rental_date", "يوم الاستئجار", "the rental date"),
        N(
            "paddlers",
            "عدد الركاب",
            "the number of paddlers",
            "لعدد {}",
            "for {}",
            "person",
            3,
            8,
            optional=True,
        ),
        B(
            "life_jackets",
            "سترات النجاة",
            "life jackets",
            "{}",
            "{}",
            "مع سترات نجاة",
            "with life jackets",
            "من دون سترات نجاة",
            "without life jackets",
        ),
    ),
    do(
        "print_photo_calendar",
        "طباعة",
        "تقويم مصور",
        "print a photo calendar",
        N(
            "copies",
            "عدد النسخ",
            "the number of copies",
            "بعدد {}",
            "in {}",
            "copy",
            3,
            40,
        ),
        opt(
            E(
                "paper_size",
                "حجم الورق",
                "the paper size",
                (("A3", "A3", "A3"), ("A4", "A4", "A4"), ("A5", "A5", "A5")),
                "بحجم {}",
                "on {} paper",
                other=("A2", "A2"),
            )
        ),
        D("ready_by", "موعد الجاهزية", "the ready-by date", optional=True),
    ),
    do(
        "create_carpool_offer",
        "إنشاء",
        "عرض مشاركة سيارة",
        "create a carpool offer",
        S(
            "from_city",
            "مدينة الانطلاق",
            "the departure city",
            "من {}",
            "from {}",
            "city",
        ),
        S("to_city", "مدينة الوصول", "the arrival city", "إلى {}", "to {}", "city2"),
        D("ride_date", "يوم الرحلة", "the ride date"),
        N(
            "free_seats",
            "المقاعد المتاحة",
            "the number of free seats",
            "يتسع لعدد {}",
            "with space for {}",
            "person",
            3,
            6,
            optional=True,
        ),
        M(
            "seat_price",
            "سعر المقعد",
            "the seat price",
            "مقابل {} للمقعد",
            "at {} per seat",
            optional=True,
        ),
    ),
    do(
        "send_thank_you_card",
        "إرسال",
        "بطاقة شكر",
        "send a thank-you card",
        S("recipient", "المستلم", "the recipient", "إلى {}", "to {}", "friend"),
        S("city", "المدينة", "the city", "في {}", "in {}", "city"),
        opt(
            E(
                "design",
                "التصميم",
                "the design",
                (
                    ("floral", "المزهر", "a floral"),
                    ("classic", "الكلاسيكي", "a classic"),
                    ("cartoon", "الكرتوني", "a cartoon"),
                ),
                "بالتصميم {}",
                "with {} design",
                other=("الهندسي", "a geometric"),
            )
        ),
        D("send_on", "موعد الإرسال", "the sending date", optional=True),
    ),
    do(
        "submit_noise_complaint",
        "تقديم",
        "شكوى إزعاج",
        "submit a noise complaint",
        S("district", "الحي", "the district", *AREA),
        P("heard_on", "يوم الإزعاج", "the day of the noise"),
        opt(
            E(
                "source",
                "مصدر الإزعاج",
                "the source of the noise",
                (
                    ("construction", "أعمال بناء", "construction work"),
                    ("music", "موسيقى عالية", "loud music"),
                    ("machines", "آلات", "machines"),
                ),
                "بسبب {}",
                "caused by {}",
                other=("حيوانات", "animals"),
            )
        ),
        T("heard_at", "وقت الإزعاج", "the time of the noise", optional=True),
    ),
    know(
        "compare_internet_offers",
        "عروض الإنترنت المنزلي",
        "the home internet offers",
        S(*CITY),
        N(
            "min_speed_mb",
            "أقل سرعة",
            "the minimum speed",
            "بسرعة لا تقل عن {}",
            "with a speed of at least {}",
            "megabit",
            20,
            500,
            10,
            optional=True,
        ),
        M("max_price", "أقصى سعر", "the maximum price", CAP_AR, CAP_EN, optional=True),
    ),
    do(
        "log_bike_ride",
        "تسجيل",
        "جولة بالدراجة",
        "log a bike ride",
        N(
            "distance_km",
            "المسافة",
            "the distance",
            "لمسافة {}",
            "covering {}",
            "kilometre",
            3,
            95,
        ),
        U(
            "ride_minutes",
            "المدة",
            "the duration",
            "مدتها {}",
            "lasting {}",
            optional=True,
        ),
        P("ridden_on", "تاريخ الجولة", "the ride date", optional=True),
    ),
    do(
        "schedule_piano_tuning",
        "حجز",
        "موعد لدوزنة البيانو",
        "schedule a piano tuning",
        D("tuning_date", "يوم الموعد", "the appointment date"),
        S("district", "الحي", "the district", *AREA),
        T("tuning_time", "وقت الموعد", "the appointment time", optional=True),
        opt(
            E(
                "piano_type",
                "نوع البيانو",
                "the piano type",
                (
                    ("upright", "عمودي", "an upright"),
                    ("grand", "كبير", "a grand"),
                    ("digital", "رقمي", "a digital"),
                ),
                "من نوع {}",
                "for {} piano",
            )
        ),
    ),
)

NIGHTS = ("من {date} لمدة {length}", "from {date} for {length}", "night")
RETURNED = (
    "من {date} على أن أعيده بعد {length};eg=من {date} وهرجعه بعد {length};"
    "lv=من {date} وبرجعه بعد {length};gf=من {date} وأرجعه عقب {length};"
    "iq=من {date} وأرجعه بعد {length};mg=من {date} ونرجعو من بعد {length}",
    "from {date} and return it {length} later",
    "day",
)
GUESTS = ("guests", "عدد الضيوف", "the number of guests")
IMPLIED = {
    "train": (
        do(
            "reserve_mountain_cabin",
            "حجز",
            "كوخ جبلي",
            "book a mountain cabin",
            span(
                "check_in",
                "check_out",
                *NIGHTS,
                "تاريخ الوصول",
                "the check-in date",
                "تاريخ المغادرة",
                "the check-out date",
            ),
            opt(party(*GUESTS)),
        ),
        do(
            "rent_camera_kit",
            "استئجار",
            "طقم كاميرا",
            "rent a camera kit",
            span(
                "pickup_date",
                "return_date",
                *RETURNED,
                "تاريخ الاستلام",
                "the pickup date",
                "تاريخ الإعادة",
                "the return date",
            ),
        ),
        do(
            "book_cooking_workshop",
            "حجز",
            "ورشة طبخ",
            "book a cooking workshop",
            party("attendees", "عدد المشاركين", "the number of attendees"),
            D("workshop_date", "موعد الورشة", "the workshop date"),
        ),
        do(
            "book_airport_ride",
            "حجز",
            "توصيلة إلى المطار",
            "book an airport ride",
            party("passengers", "عدد الركاب", "the number of passengers"),
            D("ride_date", "يوم الرحلة", "the ride date"),
            T("pickup_time", "وقت الانطلاق", "the pickup time"),
        ),
        do(
            "add_phrase_card",
            "إضافة",
            "بطاقة تعليمية",
            "add a flashcard",
            phrase(
                "phrase", "العبارة", "the phrase", "للعبارة «{}»", 'for the phrase "{}"'
            ),
        ),
    ),
    "validation": (
        do(
            "reserve_guest_flat",
            "حجز",
            "شقة ضيوف",
            "book a guest flat",
            span(
                "arrival_date",
                "departure_date",
                *NIGHTS,
                "تاريخ الوصول",
                "the arrival date",
                "تاريخ المغادرة",
                "the departure date",
            ),
            opt(party(*GUESTS)),
        ),
    ),
    "development": (
        do(
            "reserve_campsite_pitch",
            "حجز",
            "موقع تخييم",
            "book a campsite pitch",
            span(
                "first_night",
                "leaving_date",
                "لمدة {length} تبدأ من {date}",
                "for {length} starting from {date}",
                "night",
                "أول ليلة",
                "the first night",
                "يوم المغادرة",
                "the leaving date",
            ),
            opt(party("campers", "عدد المخيمين", "the number of campers")),
        ),
        do(
            "rent_projector",
            "استئجار",
            "جهاز عرض",
            "rent a projector",
            span(
                "collect_on",
                "due_back_on",
                "أستلمه {date} وأعيده بعد {length};"
                "eg=أستلمه {date} وأرجعه بعد {length};"
                "lv=بستلمه {date} وبرجعه بعد {length};"
                "gf=أستلمه {date} وأرجعه عقب {length};"
                "iq=أستلمه {date} وأرجعه بعد {length};"
                "mg=ناخدو {date} ونرجعو من بعد {length}",
                "to collect {date} and bring back {length} later",
                "day",
                "تاريخ الاستلام",
                "the collection date",
                "تاريخ الإرجاع",
                "the due-back date",
            ),
        ),
        do(
            "book_escape_room",
            "حجز",
            "غرفة ألغاز",
            "book an escape room",
            party("team_size", "حجم الفريق", "the team size"),
            D("game_date", "يوم اللعب", "the game date"),
        ),
        do(
            "add_subtitle_line",
            "إضافة",
            "سطر ترجمة",
            "add a subtitle line",
            phrase(
                "line_text", "نص السطر", "the line text", "نصه «{}»", 'reading "{}"'
            ),
        ),
    ),
}
# Named people and how many they are, speaker included.
PEOPLE = {
    "train": (
        (
            1,
            "لي وحدي;eg=ليا لوحدي;lv=إلي لحالي;gf=لي بروحي;iq=إلي وحدي;mg=ليا بوحدي",
            "just me",
        ),
        (
            2,
            "لي ولأخي;eg=ليا ولأخويا;lv=إلي ولأخي;gf=لي ولأخوي;iq=إلي ولأخوي;"
            "mg=ليا ولخويا",
            "me and my brother",
        ),
        (
            3,
            "لي ولوالديّ;eg=ليا ولبابا وماما;lv=إلي ولأمي وأبي;gf=لي ولأمي وأبوي;"
            "iq=إلي ولأمي وأبوي;mg=ليا ولبابا وماما",
            "me and my parents",
        ),
        (
            4,
            "لي ولزوجتي وطفلينا;eg=ليا ولمراتي وولادنا الاتنين;"
            "lv=إلي ولمرتي وولادنا التنين;gf=لي ولزوجتي وعيالنا الاثنين;"
            "iq=إلي ولزوجتي وأطفالنا الاثنين;mg=ليا ولمراتي ولادنا بجوج",
            "me, my wife and our two children",
        ),
        (
            2,
            "لوالديّ;eg=لبابا وماما;lv=لأمي وأبي;gf=لأمي وأبوي;iq=لأمي وأبوي;"
            "mg=لبابا وماما",
            "my parents",
        ),
        (
            2,
            "لي ولصديقي;eg=ليا ولصاحبي;lv=إلي ولرفيقي;gf=لي ولخويي;"
            "iq=إلي ولصديقي;mg=ليا ولصاحبي",
            "me and a friend",
        ),
        (
            3,
            "لي ولزميلين;eg=ليا ولاتنين من زمايلي;lv=إلي ولاتنين من زملائي;"
            "gf=لي ولاثنين من زملائي;iq=إلي ولاثنين من زملائي;"
            "mg=ليا ولجوج ديال زملائي",
            "me and two colleagues",
        ),
        (
            6,
            "لي ولخمسة من أقاربي;eg=ليا ولخمسة من قرايبي;lv=إلي ولخمسة من قرايبي;"
            "gf=لي ولخمسة من أقاربي;iq=إلي ولخمسة من أقاربي;"
            "mg=ليا ولخمسة ديال عائلتي",
            "me and five relatives",
        ),
    ),
    "held_out": (
        (
            2,
            "لي ولأختي;eg=ليا ولأختي;lv=إلي ولأختي;gf=لي ولأختي;iq=إلي ولأختي;"
            "mg=ليا ولختي",
            "my sister and me",
        ),
        (
            4,
            "لي ولثلاثة من أصدقائي;eg=ليا ولتلاتة من صحابي;lv=إلي ولتلاتة من رفقاتي;"
            "gf=لي ولثلاثة من ربعي;iq=إلي ولثلاثة من أصدقائي;mg=ليا ولتلاتة من صحابي",
            "me and three friends",
        ),
        (
            5,
            "لي ولأربعة من زملائي;eg=ليا ولأربعة من زمايلي;lv=إلي ولأربعة من زملائي;"
            "gf=لي ولأربعة من زملائي;iq=إلي ولأربعة من زملائي;"
            "mg=ليا ولربعة ديال زملائي",
            "four colleagues and me",
        ),
        (
            3,
            "لأبنائي الثلاثة;eg=لولادي التلاتة;lv=لولادي التلاتة;gf=لعيالي الثلاثة;"
            "iq=لأطفالي الثلاثة;mg=لولادي بتلاتة",
            "my three children",
        ),
    ),
}
PHRASES = {
    "train": (
        ("صباح الخير", "ar"),
        ("شكرًا جزيلًا", "ar"),
        ("إلى اللقاء", "ar"),
        ("Good luck", "en"),
        ("See you soon", "en"),
        ("Bonne journée", "fr"),
        ("Merci beaucoup", "fr"),
        ("Buenos días", "es"),
        ("Hasta mañana", "es"),
        ("Teşekkür ederim", "tr"),
        ("Günaydın", "tr"),
        ("مع السلامة", "ar"),
        ("تصبحون على خير", "ar"),
        ("الحمد لله على السلامة", "ar"),
        ("Have a nice trip", "en"),
        ("Take care", "en"),
        ("Long time no see", "en"),
        ("À bientôt", "fr"),
        ("Bon voyage", "fr"),
        ("Bonne chance", "fr"),
        ("Mucho gusto", "es"),
        ("Hasta luego", "es"),
        ("De nada", "es"),
        ("Hoş geldiniz", "tr"),
        ("Görüşürüz", "tr"),
        ("Afiyet olsun", "tr"),
    ),
    "held_out": (
        ("كل عام وأنتم بخير", "ar"),
        ("أهلًا وسهلًا", "ar"),
        ("Welcome home", "en"),
        ("Happy birthday", "en"),
        ("Bon appétit", "fr"),
        ("À demain", "fr"),
        ("Buenas noches", "es"),
        ("İyi akşamlar", "tr"),
        ("بالتوفيق للجميع", "ar"),
        ("Congratulations to you both", "en"),
        ("Joyeux anniversaire", "fr"),
        ("Feliz cumpleaños", "es"),
        ("İyi yolculuklar", "tr"),
    ),
}
# Optional parameters that no request mentions; the right call leaves them out.
EXTRAS = {
    "train": (
        ("notes", "string", "Extra notes", "ملاحظات إضافية"),
        ("reply_language", "string", "Language of the reply", "لغة الرد"),
        ("max_results", "integer", "Maximum number of results", "أقصى عدد للنتائج"),
        ("sort_by", "string", "Sort order", "طريقة الترتيب"),
        ("include_details", "boolean", "Include full details", "إظهار التفاصيل"),
        ("send_confirmation", "boolean", "Send a confirmation", "إرسال تأكيد"),
        ("coupon", "string", "Discount coupon", "قسيمة الخصم"),
        ("contact_email", "string", "Contact email", "بريد التواصل"),
        ("timezone", "string", "Time zone", "المنطقة الزمنية"),
        ("branch", "string", "Preferred branch", "الفرع المفضل"),
        ("payment_method", "string", "Payment method", "طريقة الدفع"),
        ("rounding", "integer", "Decimal places", "عدد المنازل العشرية"),
        ("radius_km", "number", "Search radius in km", "نطاق البحث بالكيلومتر"),
        ("is_urgent", "boolean", "Mark as urgent", "طلب عاجل"),
    ),
    "held_out": (
        ("remarks", "string", "Any remarks", "أي تعليقات"),
        ("output_unit", "string", "Unit of the result", "وحدة النتيجة"),
        ("page_number", "integer", "Results page", "صفحة النتائج"),
        ("notify_me", "boolean", "Notify me about changes", "إشعاري بالتغييرات"),
        ("phone", "string", "Contact phone", "هاتف التواصل"),
        ("budget_note", "string", "Budget comment", "ملاحظة عن الميزانية"),
        ("style", "string", "Preferred style", "الأسلوب المفضل"),
        ("only_verified", "boolean", "Verified results only", "النتائج الموثقة فقط"),
    ),
}
NEW_TOOLS = {"train": TRAIN, "validation": VALIDATION, "development": DEVELOPMENT}


def all_tools(split: str) -> tuple[Tool, ...]:
    return (*NEW_TOOLS[split], *IMPLIED[split])
