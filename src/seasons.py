"""
Seasonal disease risk table for cassava in Bangladesh.
Cassava is planted in the pre-monsoon months and harvested in winter.
The app shows this as a calendar hint.
"""

SEASONS = {
    "winter": {
        "months": [11, 12, 1],
        "name": "Winter (Nov-Jan)",
        "name_bn": "শীতকাল (নভেম্বর-জানুয়ারি)",
        "risks": [
            ("healthy", "low", "Low disease pressure in cool dry weather"),
        ],
        "tips": "Harvest window. Select healthy mother plants for next season's cuttings.",
        "tips_bn": "ফসল তোলার সময়। পরের মৌসুমের কাটিংয়ের জন্য সুস্থ মাদার গাছ বেছে নিন।",
    },
    "pre_monsoon": {
        "months": [2, 3, 4],
        "name": "Pre-monsoon (Feb-Apr)",
        "name_bn": "বর্ষার আগে (ফেব্রুয়ারি-এপ্রিল)",
        "risks": [
            ("cmd", "high", "Whiteflies build up in hot months and spread mosaic virus"),
            ("cgm", "moderate", "Virus symptoms show as plants grow"),
            ("cbb", "moderate", "Hot spells with dew favor bacterial blight"),
        ],
        "tips": "Plant virus-free cuttings. Start whitefly control from day one.",
        "tips_bn": "ভাইরাসমুক্ত কাটিং লাগান। শুরু থেকেই সাদা মাছি দমন করুন।",
    },
    "monsoon": {
        "months": [5, 6, 7, 8],
        "name": "Monsoon (May-Aug)",
        "name_bn": "বর্ষাকাল (মে-আগস্ট)",
        "risks": [
            ("cbb", "high", "Rain splash and humidity spread bacterial blight fast"),
            ("cmd", "moderate", "Whiteflies remain active"),
        ],
        "tips": "Avoid field work on wet plants. Drain water. Check leaves weekly for blight spots.",
        "tips_bn": "ভেজা গাছে কাজ করবেন না। পানি নিষ্কাশন রাখুন। প্রতি সপ্তাহে পাতা পরীক্ষা করুন।",
    },
    "post_monsoon": {
        "months": [9, 10],
        "name": "Post-monsoon (Sep-Oct)",
        "name_bn": "বর্ষার পরে (সেপ্টেম্বর-অক্টোবর)",
        "risks": [
            ("cmd", "moderate", "Late whitefly flights can still spread mosaic"),
            ("cbsd", "moderate", "Root symptoms develop; check stems for streaks"),
        ],
        "tips": "Keep roguing infected plants. Inspect stems for brown streaks.",
        "tips_bn": "আক্রান্ত গাছ তুলতে থাকুন। ডাঁটায় বাদামি দাগ পরীক্ষা করুন।",
    },
}


def get_season(month: int = None) -> tuple:
    """Return (season_key, season_dict) for a month number (1-12)."""
    import datetime

    if month is None:
        month = datetime.date.today().month
    for key, season in SEASONS.items():
        if month in season["months"]:
            return key, season
    return "pre_monsoon", SEASONS["pre_monsoon"]


if __name__ == "__main__":
    for m in range(1, 13):
        key, season = get_season(m)
        print(f"{m:2d}: {season['name']}")
