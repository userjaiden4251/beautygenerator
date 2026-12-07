
import pandas as pd
import numpy as np

SKIN_TONE_MAP = {
    "light": {"fair", "light"},
    "light-medium": {"light", "light-medium"},
    "medium": {"medium", "tan"},
    "medium-deep": {"deep", "rich-deep", "tan"},
    "deep": {"deep", "rich-deep"}
}

UNDERTONE_MAP = {
    "warm-leaning": {"warm", "golden", "peach"},
    "cool-leaning": {"cool", "pink", "blue"},
    "neutral or mixed": {"neutral", "olive", "peach"}
}

def parse_labels(value):
    if pd.isna(value):
        return set()
    return {
        item.strip().lower()
        for item in str(value).split(",")
        if item.strip()
    }

def get_skin_score(product_labels, skin_tone):
    target = SKIN_TONE_MAP.get(
        str(skin_tone).strip().lower(),
        {str(skin_tone).strip().lower()}
    )

    if product_labels.intersection(target):
        return 1.0

    adjacent = {
        "deep": {"tan"},
        "medium-deep": {"medium"},
        "medium": {"light-medium", "deep"},
        "light-medium": {"medium", "light"},
        "light": {"light-medium"}
    }

    nearby = adjacent.get(str(skin_tone).strip().lower(), set())

    if product_labels.intersection(nearby):
        return 0.4

    return 0.0

def get_undertone_score(product_labels, undertone):
    target = UNDERTONE_MAP.get(
        str(undertone).strip().lower(),
        {str(undertone).strip().lower()}
    )

    return 1.0 if product_labels.intersection(target) else 0.0

def shade_name_conflict(shade_name, skin_tone):
    shade = str(shade_name).lower()
    tone = str(skin_tone).lower()

    very_light_words = ["porcelain", "alabaster", "ivory", "fair"]
    very_deep_words = ["espresso", "ebony", "mahogany", "deep dark"]

    if tone in ["deep", "medium-deep"]:
        if any(word in shade for word in very_light_words):
            return 0.0

    if tone == "light":
        if any(word in shade for word in very_deep_words):
            return 0.0

    return 1.0

def recommend_products(
    products,
    skin_profile,
    category="All",
    finish="Any",
    coverage="Any",
    max_price=50,
    top_n=5
):
    df = products.copy()

    df["price_usd"] = pd.to_numeric(
        df["price_usd"], errors="coerce"
    )

    df["rating"] = pd.to_numeric(
        df["rating"], errors="coerce"
    )

    df["num_reviews"] = pd.to_numeric(
        df["num_reviews"], errors="coerce"
    ).fillna(0)

    if str(category).lower() != "all":
        selected_category = str(category).lower().replace(" ", "_")
        df = df[
            df["category"].astype(str).str.lower()
            == selected_category
        ]

    df = df[
        df["price_usd"].notna()
        & (df["price_usd"] <= max_price)
    ].copy()

    if df.empty:
        return df

    skin_tone = skin_profile.get("skin_tone", "")
    undertone = skin_profile.get("undertone", "")

    df["skin_score"] = df.apply(
        lambda row: get_skin_score(
            parse_labels(row.get("skin_tones_suited")),
            skin_tone
        ),
        axis=1
    )

    df["undertone_score"] = df.apply(
        lambda row: get_undertone_score(
            parse_labels(row.get("undertones_suited")),
            undertone
        ),
        axis=1
    )

    df["shade_consistency"] = df["shade_name"].apply(
        lambda x: shade_name_conflict(x, skin_tone)
    )

    if str(finish).lower() != "any":
        df["finish_score"] = (
            df["finish"].astype(str).str.lower()
            == str(finish).lower()
        ).astype(float)
    else:
        df["finish_score"] = 1.0

    if str(coverage).lower() != "any":
        df["coverage_score"] = (
            df["coverage"].astype(str).str.lower()
            == str(coverage).lower()
        ).astype(float)
    else:
        df["coverage_score"] = 1.0

    df["rating_score"] = (
        df["rating"].fillna(0).clip(0, 5) / 5
    )

    review_max = np.log1p(df["num_reviews"]).max()

    if review_max > 0:
        df["review_score"] = (
            np.log1p(df["num_reviews"]) / review_max
        )
    else:
        df["review_score"] = 0.0

    def calculate_score(row):
        product_category = str(row["category"]).lower()

        if product_category in ["foundation", "concealer"]:
            score = (
                row["skin_score"] * 30
                + row["undertone_score"] * 25
                + row["shade_consistency"] * 10
                + row["finish_score"] * 10
                + row["coverage_score"] * 10
                + row["rating_score"] * 10
                + row["review_score"] * 5
            )

            if row["shade_consistency"] == 0:
                score -= 25

        elif product_category in ["blush", "lipstick", "lip_gloss"]:
            score = (
                row["undertone_score"] * 20
                + row["finish_score"] * 15
                + row["coverage_score"] * 5
                + row["rating_score"] * 40
                + row["review_score"] * 20
            )

        else:
            score = (
                row["finish_score"] * 20
                + row["rating_score"] * 55
                + row["review_score"] * 25
            )

        return round(score, 2)

    df["match_score"] = df.apply(calculate_score, axis=1)

    df = df.sort_values(
        by=["match_score", "rating", "num_reviews"],
        ascending=False
    )

    return df.head(top_n)
