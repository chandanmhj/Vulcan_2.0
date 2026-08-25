"""
Generates the unstructured text fields (merchant business description,
order/item description) used only by the LLM explanation layer -- the
transformer never sees these. This is what gives the explainer something a
flat feature table structurally can't provide.
"""

import numpy as np
from faker import Faker

fake = Faker()

ITEM_TEMPLATES = {
    "electronics": ["{brand} {product}", "wireless {product}", "{product} accessory bundle"],
    "grocery": ["monthly grocery order", "bulk {product} order", "fresh produce order"],
    "automobile_dealer": ["down payment — {product}", "full payment — {product} {year}", "service booking deposit"],
    "fashion_apparel": ["{product} — festive collection", "seasonal wardrobe order", "custom tailoring order"],
    "restaurant": ["table booking + dinner order", "catering order for event", "weekend takeaway order"],
    "travel_agency": ["flight booking — {product}", "holiday package — {product}", "visa processing fee"],
    "home_furnishing": ["{product} set — living room", "custom furniture order", "interior décor bundle"],
    "jewelry": ["{product} — wedding collection", "custom jewelry order", "gold exchange + purchase"],
    "pharmacy": ["monthly prescription refill", "medical supplies order", "wellness products order"],
    "education": ["course enrollment fee", "semester tuition payment", "certification exam fee"],
    "software_saas": ["annual subscription renewal", "team plan upgrade", "add-on module purchase"],
    "fitness_wellness": ["gym membership renewal", "personal training package", "wellness retreat booking"],
    "hardware_tools": ["bulk hardware order", "power tools purchase", "renovation supplies order"],
    "gaming_digital_goods": ["in-game currency purchase", "digital game bundle", "subscription pass"],
    "financial_services": ["insurance premium payment", "investment account funding", "loan EMI payment"],
}

BRANDS = ["Samsung", "LG", "Sony", "Bosch", "Whirlpool", "HP", "Dell", "Generic"]
PRODUCTS = ["refrigerator", "laptop", "sedan", "SUV", "sofa set", "necklace", "furniture set", "package"]


def generate_text_fields(df, merchants_df):
    fake.seed_instance(7)
    rng = np.random.default_rng(7)

    merchant_desc = merchants_df.set_index("merchant_id")["business_description"].to_dict()
    descriptions = df["merchant_id"].map(merchant_desc).fillna("General merchant")

    order_texts = []
    for cat in df["merchant_category"]:
        templates = ITEM_TEMPLATES.get(cat, ["general purchase"])
        template = rng.choice(templates)
        text = template.format(
            brand=rng.choice(BRANDS),
            product=rng.choice(PRODUCTS),
            year=rng.integers(2020, 2027),
        )
        order_texts.append(text)

    df = df.copy()
    df["merchant_business_description"] = descriptions
    df["order_item_description"] = order_texts
    df["merchant_category_declared_vs_observed_note"] = np.where(
        df["category_mismatch_flag"],
        "transaction amount inconsistent with merchant's declared category baseline",
        "consistent with merchant's declared category",
    )
    return df