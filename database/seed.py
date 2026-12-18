"""Test-only CLI seed utility for B2B Try-On Storefront verification.

Clearly separated from runtime application logic — never imported by FastAPI or React.
Reads target DATABASE_URL from environment and accepts external fixture JSON via --file
or environment variables so zero product fixtures are hardcoded inside application code.

Usage:
    python database/seed.py --file path/to/sample_catalog.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.database import SessionLocal, init_db  # noqa: E402
from app.models import Product, ProductVariant, Store  # noqa: E402


def seed_from_payload(payload: dict) -> dict[str, int]:
    """Insert or update stores, products, and variants from an external JSON payload."""
    init_db()
    db = SessionLocal()
    counts = {"stores": 0, "products": 0, "variants": 0}
    try:
        for st in payload.get("stores", []):
            store = db.query(Store).filter(Store.slug == st["slug"]).first()
            if store is None:
                store = Store(
                    name=st["name"],
                    slug=st["slug"],
                    description=st.get("description", ""),
                    currency=st.get("currency", "INR"),
                    is_active=bool(st.get("is_active", True)),
                )
                db.add(store)
                db.flush()
                counts["stores"] += 1

            for pr in st.get("products", []):
                prod = (
                    db.query(Product)
                    .filter(Product.store_id == store.id, Product.name == pr["name"])
                    .first()
                )
                if prod is None:
                    prod = Product(
                        store_id=store.id,
                        name=pr["name"],
                        brand=pr.get("brand", ""),
                        description=pr.get("description", ""),
                        garment_category=pr["garment_category"],
                        price_cents=int(pr.get("price_cents", 0)),
                        is_active=bool(pr.get("is_active", True)),
                    )
                    db.add(prod)
                    db.flush()
                    counts["products"] += 1

                for vr in pr.get("variants", []):
                    var = db.query(ProductVariant).filter(ProductVariant.sku == vr["sku"]).first()
                    if var is None:
                        var = ProductVariant(
                            product_id=prod.id,
                            sku=vr["sku"],
                            gender=vr["gender"],
                            size=vr["size"],
                            color_name=vr.get("color_name", ""),
                            stock_quantity=int(vr.get("stock_quantity", 0)),
                            front_image_url=vr["front_image_url"],
                            back_image_url=vr.get("back_image_url"),
                            detail_images_json=json.dumps(vr.get("detail_images", [])),
                            is_active=bool(vr.get("is_active", True)),
                        )
                        db.add(var)
                        counts["variants"] += 1
        db.commit()
    finally:
        db.close()
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description="Seed B2B Virtual Try-On test catalog from JSON")
    parser.add_argument("--file", required=True, help="Path to JSON catalog payload")
    args = parser.parse_args()

    payload = json.loads(Path(args.file).read_text(encoding="utf-8"))
    counts = seed_from_payload(payload)
    print(f"Seeded successfully: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
