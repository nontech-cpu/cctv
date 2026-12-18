-- Multi-Tenant Virtual Try-On Relational Schema (PostgreSQL 15+)
-- Fully normalized B2B Store Catalog + Custom Multi-Image Garment + 4-Angle Try-On Sessions

CREATE TABLE IF NOT EXISTS stores (
    id SERIAL PRIMARY KEY,
    name VARCHAR(160) NOT NULL,
    slug VARCHAR(120) NOT NULL UNIQUE,
    description TEXT NOT NULL DEFAULT '',
    currency VARCHAR(12) NOT NULL DEFAULT 'INR',
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS products (
    id SERIAL PRIMARY KEY,
    store_id INTEGER NOT NULL REFERENCES stores(id) ON DELETE CASCADE,
    name VARCHAR(200) NOT NULL,
    brand VARCHAR(120) NOT NULL DEFAULT '',
    description TEXT NOT NULL DEFAULT '',
    garment_category VARCHAR(32) NOT NULL CHECK (
        garment_category IN ('upper_body', 'lower_body', 'full_body', 'overall')
    ),
    price_cents INTEGER NOT NULL DEFAULT 0 CHECK (price_cents >= 0),
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_products_store_category
    ON products(store_id, garment_category) WHERE is_active = TRUE;

CREATE TABLE IF NOT EXISTS product_variants (
    id SERIAL PRIMARY KEY,
    product_id INTEGER NOT NULL REFERENCES products(id) ON DELETE CASCADE,
    sku VARCHAR(120) NOT NULL UNIQUE,
    gender VARCHAR(32) NOT NULL,
    size VARCHAR(24) NOT NULL,
    color_name VARCHAR(64) NOT NULL DEFAULT '',
    stock_quantity INTEGER NOT NULL DEFAULT 0 CHECK (stock_quantity >= 0),
    front_image_url TEXT NOT NULL,
    back_image_url TEXT NULL,
    detail_images_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_variants_live_filter
    ON product_variants(gender, size, stock_quantity)
    WHERE is_active = TRUE AND stock_quantity > 0;

CREATE TABLE IF NOT EXISTS custom_garments (
    id SERIAL PRIMARY KEY,
    title VARCHAR(200) NOT NULL DEFAULT 'Custom Outfit',
    garment_category VARCHAR(32) NOT NULL DEFAULT 'upper_body',
    gender_hint VARCHAR(32) NOT NULL DEFAULT '',
    size_hint VARCHAR(24) NOT NULL DEFAULT '',
    reference_images_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    notes TEXT NOT NULL DEFAULT '',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS tryon_sessions (
    id SERIAL PRIMARY KEY,
    job_id VARCHAR(64) NOT NULL UNIQUE,
    store_id INTEGER NULL REFERENCES stores(id) ON DELETE SET NULL,
    variant_id INTEGER NULL REFERENCES product_variants(id) ON DELETE SET NULL,
    custom_garment_id INTEGER NULL REFERENCES custom_garments(id) ON DELETE SET NULL,
    source_mode VARCHAR(32) NOT NULL DEFAULT 'custom_upload',
    selected_gender VARCHAR(32) NOT NULL DEFAULT '',
    selected_size VARCHAR(24) NOT NULL DEFAULT '',
    garment_category VARCHAR(32) NOT NULL DEFAULT 'upper_body',
    user_photo_url TEXT NOT NULL,
    user_photo_type VARCHAR(32) NOT NULL DEFAULT 'auto',
    cloth_reference_urls_json JSONB NOT NULL DEFAULT '[]'::jsonb,
    status VARCHAR(32) NOT NULL DEFAULT 'queued',
    progress_percent INTEGER NOT NULL DEFAULT 0 CHECK (progress_percent BETWEEN 0 AND 100),
    status_message TEXT NOT NULL DEFAULT '',
    error_message TEXT NOT NULL DEFAULT '',
    front_result_url TEXT NULL,
    right_result_url TEXT NULL,
    back_result_url TEXT NULL,
    left_result_url TEXT NULL,
    modal_call_id VARCHAR(128) NOT NULL DEFAULT '',
    cart_added_at TIMESTAMPTZ NULL,
    metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at TIMESTAMPTZ NULL
);

CREATE INDEX IF NOT EXISTS ix_tryon_sessions_status
    ON tryon_sessions(status, created_at DESC);
