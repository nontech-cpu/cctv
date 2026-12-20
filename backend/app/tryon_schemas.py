"""Pydantic schemas for the multi-tenant Virtual Try-On platform."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class TryOnConfigOut(BaseModel):
    storage_mode: str
    modal_configured: bool
    modal_dispatch_url_set: bool
    gpu_dispatch_url: str = ""
    gpu_online: bool = False
    gpu_device: str = ""
    gpu_health_error: str = ""
    colab_notebook_url: str = ""
    max_upload_mb: int
    max_model_upload_mb: int = 50
    supported_categories: list[str]
    inference_steps: int
    guidance_scale: float
    angles: list[str]
    accepted_upload_hint: str


class TryOnHealthOut(BaseModel):
    gpu_dispatch_url: str = ""
    gpu_configured: bool = False
    gpu_online: bool = False
    gpu_device: str = ""
    gpu_health_error: str = ""


class TryOnConfigUpdate(BaseModel):
    gpu_dispatch_url: str = Field(default="", max_length=512)


class StoreCreate(BaseModel):
    name: str = Field(..., min_length=2, max_length=160)
    slug: str = Field(..., min_length=2, max_length=120, pattern=r"^[a-z0-9-]+$")
    description: str = ""
    currency: str = Field(default="INR", min_length=2, max_length=12)
    is_active: bool = True


class StoreOut(BaseModel):
    id: int
    name: str
    slug: str
    description: str
    currency: str
    is_active: bool
    created_at: datetime

    model_config = {"from_attributes": True}


class ProductCreate(BaseModel):
    store_id: int
    name: str = Field(..., min_length=2, max_length=200)
    brand: str = Field(default="", max_length=120)
    description: str = ""
    garment_category: Literal["upper_body", "lower_body", "full_body", "overall"] = "upper_body"
    price_cents: int = Field(default=0, ge=0)
    is_active: bool = True


class ProductOut(BaseModel):
    id: int
    store_id: int
    name: str
    brand: str
    description: str
    garment_category: str
    price_cents: int
    is_active: bool
    created_at: datetime

    model_config = {"from_attributes": True}


class ProductVariantCreate(BaseModel):
    product_id: int
    sku: str = Field(..., min_length=2, max_length=120)
    gender: str = Field(..., min_length=1, max_length=32)
    size: str = Field(..., min_length=1, max_length=24)
    color_name: str = Field(default="", max_length=64)
    stock_quantity: int = Field(default=0, ge=0)
    front_image_url: str = Field(..., min_length=4)
    back_image_url: Optional[str] = None
    detail_images: list[str] = Field(default_factory=list)
    is_active: bool = True


class ProductVariantUpdate(BaseModel):
    stock_quantity: Optional[int] = Field(default=None, ge=0)
    front_image_url: Optional[str] = None
    back_image_url: Optional[str] = None
    detail_images: Optional[list[str]] = None
    is_active: Optional[bool] = None


class CatalogItemOut(BaseModel):
    variant_id: int
    product_id: int
    store_id: int
    store_name: str
    currency: str
    sku: str
    product_name: str
    brand: str
    description: str
    garment_category: str
    price_cents: int
    gender: str
    size: str
    color_name: str
    stock_quantity: int
    front_image_url: str
    back_image_url: Optional[str] = None
    detail_images: list[str] = Field(default_factory=list)


class CatalogFiltersOut(BaseModel):
    store_id: Optional[int] = None
    genders: list[str] = Field(default_factory=list)
    sizes: list[str] = Field(default_factory=list)
    categories: list[str] = Field(default_factory=list)
    total_in_stock_variants: int = 0


class PresignUploadRequest(BaseModel):
    folder: Literal["cloth", "person", "catalog", "models"] = "cloth"
    filename: str = Field(default="upload.png", min_length=1, max_length=180)
    content_type: str = Field(default="image/png", max_length=64)


class PresignUploadResponse(BaseModel):
    storage_mode: str
    method: str
    upload_url: str
    asset_url: str
    object_key: str
    headers: dict[str, str] = Field(default_factory=dict)


class DirectBase64UploadRequest(BaseModel):
    folder: Literal["cloth", "person", "catalog", "models"] = "cloth"
    filename: str = Field(default="upload.png", min_length=1, max_length=180)
    data_base64: str = Field(..., min_length=16)


class UploadAssetOut(BaseModel):
    url: str
    object_key: str
    width: int
    height: int
    size_bytes: int
    storage_mode: str


class GarmentReferenceImage(BaseModel):
    url: str = Field(..., min_length=4)
    angle_hint: Literal["front", "back", "side", "detail", "auto"] = "auto"
    label: str = Field(default="", max_length=80)


class CustomGarmentCreate(BaseModel):
    title: str = Field(default="Custom Outfit", min_length=1, max_length=200)
    garment_category: Literal["upper_body", "lower_body", "full_body", "overall"] = "upper_body"
    gender_hint: str = Field(default="", max_length=32)
    size_hint: str = Field(default="", max_length=24)
    reference_images: list[GarmentReferenceImage] = Field(..., min_length=1)
    notes: str = ""


class CustomGarmentOut(BaseModel):
    id: int
    title: str
    garment_category: str
    gender_hint: str
    size_hint: str
    reference_images: list[GarmentReferenceImage]
    notes: str
    created_at: datetime


class UserAnglePhoto(BaseModel):
    angle: Literal["right", "back", "left"]
    url: str = Field(..., min_length=4)


class TryOnSessionCreate(BaseModel):
    source_mode: Literal["custom_upload", "store_catalog"] = "custom_upload"
    store_id: Optional[int] = None
    variant_id: Optional[int] = None
    custom_garment_id: Optional[int] = None
    garment_category: Literal["upper_body", "lower_body", "full_body", "overall"] = "upper_body"
    selected_gender: str = Field(default="", max_length=32)
    selected_size: str = Field(default="", max_length=24)
    user_photo_url: str = Field(..., min_length=4)
    user_photo_type: Literal["auto", "face_portrait", "full_or_half_body"] = "auto"
    segmentation_free: bool = True
    user_angle_photos: list[UserAnglePhoto] = Field(default_factory=list)
    cloth_reference_images: list[GarmentReferenceImage] = Field(default_factory=list)


class TryOnSessionOut(BaseModel):
    id: int
    job_id: str
    store_id: Optional[int] = None
    variant_id: Optional[int] = None
    custom_garment_id: Optional[int] = None
    source_mode: str
    selected_gender: str
    selected_size: str
    garment_category: str
    user_photo_url: str
    user_photo_type: str
    cloth_reference_images: list[GarmentReferenceImage]
    status: str
    progress_percent: int
    status_message: str
    error_message: str
    front_result_url: Optional[str] = None
    right_result_url: Optional[str] = None
    back_result_url: Optional[str] = None
    left_result_url: Optional[str] = None
    modal_call_id: str = ""
    cart_added_at: Optional[datetime] = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    updated_at: datetime
    completed_at: Optional[datetime] = None


class ModalWebhookPayload(BaseModel):
    job_id: str
    status: Literal["validating", "processing_front", "generating_angles", "completed", "failed"]
    progress_percent: int = Field(default=0, ge=0, le=100)
    status_message: str = ""
    error_message: str = ""
    modal_call_id: Optional[str] = None
    front_result_url: Optional[str] = None
    right_result_url: Optional[str] = None
    back_result_url: Optional[str] = None
    left_result_url: Optional[str] = None
    # Optional inline base64 images returned when S3 is disabled and Modal pushes results back over HTTPS webhook
    views_base64: dict[str, str] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AddToCartRequest(BaseModel):
    session_id: Optional[int] = None
    variant_id: int
    quantity: int = Field(default=1, ge=1, le=20)


class AddToCartOut(BaseModel):
    status: str
    variant_id: int
    sku: str
    product_name: str
    size: str
    gender: str
    remaining_stock: int
    session_id: Optional[int] = None
    cart_added_at: datetime
