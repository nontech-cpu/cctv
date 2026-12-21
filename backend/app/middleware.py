"""License / subscription check middleware for API protection."""

import hashlib
from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.config import get_settings

EXEMPT_PATH_PREFIXES = (
    "/health",
    "/docs",
    "/openapi.json",
    "/redoc",
    "/api/license/status",
    "/api/tryon/media/",
    "/api/tryon/webhooks/",
    "/ws/",
)


def validate_license_key(key: str, expected_key: str) -> tuple[bool, str]:
    """Validate configured license key.

    Supports matching LICENSE_KEY or offline signed VISIONOPS-* / legacy DINESTROOM-* tokens.
    """
    if not key:
        return False, "Missing license key"
    if expected_key and key == expected_key:
        return True, "Active Local/Enterprise License"
    # Support offline checksum keys formatted as VISIONOPS-PRO-<8hex>-<4hex_sig> or DINESTROOM-...
    parts = key.split("-")
    if len(parts) == 4 and parts[0] in {"VISIONOPS", "DINESTROOM"} and parts[1] in {"PRO", "ENT"}:
        digest = hashlib.sha256(f"{parts[1]}:{parts[2]}".encode()).hexdigest()[:4].upper()
        if parts[3] == digest:
            return True, f"Verified {parts[1]} Subscription"
    return False, "Invalid license key"


class LicenseCheckMiddleware(BaseHTTPMiddleware):
    """Middleware enforcing subscription/license checks when LICENSE_ENFORCEMENT=strict."""

    async def dispatch(self, request: Request, call_next):
        settings = get_settings()
        path = request.url.path

        if (
            request.method == "OPTIONS"
            or settings.license_enforcement.lower() != "strict"
            or any(path.startswith(prefix) for prefix in EXEMPT_PATH_PREFIXES)
        ):
            return await call_next(request)

        provided = request.headers.get("X-License-Key") or settings.license_key
        valid, reason = validate_license_key(provided, settings.license_key)
        if not valid:
            return JSONResponse(
                status_code=403,
                content={
                    "detail": "License validation failed",
                    "reason": reason,
                },
            )
        return await call_next(request)
