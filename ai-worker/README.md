# VisionOps Virtual Try-On — Modal.com Serverless GPU Worker

Serverless GPU microservice running on **Modal.com** (`NVIDIA L40S` / `RTX 4090`) with:
- Persistent **Modal Volume (`vton-model-weights`)** caching Hugging Face `CatVTON`, `SDXL` / `OpenPose ControlNet`, and `InsightFace buffalo_l` weights.
- **Scale-to-zero** (`scaledown_window=60`) + **Memory Snapshot** (`enable_memory_snapshot=True`) to eliminate cold starts while keeping idle GPU cost at `$0`.
- **Unlimited Cloth Image Refinement (`garment_refiner.py`)**: strips screenshot chrome/padding and packs all uploaded garment angles & logo/print detail crops cleanly before inference.
- **Non-blocking `.spawn()` endpoint**: triggers GPU generation asynchronously and posts 4 views (**Front, Right, Back, Left**) back via HMAC-signed webhook or Cloudflare R2 / AWS S3 signed URLs.

## Setup & Deployment

1. Install Modal CLI & authenticate:
   ```bash
   pip install modal
   modal setup
   ```

2. (Optional) Configure S3 / Cloudflare R2 secret on Modal for direct object-storage uploads:
   ```bash
   modal secret create tryon-storage \
     S3_BUCKET_NAME=your-bucket \
     S3_ENDPOINT_URL=https://your-account.r2.cloudflarestorage.com \
     S3_ACCESS_KEY_ID=... \
     S3_SECRET_ACCESS_KEY=... \
     S3_PUBLIC_BASE_URL=https://cdn.example.com
   ```
   *(If omitted, Modal automatically streams compressed WebP results back over the HMAC-signed FastAPI webhook so local/on-prem servers work with zero S3 setup!)*

3. Deploy the GPU worker to Modal:
   ```bash
   modal deploy ai-worker/modal_app.py
   ```

4. Copy the printed `dispatch_tryon` HTTPS URL into root `.env`:
   ```env
   MODAL_TRYON_DISPATCH_URL=https://your-workspace--visionops-virtual-tryon-dispatch-tryon.modal.run
   TRYON_WEBHOOK_SECRET=your-shared-secret
   BACKEND_PUBLIC_URL=https://your-public-backend-url
   ```
