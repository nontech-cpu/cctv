# VisionOps — Restaurant & Office CCTV AI Monitoring System

A modular, local-first CCTV AI monitoring platform (inspired by Dinestroom) with **zero hardcoded values**, **automatic hardware-adaptive AI execution** (NVIDIA CUDA FP16, Intel/AMD CPU via OpenVINO IR, or Apple Silicon MPS), and **100% RAM-only frame processing** (no video frames or snapshots are ever written to disk).

---

## Architecture

```text
cctv/
├── .env.example           # Environment template (DB, camera defaults, device mode, license)
├── start_dev.bat          # One-click Windows setup & launcher
├── start_dev.sh           # One-click Linux/macOS setup & launcher
├── backend/               # FastAPI + SQLAlchemy (SQLite / Neon PostgreSQL) + WebSockets
│   └── app/
│       ├── config.py
│       ├── database.py
│       ├── main.py
│       ├── middleware.py  # License / subscription check middleware
│       ├── models.py
│       ├── rule_engine.py # Table/desk state machine & KPI aggregator
│       ├── schemas.py
│       └── ws_manager.py  # Live dashboard/vision WS + RAM-only snapshot relay
├── vision-engine/         # Python CV worker (YOLO11-pose + YOLO11 + OpenVINO + Supervision)
│   └── app/
│       ├── camera_stream.py      # Threaded reader + exponential backoff + MP4 loop
│       ├── config.py
│       ├── hardware_detector.py  # Auto CUDA FP16 / OpenVINO IR / MPS + CPU thread caps
│       ├── main.py               # Dynamic config sync, frame-skipping, WS telemetry
│       └── tracker_logic.py      # ByteTrack, Hip-Center PiP, Sitting, STAFF, Hand-Raise, Dishware
└── frontend/              # React + Vite + TypeScript + Tailwind CSS
    └── src/
        ├── api.ts
        ├── hooks/useDashboardSocket.ts
        └── components/
            ├── FloorPlanDashboard.tsx  # Real-time floor map, KPIs & alert feed
            ├── ZoneCalibrator.tsx      # Interactive HTML5 <canvas> polygon calibrator
            ├── SettingsPanel.tsx       # Dynamic rules, thresholds & camera CRUD
            ├── WaiterMobileView.tsx    # Mobile /waiter view with audio + Mark Attended
            └── SystemHealthBar.tsx     # Active compute device, FPS/latency, live status
```

---

## Hardware-Adaptive AI Execution

On startup, `vision-engine/app/hardware_detector.py` inspects the host machine (`FORCE_DEVICE=auto`):
1. **NVIDIA GPU (`torch.cuda.is_available()`)**: Runs `yolo11n-pose.pt` & `yolo11n.pt` on `cuda:0` with FP16 half-precision (`half=True`).
2. **Apple Silicon (`torch.backends.mps.is_available()`)**: Runs on `mps`.
3. **Intel / AMD CPU (No NVIDIA GPU)**: Automatically exports and caches `yolo11n-pose.pt` and `yolo11n.pt` into Intel OpenVINO IR format (`models/ov_<imgsz>/*_openvino_model/`) on first run and executes inference via OpenVINO Runtime.
4. **POS / UI Safety**: Enforces `cv2.setNumThreads(2)` and caps CPU inference threads to `os.cpu_count() // 2` so billing/POS software and desktop UI remain smooth.

---

## Quick Start

### Windows
```bat
start_dev.bat
```

### Linux / macOS
```bash
chmod +x start_dev.sh
./start_dev.sh
```

Then open:
- **Live Floor Plan & KPIs:** `http://localhost:5173`
- **Polygon Zone Calibrator:** `http://localhost:5173/calibrate`
- **Rules & Camera Settings:** `http://localhost:5173/settings`
- **Waiter Mobile View:** `http://localhost:5173/waiter`
- **FastAPI Docs:** `http://localhost:8000/docs`

### Testing Immediately (Webcam, MP4, or RTSP)
- **Local Webcam:** Default camera source is `0` (configurable via `DEFAULT_CAMERA_SOURCE` in `.env` or in **Rules & Hardware -> Add Camera**).
- **MP4 Test Video:** Add a camera with the full path to any `.mp4` file (e.g., `C:\videos\restaurant_test.mp4`). The stream reader loops the `.mp4` continuously at native FPS.
- **RTSP Camera:** Add `rtsp://user:password@camera-ip:554/stream1`.

### Switching from SQLite to Neon PostgreSQL
Update `DATABASE_URL` in `.env`:
```env
DATABASE_URL=postgresql://user:password@ep-your-neon-host.aws.neon.tech/neondb?sslmode=require
```
Restart the backend — SQLAlchemy creates all tables automatically.

---

## 360° Virtual Try-On Platform (`/try-on` + Modal.com GPU Worker)

Integrated directly as the **Try-On** tab in the main navigation menu, alongside:
- `/database`: Normalized PostgreSQL / Prisma schemas (`schema.sql`, `schema.prisma`) and test-only CLI seeder (`seed.py`).
- `/ai-worker`: Serverless GPU microservice (`modal_app.py`, `garment_refiner.py`) running Human Parsing, **CatVTON (FP16)** front compositing, and 4-angle multi-view synthesis (**Front, Right, Back, Left**) on **Modal.com** (`L40S` / `RTX 4090`, scale-to-zero after 60s, `/weights` Volume cache).
- `/backend`: Dynamic Store/Catalog/Variant filtering (`stock_quantity > 0`), unlimited multi-image cloth upload (`presign` / S3 / local vault), async job queueing, and HMAC-verified Modal webhook ingestion.
- `/frontend`: `VirtualTryOnPage.tsx` (Custom Multi-Image Cloth Studio + Live Store Catalog) & `TryOn360Viewer.tsx` (interactive drag-to-spin 4-angle viewer).

### Deployment Commands (Modal + Backend + Frontend)
```bash
# 1. Deploy Serverless GPU Worker to Modal.com
pip install modal
modal setup
modal deploy ai-worker/modal_app.py

# 2. Set MODAL_TRYON_DISPATCH_URL, BACKEND_PUBLIC_URL & TRYON_WEBHOOK_SECRET in .env
# 3. Start Backend & Frontend
uvicorn app.main:app --host 0.0.0.0 --port 8000
cd frontend && npm install && npm run build && npm run preview -- --port 5173
```
