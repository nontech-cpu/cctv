"""Async Semantic Activity & Desk Clutter Engine (Fast CLIP ViT-B/32 OpenVINO + Optional Qwen2.5-VL / OpenAI API).

Runs strictly on a background worker thread (0 FPS impact on real-time RF-DETR / YOLO11-Pose / MJPEG)
to classify each tracked person's true real-world activity without fragile hardcoded heuristics:
  - Distinguishes "Using Phone" even when an open laptop sits directly in front of the person.
  - Distinguishes "Talking" with a nearby coworker vs "Working on Laptop" vs "Reading / Writing"
    vs "Eating / Drinking" vs "Grooming" vs "Resting / Sleeping".
  - Detects unattended folded/scattered clothes on desks or floors (`desk_clutter_clothes` in LLM mode).

Backends (configured dynamically via SystemSettings UI / DB):
  - `clip_fast`: Contrastive CLIP ViT-B/32 OpenVINO / CUDA (~338 MB once, ~122 ms CPU / <10 ms GPU, default)
  - `openvino_local`: Optional Local OpenVINO GenAI VLMPipeline (`llmware/Qwen2.5-VL-3B-Instruct-ov-int4`)
  - `openai_compatible`: Any OpenAI-compatible Vision Chat endpoint (Ollama, LM Studio, vLLM, cloud)
  - `off`: Disabled
"""

from __future__ import annotations

import base64
import gc
import json
import logging
import os
import re
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

logger = logging.getLogger("vision-engine.vlm")

DEFAULT_CLIP_FAST_MODEL = "CLIP-ViT-B/32-OV"
DEFAULT_LOCAL_VLM_MODEL = "llmware/Qwen2.5-VL-3B-Instruct-ov-int4"
CLIP_PROMPT_VERSION = 1
_CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
_CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)

_CLIP_PROMPT_GROUPS: list[tuple[str, list[str]]] = [
    (
        "Using Phone",
        [
            "an office worker holding and looking at a smartphone in their hands",
            "a person texting or scrolling on a mobile phone while sitting at a desk",
            "a person holding a phone near their lap while seated in an office chair",
        ],
    ),
    (
        "On Phone Call",
        [
            "a person holding a smartphone up to their ear on a phone call",
            "an office worker talking on a mobile phone held beside their head",
        ],
    ),
    (
        "Working on Laptop",
        [
            "an office worker typing on an open laptop keyboard on a desk",
            "a person sitting in front of a laptop computer screen and working",
            "a person looking at a desktop computer monitor while working at an office desk",
        ],
    ),
    (
        "Talking",
        [
            "two people sitting near a desk facing each other and having a conversation",
            "a person turned toward a coworker speaking and discussing without looking at a laptop",
        ],
    ),
    (
        "Reading / Writing",
        [
            "a person writing notes on a paper notebook with a pen at a desk",
            "a person reading a printed book or paper document at a table",
        ],
    ),
    (
        "Eating / Drinking",
        [
            "a person eating lunch from a bowl, plate, or lunchbox with a spoon or fork at a table",
            "a person holding a cup, mug, or water bottle and drinking at a desk",
        ],
    ),
    (
        "Grooming",
        [
            "a person adjusting their hair, glasses, or touching their face",
        ],
    ),
    (
        "Resting / Sleeping",
        [
            "a person resting with their head down on a desk or sleeping in a chair",
        ],
    ),
    (
        "Sitting",
        [
            "a person sitting idle in an office chair without using a phone, laptop, or food",
        ],
    ),
]

CANONICAL_ACTIVITIES: tuple[str, ...] = (
    "Using Phone",
    "On Phone Call",
    "Working on Laptop",
    "Talking",
    "Reading / Writing",
    "Eating / Drinking",
    "Grooming",
    "Resting / Sleeping",
    "Walking",
    "Standing",
    "Sitting",
)

VLM_ACTIVITY_PROMPT = (
    "You are an office CCTV behavioral analyst. Judge strictly from the REAL IMAGE — ignore assumptions.\n"
    "Look closely ONLY at the target person inside the bright CYAN highlighted box (the outer dimmed area is only context):\n"
    "inspect their hands, smartphone, gaze direction, mouth/body orientation, desk items, and any coworker they are looking at.\n"
    "CRITICAL RULES:\n"
    "- Ignore other people outside the cyan target box unless the target person is actively turned toward and talking with them.\n"
    "- An open laptop on the desk does NOT mean \"Laptop Work\"!\n"
    "- If the target person is talking/listening to or turned toward a nearby coworker (even next to an open laptop), choose \"Talking\" (using_phone: false).\n"
    "- If the target person is holding or looking at a smartphone in their hand (even while sitting at or glancing toward an open laptop), choose \"Using Phone\" (using_phone: true).\n"
    "- If the target person holds a phone to their ear, choose \"On Phone Call\" (using_phone: true).\n"
    "- Resting a chin/cheek on an empty hand while looking at an open laptop or notebook (NO phone visible in hand) is \"Laptop Work\" or \"Writing Notes\" (using_phone: false).\n"
    "- Back/side view: hunched over open laptop typing -> \"Laptop Work\"; elbow flared with hand behind ear -> \"On Phone Call\" (using_phone: true); head tilted down & elbows tucked in lap -> \"Using Phone\"; facing/turned toward coworker -> \"Talking\".\n"
    "- Otherwise describe what the target person is ACTUALLY doing in a concise 2-3 word label (e.g. \"Laptop Work\", \"Drinking Tea\", \"Writing Notes\", \"Fixing Glasses\", \"Resting\", \"Walking\", \"Standing\", \"Sitting\").\n"
    "Also set \"desk_clutter_clothes\": true ONLY if unworn/folded/scattered clothes lie on a desk, table, or floor.\n"
    "Reply ONLY with valid JSON: "
    "{\"activity\":\"...\",\"using_phone\":false,\"detail\":\"short 3-6 word summary\",\"confidence\":0.0,\"desk_clutter_clothes\":false}"
)


def build_vlm_activity_prompt(scene_context: Optional[dict[str, Any]] = None) -> str:
    """Return unbiased human-eye VLM prompt (only passes neutral camera_view, never biased device flags)."""
    if not scene_context:
        return VLM_ACTIVITY_PROMPT
    pose_view = str(scene_context.get("pose_view") or "").strip().lower()
    if pose_view in {"front", "side", "back"}:
        return f"{VLM_ACTIVITY_PROMPT}\nCamera viewing angle of the person: {pose_view}."
    return VLM_ACTIVITY_PROMPT


@dataclass(frozen=True)
class VLMConfig:
    enabled: bool = True
    backend: str = "clip_fast"  # clip_fast | openvino_local | openai_compatible | off
    model_id: str = DEFAULT_CLIP_FAST_MODEL
    api_base_url: str = ""
    api_key: str = ""
    interval_seconds: float = 1.5
    ttl_seconds: float = 12.0
    min_confidence: float = 0.55
    crop_max_dim: int = 384


def extract_person_context_crop(
    frame_bgr: np.ndarray,
    bbox_norm: tuple[float, float, float, float],
    max_dim: int = 512,
    spotlight: bool = True,
) -> Optional[np.ndarray]:
    """Extract a wide, sharp RGB crop around a tracked person with a cyan target spotlight.

    The outer ±55% horizontal context stays visible (dimmed ~22%) so talking coworkers and nearby
    objects remain legible, while the bright cyan box prevents VLM confusion on overlapping desks.
    """
    if frame_bgr is None or frame_bgr.size == 0:
        return None
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = bbox_norm
    bw = max(0.02, float(x2 - x1))
    bh = max(0.02, float(y2 - y1))

    # Wide horizontal context (±55% width) ensures talking coworkers remain clearly visible inside the crop
    px1 = max(0, int(round((x1 - 0.55 * bw) * w)))
    py1 = max(0, int(round((y1 - 0.14 * bh) * h)))
    px2 = min(w, int(round((x2 + 0.55 * bw) * w)))
    py2 = min(h, int(round((y2 + 0.28 * bh) * h)))
    if (px2 - px1) < 32 or (py2 - py1) < 32:
        return None

    crop_bgr = frame_bgr[py1:py2, px1:px2].copy()
    if spotlight:
        tx1 = max(0, min(crop_bgr.shape[1] - 2, int(round(x1 * w)) - px1))
        ty1 = max(0, min(crop_bgr.shape[0] - 2, int(round(y1 * h)) - py1))
        tx2 = max(tx1 + 2, min(crop_bgr.shape[1], int(round(x2 * w)) - px1))
        ty2 = max(ty1 + 2, min(crop_bgr.shape[0], int(round(y2 * h)) - py1))
        # Subtle 22% darken outside the target box, leaving the target person crisp & bright
        dimmed = (crop_bgr.astype(np.float32) * 0.78).astype(np.uint8)
        dimmed[ty1:ty2, tx1:tx2] = crop_bgr[ty1:ty2, tx1:tx2]
        crop_bgr = dimmed
        cv2.rectangle(crop_bgr, (tx1, ty1), (tx2 - 1, ty2 - 1), (255, 255, 0), 2, cv2.LINE_AA)

    ch, cw = crop_bgr.shape[:2]
    scale = min(1.0, float(max(128, max_dim)) / float(max(ch, cw)))
    if scale < 1.0:
        crop_bgr = cv2.resize(
            crop_bgr,
            (max(32, int(round(cw * scale))), max(32, int(round(ch * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    return cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)


def normalize_vlm_activity(raw_label: str) -> str:
    """Map free-form VLM activity strings into the clean canonical taxonomy."""
    s = re.sub(r"\s+", " ", str(raw_label or "").strip()).lower()
    if not s:
        return "Sitting"
    if any(k in s for k in ("phone call", "calling on phone", "on call", "ear")):
        return "On Phone Call"
    if any(k in s for k in ("phone", "smartphone", "mobile", "texting", "scrolling")):
        return "Using Phone"
    if any(k in s for k in ("laptop", "computer", "monitor", "typing", "keyboard", "working", "coding", "desk work")):
        return "Working on Laptop"
    if any(k in s for k in ("talk", "speak", "chat", "convers", "discuss", "meeting")):
        return "Talking"
    if any(k in s for k in ("read", "writ", "book", "notebook", "paper", "document")):
        return "Reading / Writing"
    if any(k in s for k in ("eat", "drink", "coffee", "tea", "water", "bottle", "lunch", "snack")):
        return "Eating / Drinking"
    if any(k in s for k in ("groom", "hair", "face", "makeup", "scratch", "adjust")):
        return "Grooming"
    if any(k in s for k in ("sleep", "nap", "rest", "head down", "doz")):
        return "Resting / Sleeping"
    if any(k in s for k in ("walk", "moving", "entering", "exiting")):
        return "Walking"
    if "stand" in s:
        return "Standing"
    return "Sitting"


def clean_open_vocab_activity(raw_label: str) -> str:
    """Keep ANY concise real-world action the VLM sees (no rigid whitelist), neatly formatted <= 28 chars."""
    s = re.sub(r"[^a-zA-Z0-9 /&+-]+", " ", str(raw_label or "")).strip()
    s = re.sub(r"\s+", " ", s)
    if not s:
        return "Sitting"
    low = s.lower()
    # Clean concise aliases for common canonical UI labels
    if low in {"working on laptop", "typing on laptop", "laptop work", "using laptop"}:
        return "Laptop Work"
    if low in {"working on monitor", "working on computer", "monitor work"}:
        return "Monitor Work"
    if low in {"reading / writing", "reading/writing", "writing notes", "reading book"}:
        return s.title()[:28] if low in {"writing notes", "reading book"} else "Reading/Writing"
    if low in {"eating / drinking", "eating/drinking"}:
        return "Eating/Drinking"
    if low in {"resting / sleeping", "resting/sleeping"}:
        return "Resting"
    if low in {"using phone", "on phone call", "on phone", "phone call"}:
        return "On Phone"
    # Preserve arbitrary real-world open-vocabulary actions (e.g. "Drinking Tea", "Fixing Glasses", "Stretching")
    words = s.split(" ")[:3]
    out = " ".join(w.capitalize() if not w.isupper() else w for w in words).strip()
    return out[:28] if out else "Sitting"


def parse_vlm_activity_json(raw_text: str) -> Optional[dict[str, Any]]:
    """Parse structured VLM JSON output safely even when wrapped in markdown fences or extra prose."""
    txt = str(raw_text or "").strip()
    if not txt:
        return None
    # Strip markdown code fences if present
    txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"\s*```$", "", txt)

    parsed: Optional[dict[str, Any]] = None
    try:
        val = json.loads(txt)
        if isinstance(val, dict):
            parsed = val
    except Exception:
        match = re.search(r"\{[^{}]*\}", txt, flags=re.DOTALL)
        if match:
            try:
                val = json.loads(match.group(0))
                if isinstance(val, dict):
                    parsed = val
            except Exception:
                parsed = None

    if parsed is None:
        # Fallback keyword extraction so a plain text reply still resolves cleanly
        act = normalize_vlm_activity(txt)
        return {
            "activity": act,
            "open_activity": clean_open_vocab_activity(act),
            "using_phone": act in {"Using Phone", "On Phone Call"},
            "detail": txt[:72],
            "confidence": 0.62,
            "desk_clutter_clothes": ("clutter" in txt.lower() and "cloth" in txt.lower() and "true" in txt.lower()),
        }

    raw_act_str = str(parsed.get("activity") or parsed.get("action") or "").strip()
    act = normalize_vlm_activity(raw_act_str)
    open_act = clean_open_vocab_activity(raw_act_str or act)
    if "using_phone" in parsed:
        up_raw = parsed.get("using_phone")
        using_phone = up_raw.strip().lower() in {"true", "yes", "1"} if isinstance(up_raw, str) else bool(up_raw)
    else:
        using_phone = act in {"Using Phone", "On Phone Call"}
    detail = re.sub(r"\s+", " ", str(parsed.get("detail") or parsed.get("reason") or "")).strip()[:80]
    try:
        conf = float(parsed.get("confidence", 0.78))
    except (TypeError, ValueError):
        conf = 0.78
    conf = max(0.0, min(1.0, conf))
    clutter_val = parsed.get("desk_clutter_clothes", False)
    if isinstance(clutter_val, str):
        clutter_bool = clutter_val.strip().lower() in {"true", "yes", "1"}
    else:
        clutter_bool = bool(clutter_val)
    return {
        "activity": act,
        "open_activity": open_act,
        "using_phone": using_phone,
        "detail": detail,
        "confidence": conf,
        "desk_clutter_clothes": clutter_bool,
    }


class VLMActivityEngine:
    """Thread-safe plug-and-play semantic activity classifier (CLIP OpenVINO/CUDA, Qwen OpenVINO, or API)."""

    def __init__(self, model_cache_dir: Path | str = "./models", threads: int = 4):
        self.model_cache_dir = Path(model_cache_dir)
        self.model_cache_dir.mkdir(parents=True, exist_ok=True)
        self.threads = max(1, int(threads))
        self._lock = threading.Lock()
        self._ov_pipe: Any = None
        self._loaded_model_id: str = ""
        self._load_failed_until: float = 0.0
        self._last_error: str = ""
        self._last_ok_at: float = 0.0
        # Fast CLIP ViT-B/32 OpenVINO / CUDA engine state
        self._clip_ov_compiled: Any = None
        self._clip_torch_visual: Any = None
        self._clip_device: str = "CPU"
        self._clip_text_features: Optional[np.ndarray] = None
        self._clip_labels: list[str] = []
        self._clip_failed_until: float = 0.0
        self._clip_error: str = ""

    def clip_fast_dir(self) -> Path:
        return self.model_cache_dir / "clip_fast_vitb32_ov"

    def clip_fast_ir_path(self) -> Path:
        return self.clip_fast_dir() / "clip_visual.xml"

    def clip_fast_pe_path(self) -> Path:
        return self.clip_fast_dir() / "clip_activity_pe.npz"

    def is_clip_fast_cached(self) -> bool:
        return self.clip_fast_ir_path().exists() and self.clip_fast_pe_path().exists()

    def local_model_dir(self, model_id: str = DEFAULT_LOCAL_VLM_MODEL) -> Path:
        resolved_id = (model_id or DEFAULT_LOCAL_VLM_MODEL).strip()
        if resolved_id == DEFAULT_CLIP_FAST_MODEL:
            resolved_id = DEFAULT_LOCAL_VLM_MODEL
        safe_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", resolved_id)
        return self.model_cache_dir / "vlm" / safe_slug

    def is_local_model_cached(self, model_id: str = DEFAULT_LOCAL_VLM_MODEL) -> bool:
        local_dir = self.local_model_dir(model_id)
        if not local_dir.exists():
            return False
        return any(local_dir.glob("*.xml")) or any(local_dir.glob("openvino_*.xml"))

    def get_status(self, cfg: Optional[VLMConfig] = None) -> dict[str, Any]:
        """Return live VLM health summary for telemetry & UI status badge."""
        backend = (cfg.backend if cfg else "clip_fast").strip().lower()
        enabled = bool(cfg.enabled) if cfg else True
        model_id = (cfg.model_id if cfg else DEFAULT_CLIP_FAST_MODEL).strip()
        if not enabled or backend == "off":
            return {"state": "off", "detail": "VLM disabled (pose/RF-DETR fallback)", "model": model_id}
        if backend == "clip_fast":
            if self._clip_ov_compiled is not None or self._clip_torch_visual is not None:
                return {
                    "state": "ready",
                    "detail": f"CLIP ViT-B/32 Active ({self._clip_device})",
                    "model": DEFAULT_CLIP_FAST_MODEL,
                }
            if self.is_clip_fast_cached():
                if self._clip_error:
                    return {
                        "state": "error",
                        "detail": f"CLIP load error: {self._clip_error[:70]}",
                        "model": DEFAULT_CLIP_FAST_MODEL,
                    }
                return {
                    "state": "loading",
                    "detail": "CLIP ViT-B/32 cached — warming up",
                    "model": DEFAULT_CLIP_FAST_MODEL,
                }
            return {
                "state": "missing",
                "detail": "CLIP cache missing — run bootstrap_all_models.py (~338 MB once)",
                "model": DEFAULT_CLIP_FAST_MODEL,
            }
        if backend == "openai_compatible":
            has_url = bool((cfg.api_base_url if cfg else "").strip())
            if not has_url:
                return {"state": "missing", "detail": "API Base URL not configured", "model": model_id}
            if self._last_error:
                return {"state": "error", "detail": self._last_error[:90], "model": model_id}
            return {"state": "ready", "detail": f"API Active ({model_id})", "model": model_id}
        # openvino_local
        qwen_id = DEFAULT_LOCAL_VLM_MODEL if model_id == DEFAULT_CLIP_FAST_MODEL else model_id
        if self._ov_pipe is not None and self._loaded_model_id == qwen_id:
            return {"state": "ready", "detail": f"Local OpenVINO VLM Active ({qwen_id})", "model": qwen_id}
        if self.is_local_model_cached(qwen_id):
            if self._last_error:
                return {"state": "error", "detail": f"Cached but failed load: {self._last_error[:70]}", "model": qwen_id}
            return {"state": "loading", "detail": f"Cached — warming up {qwen_id}", "model": qwen_id}
        return {
            "state": "missing",
            "detail": "Not downloaded yet — run setup_local_vlm.bat (~2.5 GB once)",
            "model": qwen_id,
        }

    @staticmethod
    def _build_clip_text_prototypes(clip_mod: Any, clip_model: Any, torch_mod: Any) -> tuple[list[str], np.ndarray]:
        labels: list[str] = []
        vecs: list[np.ndarray] = []
        with torch_mod.no_grad():
            for label, prompts in _CLIP_PROMPT_GROUPS:
                tokens = clip_mod.tokenize(prompts)
                emb = clip_model.encode_text(tokens).float()
                emb = emb / emb.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                proto = emb.mean(dim=0)
                proto = proto / proto.norm().clamp_min(1e-6)
                labels.append(label)
                vecs.append(proto.cpu().numpy().astype(np.float32))
        mat = np.stack(vecs, axis=0).astype(np.float32)
        return labels, mat

    def prepare_clip_fast(self, allow_download: bool = True) -> bool:
        """Export OpenVINO visual encoder IR and cached text prototypes for CLIP ViT-B/32."""
        with self._lock:
            clip_dir = self.clip_fast_dir()
            clip_dir.mkdir(parents=True, exist_ok=True)
            ir_path = self.clip_fast_ir_path()
            pe_path = self.clip_fast_pe_path()

            if ir_path.exists() and pe_path.exists():
                try:
                    data = np.load(pe_path, allow_pickle=False)
                    if int(data["version"][0]) == CLIP_PROMPT_VERSION:
                        return True
                except Exception:
                    pass

            pt_cached = (clip_dir / "ViT-B-32.pt").exists() or (Path.home() / ".cache" / "clip" / "ViT-B-32.pt").exists()
            if not allow_download and not pt_cached:
                return False

            import clip  # type: ignore
            import openvino as ov  # type: ignore
            import torch  # type: ignore

            dl_root = clip_dir if (clip_dir / "ViT-B-32.pt").exists() or not pt_cached else (Path.home() / ".cache" / "clip")
            model, _ = clip.load("ViT-B/32", device="cpu", download_root=str(dl_root))
            model.eval()
            labels, feats = self._build_clip_text_prototypes(clip, model, torch)
            np.savez(
                pe_path,
                version=np.array([CLIP_PROMPT_VERSION], dtype=np.int32),
                labels=np.array(labels),
                features=feats,
            )
            if not ir_path.exists():
                visual = model.visual.float().eval()
                ov_model = ov.convert_model(visual, example_input=torch.zeros(1, 3, 224, 224, dtype=torch.float32))
                ov.save_model(ov_model, str(ir_path))
                del ov_model
            del model
            gc.collect()
            return ir_path.exists() and pe_path.exists()

    def _ensure_clip_fast_engine(self) -> bool:
        now = time.monotonic()
        if (self._clip_ov_compiled is not None or self._clip_torch_visual is not None) and self._clip_text_features is not None:
            return True
        if now < self._clip_failed_until:
            return False

        allow_dl = str(os.environ.get("VLM_ALLOW_RUNTIME_DOWNLOAD", "")).strip().lower() in {"1", "true", "yes"}
        try:
            if not self.is_clip_fast_cached():
                prepared = self.prepare_clip_fast(allow_download=allow_dl)
                if not prepared:
                    self._clip_failed_until = time.monotonic() + 300.0
                    logger.info(
                        "CLIP ViT-B/32 cache missing at %s — run bootstrap_all_models.py to enable clip_fast.",
                        self.clip_fast_dir(),
                    )
                    return False

            with self._lock:
                if (self._clip_ov_compiled is not None or self._clip_torch_visual is not None) and self._clip_text_features is not None:
                    return True

                pe_data = np.load(self.clip_fast_pe_path(), allow_pickle=False)
                self._clip_labels = [str(x) for x in pe_data["labels"].tolist()]
                self._clip_text_features = np.asarray(pe_data["features"], dtype=np.float32)

                # Optional CUDA fast path if torch+cuda and cached CLIP weights exist locally
                prefer_cuda = str(os.environ.get("CLIP_PREFER_CUDA", "1")).strip().lower() not in {"0", "false", "no"}
                if prefer_cuda:
                    try:
                        import torch  # type: ignore

                        if torch.cuda.is_available():
                            pt_local = self.clip_fast_dir() / "ViT-B-32.pt"
                            pt_home = Path.home() / ".cache" / "clip" / "ViT-B-32.pt"
                            if pt_local.exists() or pt_home.exists():
                                import clip  # type: ignore

                                dl_root = self.clip_fast_dir() if pt_local.exists() else (Path.home() / ".cache" / "clip")
                                m, _ = clip.load("ViT-B/32", device="cuda", download_root=str(dl_root))
                                visual = m.visual.eval().half()
                                # Release text weights so GPU stays ultra-lean (<180 MB)
                                if hasattr(m, "transformer"):
                                    del m.transformer
                                if hasattr(m, "token_embedding"):
                                    del m.token_embedding
                                torch.cuda.empty_cache()
                                self._clip_torch_visual = visual
                                self._clip_device = "CUDA"
                                self._clip_error = ""
                                logger.info("CLIP ViT-B/32 activity classifier ready on CUDA")
                                return True
                    except Exception as cuda_exc:
                        logger.debug("CLIP CUDA init skipped, falling back to OpenVINO CPU: %s", cuda_exc)

                import openvino as ov  # type: ignore

                clip_threads = max(1, min(2, self.threads // 2))
                core = ov.Core()
                ov_model = core.read_model(str(self.clip_fast_ir_path()))
                self._clip_ov_compiled = core.compile_model(
                    ov_model,
                    "CPU",
                    {
                        "INFERENCE_NUM_THREADS": str(clip_threads),
                        "PERFORMANCE_HINT": "LATENCY",
                    },
                )
                self._clip_device = f"OpenVINO CPU {clip_threads}T"
                self._clip_error = ""
                logger.info("CLIP ViT-B/32 OpenVINO activity classifier ready (%s)", self._clip_device)
                return True
        except Exception as exc:
            self._clip_error = str(exc)
            self._clip_failed_until = time.monotonic() + 120.0
            logger.warning("CLIP ViT-B/32 engine unavailable (%s); falling back to pose/RF-DETR", exc)
            return False

    @staticmethod
    def _preprocess_clip_rgb(crop_rgb: np.ndarray) -> np.ndarray:
        """Aspect-preserving square letterbox pad + resize to 224x224 with OpenAI CLIP normalization."""
        ch, cw = crop_rgb.shape[:2]
        side = max(1, ch, cw)
        canvas = np.full((side, side, 3), 114, dtype=np.uint8)
        y0 = (side - ch) // 2
        x0 = (side - cw) // 2
        canvas[y0 : y0 + ch, x0 : x0 + cw] = crop_rgb
        interp = cv2.INTER_AREA if side > 224 else cv2.INTER_CUBIC
        resized = cv2.resize(canvas, (224, 224), interpolation=interp)
        arr = resized.astype(np.float32) / 255.0
        arr = (arr - _CLIP_MEAN) / _CLIP_STD
        return np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)

    def _infer_clip_fast(
        self,
        crop_rgb: np.ndarray,
        cfg: VLMConfig,
        scene_context: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        _ = (cfg, scene_context)
        if not self._ensure_clip_fast_engine() or self._clip_text_features is None or not self._clip_labels:
            return None
        try:
            inp = self._preprocess_clip_rgb(crop_rgb)
            if self._clip_torch_visual is not None:
                import torch  # type: ignore

                with torch.no_grad():
                    t_in = torch.from_numpy(inp).to(device="cuda", dtype=torch.float16)
                    feat_t = self._clip_torch_visual(t_in).float()
                    feat_np = feat_t.cpu().numpy().astype(np.float32)
            else:
                with self._lock:
                    res = self._clip_ov_compiled([inp])
                first_out = next(iter(res.values()))
                feat_np = np.asarray(first_out, dtype=np.float32)

            norm = float(np.linalg.norm(feat_np))
            if norm <= 1e-6:
                return None
            feat_norm = (feat_np / norm)[0]
            sims = (self._clip_text_features @ feat_norm).astype(np.float32)
            logits = (sims - float(np.max(sims))) * 45.0
            exps = np.exp(logits)
            probs = exps / max(1e-6, float(np.sum(exps)))
            best_idx = int(np.argmax(probs))
            best_label = self._clip_labels[best_idx]
            best_prob = float(probs[best_idx])
            conf = round(min(0.95, best_prob), 3)
            return {
                "activity": best_label,
                "open_activity": clean_open_vocab_activity(best_label),
                "using_phone": best_label in {"Using Phone", "On Phone Call"},
                "detail": f"clip sim={float(sims[best_idx]):.2f} p={best_prob:.2f}",
                "confidence": conf,
                "desk_clutter_clothes": False,
            }
        except Exception as exc:
            logger.debug("CLIP fast inference error: %s", exc)
            return None

    def _ensure_openvino_pipeline(self, model_id: str) -> Any:
        now = time.monotonic()
        if self._ov_pipe is not None and self._loaded_model_id == model_id:
            return self._ov_pipe
        if now < self._load_failed_until:
            return None

        with self._lock:
            if self._ov_pipe is not None and self._loaded_model_id == model_id:
                return self._ov_pipe
            try:
                import openvino_genai  # type: ignore
                from huggingface_hub import snapshot_download  # type: ignore

                safe_slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id.strip())
                local_dir = self.model_cache_dir / "vlm" / safe_slug
                local_dir.mkdir(parents=True, exist_ok=True)

                has_model_files = any(local_dir.glob("*.xml")) or any(local_dir.glob("openvino_*.xml"))
                if not has_model_files:
                    allow_dl = str(os.environ.get("VLM_ALLOW_RUNTIME_DOWNLOAD", "")).strip().lower() in {"1", "true", "yes"}
                    if not allow_dl:
                        logger.info(
                            "Local OpenVINO VLM '%s' not cached at %s — keeping Lite CV mode active (run setup_local_vlm.bat to enable VLM).",
                            model_id,
                            local_dir,
                        )
                        self._load_failed_until = time.monotonic() + 300.0
                        return None
                    logger.warning(
                        "Local OpenVINO VLM '%s' downloading to %s ...",
                        model_id,
                        local_dir,
                    )
                    snapshot_download(repo_id=model_id.strip(), local_dir=str(local_dir))

                vlm_threads = max(1, min(2, self.threads // 2))
                logger.info(
                    "Loading OpenVINO GenAI VLMPipeline on CPU from %s (threads=%d) ...",
                    local_dir,
                    vlm_threads,
                )
                try:
                    self._ov_pipe = openvino_genai.VLMPipeline(
                        str(local_dir),
                        "CPU",
                        INFERENCE_NUM_THREADS=vlm_threads,
                        PERFORMANCE_HINT="LATENCY",
                    )
                except TypeError:
                    self._ov_pipe = openvino_genai.VLMPipeline(str(local_dir), "CPU")
                self._loaded_model_id = model_id
                self._last_error = ""
                logger.info("OpenVINO GenAI VLM ready (%s)", model_id)
                return self._ov_pipe
            except Exception as exc:
                self._last_error = str(exc)
                self._load_failed_until = time.monotonic() + 120.0
                logger.warning(
                    "OpenVINO local VLM '%s' unavailable (%s); will retry in 120s (pose/object fallback active)",
                    model_id,
                    exc,
                )
                return None

    def _infer_openvino_local(
        self,
        crop_rgb: np.ndarray,
        cfg: VLMConfig,
        scene_context: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        pipe_model_id = DEFAULT_LOCAL_VLM_MODEL if (not cfg.model_id or cfg.model_id == DEFAULT_CLIP_FAST_MODEL) else cfg.model_id
        pipe = self._ensure_openvino_pipeline(pipe_model_id)
        if pipe is None:
            return None
        try:
            import openvino as ov

            img_u8 = np.ascontiguousarray(crop_rgb, dtype=np.uint8)
            ov_tensor = ov.Tensor(img_u8[None, ...])
            prompt = build_vlm_activity_prompt(scene_context)
            with self._lock:
                res = pipe.generate(prompt, image=ov_tensor, max_new_tokens=96)
            raw_text = ""
            if hasattr(res, "texts") and res.texts:
                raw_text = str(res.texts[0])
            else:
                raw_text = str(res)
            return parse_vlm_activity_json(raw_text)
        except Exception as exc:
            logger.debug("OpenVINO VLM inference error: %s", exc)
            return None

    def _infer_openai_compatible(
        self,
        crop_rgb: np.ndarray,
        cfg: VLMConfig,
        scene_context: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        base_url = (cfg.api_base_url or "").strip().rstrip("/")
        if not base_url:
            return None
        endpoint = base_url if base_url.endswith("/chat/completions") else f"{base_url}/chat/completions"

        bgr = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR)
        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            return None
        b64_img = base64.b64encode(bytes(enc)).decode("ascii")
        prompt = build_vlm_activity_prompt(scene_context)

        body = {
            "model": (cfg.model_id or "qwen2.5vl:3b").strip(),
            "temperature": 0.1,
            "max_tokens": 120,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"}},
                    ],
                }
            ],
        }
        headers = {"Content-Type": "application/json", "User-Agent": "VisionOps-CCTV/1.0"}
        if cfg.api_key.strip():
            headers["Authorization"] = f"Bearer {cfg.api_key.strip()}"

        try:
            req = urllib.request.Request(
                endpoint,
                data=json.dumps(body).encode("utf-8"),
                headers=headers,
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="replace"))
            content = (
                ((data.get("choices") or [{}])[0].get("message") or {}).get("content")
                or ""
            )
            if isinstance(content, list):
                content = " ".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
            return parse_vlm_activity_json(str(content))
        except Exception as exc:
            logger.debug("OpenAI-compatible VLM request failed (%s): %s", endpoint, exc)
            return None

    def classify_person_crop(
        self,
        crop_rgb: np.ndarray,
        cfg: VLMConfig,
        scene_context: Optional[dict[str, Any]] = None,
    ) -> Optional[dict[str, Any]]:
        """Classify a single RGB person context crop using the configured VLM backend."""
        if not cfg.enabled or cfg.backend == "off" or crop_rgb is None or crop_rgb.size == 0:
            return None
        backend = (cfg.backend or "clip_fast").strip().lower()
        if backend == "clip_fast":
            out = self._infer_clip_fast(crop_rgb, cfg, scene_context=scene_context)
        elif backend == "openai_compatible":
            out = self._infer_openai_compatible(crop_rgb, cfg, scene_context=scene_context)
        elif backend == "openvino_local":
            out = self._infer_openvino_local(crop_rgb, cfg, scene_context=scene_context)
        else:
            out = None
        if out is not None:
            self._last_ok_at = time.monotonic()
            self._last_error = ""
        return out
