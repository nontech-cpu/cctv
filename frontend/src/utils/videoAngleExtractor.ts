/**
 * Client-side 360° turn-around video frame extractor.
 * Extracts 4 crisp evenly-spaced frames (Front, Right, Back, Left) directly in the browser
 * via HTML5 <video> + <canvas> — zero video upload or ffmpeg required on the server!
 */

export type ExtractedAngleKey = "front" | "right" | "back" | "left";

export interface ExtractedAngleFrame {
  angle: ExtractedAngleKey;
  file: File;
  previewUrl: string;
}

export function isVideoFile(file: File): boolean {
  const lower = (file.name || "").toLowerCase();
  return (
    file.type.startsWith("video/") ||
    lower.endsWith(".mp4") ||
    lower.endsWith(".webm") ||
    lower.endsWith(".mov") ||
    lower.endsWith(".m4v")
  );
}

function seekVideo(video: HTMLVideoElement, timeSec: number): Promise<void> {
  return new Promise((resolve, reject) => {
    const onSeeked = () => {
      cleanup();
      resolve();
    };
    const onErr = () => {
      cleanup();
      reject(new Error("Failed to seek video frame."));
    };
    const cleanup = () => {
      video.removeEventListener("seeked", onSeeked);
      video.removeEventListener("error", onErr);
    };
    video.addEventListener("seeked", onSeeked);
    video.addEventListener("error", onErr);
    video.currentTime = Math.max(0, timeSec);
  });
}

export async function extractFourAnglesFromVideo(
  file: File,
  maxEdge = 1280
): Promise<ExtractedAngleFrame[]> {
  const objUrl = URL.createObjectURL(file);
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.crossOrigin = "anonymous";
  video.preload = "auto";
  video.src = objUrl;

  try {
    await new Promise<void>((resolve, reject) => {
      const onLoaded = () => {
        cleanup();
        resolve();
      };
      const onErr = () => {
        cleanup();
        reject(new Error("Could not read video file. Try an MP4/WebM/MOV clip."));
      };
      const cleanup = () => {
        video.removeEventListener("loadedmetadata", onLoaded);
        video.removeEventListener("error", onErr);
      };
      video.addEventListener("loadedmetadata", onLoaded);
      video.addEventListener("error", onErr);
    });

    const duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 0;
    if (duration < 0.8) {
      throw new Error("Video is too short. Record at least a 2–4 second slow turn-around clip.");
    }

    const srcW = video.videoWidth || 720;
    const srcH = video.videoHeight || 1280;
    const scale = Math.min(1, maxEdge / Math.max(srcW, srcH));
    const w = Math.max(2, Math.round(srcW * scale));
    const h = Math.max(2, Math.round(srcH * scale));

    const canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("Canvas unavailable in this browser.");

    // Avoid exact 0s/end black/blurry transition frames
    const padStart = Math.min(0.15, duration * 0.04);
    const usable = Math.max(0.4, duration - padStart * 2);
    const sampleFractions: Array<{ angle: ExtractedAngleKey; frac: number }> = [
      { angle: "front", frac: 0.0 },
      { angle: "right", frac: 0.28 },
      { angle: "back", frac: 0.56 },
      { angle: "left", frac: 0.84 },
    ];

    const results: ExtractedAngleFrame[] = [];
    for (const s of sampleFractions) {
      await seekVideo(video, padStart + usable * s.frac);
      ctx.drawImage(video, 0, 0, w, h);
      const blob = await new Promise<Blob>((resolve, reject) => {
        canvas.toBlob(
          (b) => (b ? resolve(b) : reject(new Error(`Could not encode ${s.angle} frame.`))),
          "image/jpeg",
          0.92
        );
      });
      const frameFile = new File([blob], `turn-${s.angle}.jpg`, { type: "image/jpeg" });
      results.push({
        angle: s.angle,
        file: frameFile,
        previewUrl: URL.createObjectURL(blob),
      });
    }
    return results;
  } finally {
    video.pause();
    video.src = "";
    URL.revokeObjectURL(objUrl);
  }
}
