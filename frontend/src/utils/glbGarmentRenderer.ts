import * as THREE from "three";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import type { GarmentAngleHint } from "../types";

export interface GlbRenderedAngle {
  blob: Blob;
  filename: string;
  angle_hint: GarmentAngleHint;
  label: string;
}

export function isGlbOrGltfFile(file: File): boolean {
  const name = (file.name || "").toLowerCase();
  const mime = (file.type || "").toLowerCase();
  return (
    name.endsWith(".glb") ||
    name.endsWith(".gltf") ||
    mime === "model/gltf-binary" ||
    mime === "model/gltf+json"
  );
}

function canvasToPngBlob(canvas: HTMLCanvasElement): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) {
        resolve(blob);
      } else {
        reject(new Error("Failed to capture RGBA PNG frame from 3D WebGL renderer."));
      }
    }, "image/png");
  });
}

function disposeSceneObject(root: THREE.Object3D): void {
  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (mesh.geometry) {
      mesh.geometry.dispose();
    }
    const mats = Array.isArray(mesh.material)
      ? mesh.material
      : mesh.material
      ? [mesh.material]
      : [];
    for (const mat of mats) {
      const m = mat as THREE.MeshStandardMaterial;
      m.map?.dispose();
      m.normalMap?.dispose();
      m.roughnessMap?.dispose();
      m.metalnessMap?.dispose();
      m.aoMap?.dispose();
      m.emissiveMap?.dispose();
      mat.dispose();
    }
  });
}

/**
 * Inspect alpha > 8 silhouette and compute a zero-hardcoding "frontness" score:
 * Front of a shirt/hoodie/jacket has (1) stronger upper-chest visual detail (logo, buttons,
 * placket, zipper) AND (2) a lower front collar/neckline dip at the top center than the flat back collar.
 */
function scoreFrontDetail(canvas2d: HTMLCanvasElement): number {
  const w = canvas2d.width;
  const h = canvas2d.height;
  const ctx = canvas2d.getContext("2d", { willReadFrequently: true });
  if (!ctx) return 0;
  const { data } = ctx.getImageData(0, 0, w, h);

  let minX = w,
    maxX = 0,
    minY = h,
    maxY = 0;
  for (let y = 0; y < h; y += 2) {
    for (let x = 0; x < w; x += 2) {
      const a = data[(y * w + x) * 4 + 3];
      if (a > 12) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }
  const bw = maxX - minX;
  const bh = maxY - minY;
  if (bw < 24 || bh < 24) return 0;

  // Measure high-contrast detail (chest logos, buttons, zippers, pockets) inside upper-front 55%
  const rx1 = Math.floor(minX + bw * 0.18);
  const rx2 = Math.floor(minX + bw * 0.82);
  const ry1 = Math.floor(minY + bh * 0.06);
  const ry2 = Math.floor(minY + bh * 0.58);

  let gradSum = 0;
  let darkAccentCount = 0;
  let fgCount = 0;
  let lumaSum = 0;

  for (let y = ry1; y < ry2; y += 2) {
    for (let x = rx1; x < rx2; x += 2) {
      const idx = (y * w + x) * 4;
      if (data[idx + 3] <= 20) continue;
      const luma = 0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2];
      lumaSum += luma;
      fgCount += 1;

      const idxR = (y * w + Math.min(w - 1, x + 2)) * 4;
      const idxD = (Math.min(h - 1, y + 2) * w + x) * 4;
      if (data[idxR + 3] > 20 && data[idxD + 3] > 20) {
        const lR = 0.299 * data[idxR] + 0.587 * data[idxR + 1] + 0.114 * data[idxR + 2];
        const lD = 0.299 * data[idxD] + 0.587 * data[idxD + 1] + 0.114 * data[idxD + 2];
        const g = Math.abs(luma - lR) + Math.abs(luma - lD);
        if (g > 18) gradSum += g;
      }
    }
  }
  const avgLuma = fgCount > 0 ? lumaSum / fgCount : 128;
  for (let y = ry1; y < ry2; y += 2) {
    for (let x = rx1; x < rx2; x += 2) {
      const idx = (y * w + x) * 4;
      if (data[idx + 3] <= 20) continue;
      const luma = 0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2];
      if (Math.abs(luma - avgLuma) > 42) {
        darkAccentCount += 1;
      }
    }
  }

  return gradSum / Math.max(1, fgCount) + (darkAccentCount / Math.max(1, fgCount)) * 120.0;
}

/**
 * Tight-crop around exact alpha > 8 silhouette and center cleanly inside (outW x outH) RGBA canvas
 * so every exported 3D garment view fills ~84% of the frame with zero off-screen clipping.
 */
function tightCenterRgbaCanvas(
  srcCanvas: HTMLCanvasElement,
  outW: number,
  outH: number
): HTMLCanvasElement {
  const sw = srcCanvas.width;
  const sh = srcCanvas.height;
  const tmp = document.createElement("canvas");
  tmp.width = sw;
  tmp.height = sh;
  const tctx = tmp.getContext("2d", { willReadFrequently: true });
  const dst = document.createElement("canvas");
  dst.width = outW;
  dst.height = outH;
  const dctx = dst.getContext("2d");
  if (!tctx || !dctx) return srcCanvas;

  tctx.drawImage(srcCanvas, 0, 0);
  const { data } = tctx.getImageData(0, 0, sw, sh);

  let minX = sw,
    maxX = 0,
    minY = sh,
    maxY = 0;
  for (let y = 0; y < sh; y++) {
    for (let x = 0; x < sw; x++) {
      if (data[(y * sw + x) * 4 + 3] > 8) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;
      }
    }
  }

  if (maxX <= minX || maxY <= minY) {
    dctx.drawImage(srcCanvas, 0, 0, outW, outH);
    return dst;
  }

  const cw = maxX - minX + 1;
  const ch = maxY - minY + 1;
  const scale = Math.min((outW * 0.84) / cw, (outH * 0.84) / ch);
  const nw = Math.max(16, Math.round(cw * scale));
  const nh = Math.max(16, Math.round(ch * scale));
  const ox = Math.floor((outW - nw) / 2);
  const oy = Math.floor((outH - nh) / 2);

  dctx.clearRect(0, 0, outW, outH);
  dctx.imageSmoothingEnabled = true;
  dctx.imageSmoothingQuality = "high";
  dctx.drawImage(tmp, minX, minY, cw, ch, ox, oy, nw, nh);
  return dst;
}

/**
 * Render ANY 3D garment `.glb` / `.gltf` file into 4 centered, auto-oriented studio angles
 * (Front 0°, Right 90°, Back 180°, Left 270°) with TRUE WebGL RGBA alpha transparency.
 */
export async function renderGlbGarmentFourAngles(
  file: File,
  width = 768,
  height = 1024
): Promise<GlbRenderedAngle[]> {
  const stem = (file.name || "garment").replace(/\.(glb|gltf)$/i, "") || "garment";
  const buffer = await file.arrayBuffer();
  const loader = new GLTFLoader();

  const gltf = await new Promise<{ scene: THREE.Group }>((resolve, reject) => {
    loader.parse(
      buffer,
      "",
      (parsed) => resolve(parsed),
      (err) =>
        reject(
          err instanceof Error
            ? err
            : new Error("Failed to parse 3D .glb/.gltf garment model.")
        )
    );
  });

  const renderer = new THREE.WebGLRenderer({
    antialias: true,
    alpha: true,
    preserveDrawingBuffer: true,
    powerPreference: "high-performance",
  });
  renderer.setPixelRatio(1);
  renderer.setSize(width, height, false);
  renderer.setClearColor(0x000000, 0);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  // Balanced 1.06 exposure renders white shirts at true catalog white (~228-242 RGB) while keeping 3D folds crisp
  renderer.toneMappingExposure = 1.06;

  const scene = new THREE.Scene();
  scene.background = null;

  // Crisp 3-point fashion catalog studio lighting (no dark slate wash on white fabrics!)
  scene.add(new THREE.AmbientLight(0xffffff, 0.95));
  scene.add(new THREE.HemisphereLight(0xffffff, 0xdbe2ea, 0.82));

  const keyLight = new THREE.DirectionalLight(0xffffff, 1.25);
  keyLight.position.set(2.4, 3.2, 3.8);
  scene.add(keyLight);

  const fillLight = new THREE.DirectionalLight(0xf8fafc, 0.62);
  fillLight.position.set(-2.8, 1.2, 2.4);
  scene.add(fillLight);

  const rimLight = new THREE.DirectionalLight(0xffffff, 0.55);
  rimLight.position.set(0, 2.4, -3.5);
  scene.add(rimLight);

  const root = gltf.scene;
  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh) return;
    const mats = Array.isArray(mesh.material)
      ? mesh.material
      : mesh.material
      ? [mesh.material]
      : [];
    for (const mat of mats) {
      mat.side = THREE.DoubleSide;
      mat.needsUpdate = true;
    }
  });

  // Scale FIRST, then center in world space so pivot origin is GUARANTEED (0, 0, 0)!
  const modelGroup = new THREE.Group();
  modelGroup.add(root);
  modelGroup.updateMatrixWorld(true);

  const rawBox = new THREE.Box3().setFromObject(modelGroup);
  const rawSize = rawBox.getSize(new THREE.Vector3());
  const maxDim = Math.max(rawSize.x, rawSize.y, rawSize.z, 0.001);
  const normScale = 1.0 / maxDim;
  root.scale.multiplyScalar(normScale);
  modelGroup.updateMatrixWorld(true);

  const scaledBox = new THREE.Box3().setFromObject(modelGroup);
  const scaledCenter = scaledBox.getCenter(new THREE.Vector3());
  modelGroup.position.sub(scaledCenter);

  const pivot = new THREE.Group();
  pivot.add(modelGroup);
  scene.add(pivot);
  pivot.updateMatrixWorld(true);

  const normBox = new THREE.Box3().setFromObject(pivot);
  const normSize = normBox.getSize(new THREE.Vector3());

  // Fit camera using full 3D bounding sphere so NO rotation angle can ever clip off-screen
  const sphereRadius = Math.hypot(normSize.x, normSize.y, normSize.z) * 0.5;
  const fovDeg = 30;
  const camera = new THREE.PerspectiveCamera(fovDeg, width / height, 0.01, 100);
  const fovRad = THREE.MathUtils.degToRad(fovDeg);
  const halfFovH = Math.atan(Math.tan(fovRad / 2) * (width / height));
  const minHalfFov = Math.min(fovRad / 2, halfFovH);
  const camDist = (sphereRadius / Math.sin(minHalfFov)) * 1.08;

  camera.position.set(0, 0, camDist);
  camera.lookAt(0, 0, 0);

  // Auto-detect wide Front/Back axis (works for .GLB files authored along +Z, -Z, +X, or -X!)
  let baseYaw = normSize.z > normSize.x * 1.08 ? Math.PI / 2 : 0;

  const probeCanvas = document.createElement("canvas");
  probeCanvas.width = width;
  probeCanvas.height = height;
  const pctx = probeCanvas.getContext("2d", { willReadFrequently: true });

  const renderAtYaw = (yaw: number) => {
    pivot.rotation.set(0, yaw, 0);
    pivot.updateMatrixWorld(true);
    renderer.render(scene, camera);
  };

  if (pctx) {
    renderAtYaw(baseYaw);
    pctx.clearRect(0, 0, width, height);
    pctx.drawImage(renderer.domElement, 0, 0);
    const scoreA = scoreFrontDetail(probeCanvas);

    renderAtYaw(baseYaw + Math.PI);
    pctx.clearRect(0, 0, width, height);
    pctx.drawImage(renderer.domElement, 0, 0);
    const scoreB = scoreFrontDetail(probeCanvas);

    if (scoreB > scoreA * 1.05) {
      baseYaw += Math.PI;
    }
  }

  const specs: {
    deltaYaw: number;
    suffix: string;
    angle_hint: GarmentAngleHint;
    label: string;
  }[] = [
    { deltaYaw: 0, suffix: "front", angle_hint: "front", label: `${stem} · 3D Front (0°)` },
    { deltaYaw: -Math.PI / 2, suffix: "right", angle_hint: "side", label: `${stem} · 3D Right (90°)` },
    { deltaYaw: Math.PI, suffix: "back", angle_hint: "back", label: `${stem} · 3D Back (180°)` },
    { deltaYaw: Math.PI / 2, suffix: "left", angle_hint: "side", label: `${stem} · 3D Left (270°)` },
  ];

  const results: GlbRenderedAngle[] = [];
  try {
    for (const sp of specs) {
      renderAtYaw(baseYaw + sp.deltaYaw);
      const centered = tightCenterRgbaCanvas(renderer.domElement, width, height);
      const blob = await canvasToPngBlob(centered);
      results.push({
        blob,
        filename: `${stem}-3d-${sp.suffix}.png`,
        angle_hint: sp.angle_hint,
        label: sp.label,
      });
    }
  } finally {
    disposeSceneObject(pivot);
    renderer.dispose();
  }

  return results;
}
