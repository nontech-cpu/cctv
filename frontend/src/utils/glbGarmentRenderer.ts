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
    canvas.toBlob(
      (blob) => {
        if (blob) {
          resolve(blob);
        } else {
          reject(new Error("Failed to capture RGBA PNG frame from 3D WebGL renderer."));
        }
      },
      "image/png"
    );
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
 * Render a 3D garment `.glb` / `.gltf` file into 4 studio angles
 * (Front 0°, Right 90°, Back 180°, Left 270°) with TRUE WebGL RGBA alpha transparency
 * and directional studio contrast so white garments, black garments, 3D folds,
 * and chest/back logos are 100% preserved without background washout.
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
  // Calibrated 0.88 exposure prevents pure white garments (#FFFFFF) from blowing out 3D seam/fold detail
  renderer.toneMappingExposure = 0.88;

  const scene = new THREE.Scene();
  scene.background = null;

  // Directional 3-point fashion studio rig: cool slate ground bounce preserves crisp 3D folds on white cloth
  scene.add(new THREE.AmbientLight(0xffffff, 0.72));
  scene.add(new THREE.HemisphereLight(0xffffff, 0x94a3b8, 0.65));

  const keyLight = new THREE.DirectionalLight(0xffffff, 1.35);
  keyLight.position.set(2.4, 3.2, 3.8);
  scene.add(keyLight);

  const fillLight = new THREE.DirectionalLight(0xe2e8f0, 0.45);
  fillLight.position.set(-2.8, 1.0, 2.2);
  scene.add(fillLight);

  const rimLight = new THREE.DirectionalLight(0xffffff, 0.55);
  rimLight.position.set(0, 2.4, -3.5);
  scene.add(rimLight);

  const root = gltf.scene;
  // Ensure thin single-sided cloth meshes (CLO3D / Marvelous Designer / Blender) render solid from all sides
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

  // Center & normalize garment cleanly inside a pivot group
  const rawBox = new THREE.Box3().setFromObject(root);
  const rawSize = rawBox.getSize(new THREE.Vector3());
  const rawCenter = rawBox.getCenter(new THREE.Vector3());
  const maxDim = Math.max(rawSize.x, rawSize.y, rawSize.z, 0.001);

  const pivot = new THREE.Group();
  root.position.sub(rawCenter);
  const normScale = 1.0 / maxDim;
  root.scale.multiplyScalar(normScale);
  pivot.add(root);
  scene.add(pivot);

  const normBox = new THREE.Box3().setFromObject(pivot);
  const normSize = normBox.getSize(new THREE.Vector3());

  const fovDeg = 30;
  const camera = new THREE.PerspectiveCamera(fovDeg, width / height, 0.01, 100);
  const fovRad = THREE.MathUtils.degToRad(fovDeg);
  const halfFovH = Math.atan(Math.tan(fovRad / 2) * (width / height));
  const distV = (normSize.y / 2) / Math.tan(fovRad / 2);
  const distH = (Math.max(normSize.x, normSize.z) / 2) / Math.tan(halfFovH);
  const camDist = Math.max(distV, distH) * 1.18;

  camera.position.set(0, 0, camDist);
  camera.lookAt(0, 0, 0);

  const specs: {
    rotY: number;
    suffix: string;
    angle_hint: GarmentAngleHint;
    label: string;
  }[] = [
    { rotY: 0, suffix: "front", angle_hint: "front", label: `${stem} · 3D Front (0°)` },
    { rotY: -Math.PI / 2, suffix: "right", angle_hint: "side", label: `${stem} · 3D Right (90°)` },
    { rotY: Math.PI, suffix: "back", angle_hint: "back", label: `${stem} · 3D Back (180°)` },
    { rotY: Math.PI / 2, suffix: "left", angle_hint: "side", label: `${stem} · 3D Left (270°)` },
  ];

  const results: GlbRenderedAngle[] = [];
  try {
    for (const sp of specs) {
      pivot.rotation.set(0, sp.rotY, 0);
      pivot.updateMatrixWorld(true);
      renderer.render(scene, camera);
      const blob = await canvasToPngBlob(renderer.domElement);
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
