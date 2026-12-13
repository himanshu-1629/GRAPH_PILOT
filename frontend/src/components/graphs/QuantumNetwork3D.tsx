import { useEffect, useRef, useState } from "react";
import { RotateCcw, X } from "lucide-react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";

interface NetworkNodeDef {
  id: string;
  label: string;
  role: string;
  position: [number, number, number];
  color: string;
  coreColor: string;
  radius: number;
}

// 10 deterministic nodes in a balanced 3D orbital sculpture
const NETWORK_NODES: NetworkNodeDef[] = [
  { id: "q0", label: "Node A (q₀)", role: "Superposition entry node", position: [-2.1, 0.55, 0.45], color: "#82ddeb", coreColor: "#36cfc9", radius: 0.3 },
  { id: "q1", label: "Node B (q₁)", role: "Cost-layer coupling hub", position: [-0.85, 1.35, -0.35], color: "#c4a7f7", coreColor: "#9271e8", radius: 0.32 },
  { id: "q2", label: "Node C (q₂)", role: "Phase rotation node", position: [0.65, 1.15, 0.72], color: "#78d8b0", coreColor: "#48bb91", radius: 0.28 },
  { id: "q3", label: "Node D (q₃)", role: "Entanglement bridge", position: [2.05, 0.42, -0.25], color: "#ff9dad", coreColor: "#e86f88", radius: 0.3 },
  { id: "q4", label: "Node E (q₄)", role: "Mixer exploration node", position: [1.45, -0.95, 0.65], color: "#c4a7f7", coreColor: "#9271e8", radius: 0.27 },
  { id: "q5", label: "Node F (q₅)", role: "Central correlation node", position: [0.05, -0.1, -0.15], color: "#82ddeb", coreColor: "#36cfc9", radius: 0.36 },
  { id: "q6", label: "Node G (q₆)", role: "Candidate balance node", position: [-1.45, -0.88, 0.72], color: "#78d8b0", coreColor: "#48bb91", radius: 0.27 },
  { id: "q7", label: "Node H (q₇)", role: "Measurement readout node", position: [-0.25, -1.25, -0.78], color: "#ff9dad", coreColor: "#e86f88", radius: 0.28 },
  { id: "q8", label: "Node I (q₈)", role: "Outer orbital node", position: [0.95, 0.25, -1.35], color: "#e99bc5", coreColor: "#c96ea2", radius: 0.24 },
  { id: "q9", label: "Node J (q₉)", role: "Outer orbital node", position: [-1.1, 0.15, -1.28], color: "#c4a7f7", coreColor: "#9271e8", radius: 0.24 },
];

const NETWORK_EDGES: [number, number][] = [
  [0, 1], [1, 2], [2, 3], [3, 4], [4, 7], [7, 6], [6, 0],
  [0, 5], [1, 5], [2, 5], [3, 5], [4, 5], [6, 5], [7, 5],
  [1, 9], [9, 8], [8, 2], [9, 0], [8, 3],
];

const INITIAL_CAM = new THREE.Vector3(0, 0.35, 6.2);

function canCreateWebGL(): boolean {
  try {
    const canvas = document.createElement("canvas");
    return Boolean(
      canvas.getContext("webgl2") || canvas.getContext("webgl"),
    );
  } catch {
    return false;
  }
}

export function QuantumNetworkSvgFallback() {
  return (
    <svg
      viewBox="0 0 760 280"
      style={{ width: "100%", height: "280px", display: "block" }}
      role="img"
      aria-label="Conceptual quantum network illustration"
    >
      <defs>
        <radialGradient id="fbPearl" cx="50%" cy="50%" r="55%">
          <stop offset="0%" stopColor="#c4a7f7" stopOpacity="0.24" />
          <stop offset="55%" stopColor="#82ddeb" stopOpacity="0.14" />
          <stop offset="100%" stopColor="#fff0f5" stopOpacity="0.0" />
        </radialGradient>
      </defs>
      <ellipse cx="380" cy="140" rx="280" ry="110" fill="url(#fbPearl)" />
      {NETWORK_EDGES.map(([a, b], i) => {
        const na = NETWORK_NODES[a];
        const nb = NETWORK_NODES[b];
        const x1 = 380 + na.position[0] * 115;
        const y1 = 140 - na.position[1] * 78;
        const x2 = 380 + nb.position[0] * 115;
        const y2 = 140 - nb.position[1] * 78;
        return (
          <line key={i} x1={x1} y1={y1} x2={x2} y2={y2} stroke="#a78bfa" strokeOpacity={0.45} strokeWidth={1.6} />
        );
      })}
      {NETWORK_NODES.map((n) => {
        const x = 380 + n.position[0] * 115;
        const y = 140 - n.position[1] * 78;
        return (
          <g key={n.id}>
            <circle cx={x} cy={y} r={n.radius * 46} fill="#ffffff" fillOpacity={0.78} stroke={n.coreColor} strokeWidth={2} />
            <circle cx={x} cy={y} r={n.radius * 22} fill={n.coreColor} fillOpacity={0.75} />
          </g>
        );
      })}
    </svg>
  );
}

export default function QuantumNetwork3D({ height = "320px" }: { height?: string }) {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const [webglOk, setWebglOk] = useState<boolean>(true);
  const [selectedNode, setSelectedNode] = useState<NetworkNodeDef | null>(null);
  const [hoveredLabel, setHoveredLabel] = useState<string | null>(null);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;
    if (!canCreateWebGL()) {
      setWebglOk(false);
      return;
    }

    const reducedMotion =
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;

    let renderer: THREE.WebGLRenderer;
    try {
      renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: "high-performance" });
    } catch {
      setWebglOk(false);
      return;
    }

    const width = container.clientWidth || 760;
    const height = container.clientHeight || 320;
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(width, height);
    renderer.setClearColor(0x000000, 0);
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    const aspect = width / height;
    const camera = new THREE.PerspectiveCamera(42, aspect, 0.1, 40);
    const mobileScale = aspect < 1.25 ? Math.min(1.42, 1.25 / Math.max(aspect, 0.72)) : 1;
    camera.position.copy(INITIAL_CAM).multiplyScalar(mobileScale);
    cameraRef.current = camera;

    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.06;
    controls.enablePan = false;
    controls.minDistance = 4.2;
    controls.maxDistance = 9.0;
    controls.minPolarAngle = Math.PI * 0.22;
    controls.maxPolarAngle = Math.PI * 0.78;
    controls.autoRotate = !reducedMotion;
    controls.autoRotateSpeed = 0.55;
    controlsRef.current = controls;

    // Soft pastel scientific studio lighting
    const ambient = new THREE.AmbientLight(0xffffff, 1.35);
    scene.add(ambient);
    const keyLight = new THREE.DirectionalLight(0xc4a7f7, 1.4);
    keyLight.position.set(5, 6, 6);
    scene.add(keyLight);
    const fillLight = new THREE.DirectionalLight(0x82ddeb, 1.15);
    fillLight.position.set(-5, -3, 4);
    scene.add(fillLight);
    const rimLight = new THREE.PointLight(0xff9dad, 1.6, 14);
    rimLight.position.set(0, -4, -4);
    scene.add(rimLight);

    const group = new THREE.Group();
    scene.add(group);

    // Subtle orbital halo ring behind the network
    const ringGeo = new THREE.TorusGeometry(2.65, 0.008, 12, 96);
    const ringMat = new THREE.MeshBasicMaterial({ color: 0xc4a7f7, transparent: true, opacity: 0.35 });
    const ring1 = new THREE.Mesh(ringGeo, ringMat);
    ring1.rotation.set(Math.PI * 0.42, 0.25, 0);
    group.add(ring1);

    const ring2Geo = new THREE.TorusGeometry(2.95, 0.006, 12, 96);
    const ring2Mat = new THREE.MeshBasicMaterial({ color: 0x36cfc9, transparent: true, opacity: 0.25 });
    const ring2 = new THREE.Mesh(ring2Geo, ring2Mat);
    ring2.rotation.set(Math.PI * 0.62, -0.35, 0.2);
    group.add(ring2);

    const geometries: THREE.BufferGeometry[] = [ringGeo, ring2Geo];
    const materials: THREE.Material[] = [ringMat, ring2Mat];

    // Curved 3D translucent tubes connecting nodes
    NETWORK_EDGES.forEach(([ai, bi], idx) => {
      const pA = new THREE.Vector3(...NETWORK_NODES[ai].position);
      const pB = new THREE.Vector3(...NETWORK_NODES[bi].position);
      const mid = pA.clone().add(pB).multiplyScalar(0.5);
      const bendDir = mid.clone().normalize().multiplyScalar(0.28 + (idx % 3) * 0.06);
      if (mid.lengthSq() < 0.01) bendDir.set(0, 0.35, 0.25);
      const curve = new THREE.CatmullRomCurve3([pA, mid.add(bendDir), pB]);
      const tubeGeo = new THREE.TubeGeometry(curve, 24, 0.02, 8, false);
      const edgeColor = idx % 3 === 0 ? 0x36cfc9 : idx % 3 === 1 ? 0x9271e8 : 0xe99bc5;
      const tubeMat = new THREE.MeshStandardMaterial({
        color: edgeColor,
        emissive: edgeColor,
        emissiveIntensity: 0.22,
        transparent: true,
        opacity: 0.42,
        roughness: 0.35,
      });
      geometries.push(tubeGeo);
      materials.push(tubeMat);
      group.add(new THREE.Mesh(tubeGeo, tubeMat));
    });

    // Translucent glass spheres + luminous inner cores
    const hitMeshes: THREE.Mesh[] = [];
    const nodeGroups: { outer: THREE.Mesh; def: NetworkNodeDef; baseY: number; phase: number }[] = [];

    const outerGeo = new THREE.SphereGeometry(1, 32, 32);
    const coreGeo = new THREE.SphereGeometry(0.46, 20, 20);
    geometries.push(outerGeo, coreGeo);

    NETWORK_NODES.forEach((def, idx) => {
      const nodeG = new THREE.Group();
      nodeG.position.set(...def.position);

      const outerMat = new THREE.MeshPhysicalMaterial({
        color: new THREE.Color(def.color),
        transparent: true,
        opacity: 0.48,
        roughness: 0.1,
        metalness: 0.05,
        clearcoat: 1.0,
        clearcoatRoughness: 0.08,
        ior: 1.45,
      });
      const coreMat = new THREE.MeshStandardMaterial({
        color: new THREE.Color(def.coreColor),
        emissive: new THREE.Color(def.coreColor),
        emissiveIntensity: 0.72,
        roughness: 0.2,
      });
      materials.push(outerMat, coreMat);

      const outer = new THREE.Mesh(outerGeo, outerMat);
      outer.scale.setScalar(def.radius);
      outer.userData = { nodeDef: def };
      const core = new THREE.Mesh(coreGeo, coreMat);
      core.scale.setScalar(def.radius);

      nodeG.add(outer);
      nodeG.add(core);
      group.add(nodeG);
      hitMeshes.push(outer);
      nodeGroups.push({ outer, def, baseY: def.position[1], phase: idx * 0.7 });
    });

    // Raycasting for hover & click
    const raycaster = new THREE.Raycaster();
    const pointer = new THREE.Vector2();
    let hoveredMesh: THREE.Mesh | null = null;

    const getPointerCoords = (ev: PointerEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      pointer.x = ((ev.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.y = -((ev.clientY - rect.top) / rect.height) * 2 + 1;
    };

    const onPointerMove = (ev: PointerEvent) => {
      getPointerCoords(ev);
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(hitMeshes, false);
      const next = hits.length > 0 ? (hits[0].object as THREE.Mesh) : null;
      if (next !== hoveredMesh) {
        if (hoveredMesh) {
          const prevDef = hoveredMesh.userData.nodeDef as NetworkNodeDef;
          hoveredMesh.scale.setScalar(prevDef.radius);
        }
        hoveredMesh = next;
        if (hoveredMesh) {
          const def = hoveredMesh.userData.nodeDef as NetworkNodeDef;
          hoveredMesh.scale.setScalar(def.radius * 1.24);
          renderer.domElement.style.cursor = "pointer";
          setHoveredLabel(def.label);
        } else {
          renderer.domElement.style.cursor = "grab";
          setHoveredLabel(null);
        }
      }
    };

    const onPointerClick = (ev: PointerEvent) => {
      getPointerCoords(ev);
      raycaster.setFromCamera(pointer, camera);
      const hits = raycaster.intersectObjects(hitMeshes, false);
      if (hits.length > 0) {
        setSelectedNode(hits[0].object.userData.nodeDef as NetworkNodeDef);
      }
    };

    renderer.domElement.style.cursor = "grab";
    renderer.domElement.addEventListener("pointermove", onPointerMove);
    renderer.domElement.addEventListener("click", onPointerClick);

    const resizeObserver = new ResizeObserver(() => {
      const w = container.clientWidth || 760;
      const h = container.clientHeight || 320;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    });
    resizeObserver.observe(container);

    const clock = new THREE.Clock();
    let rafId = 0;

    const animate = () => {
      rafId = requestAnimationFrame(animate);
      const t = clock.getElapsedTime();
      if (!reducedMotion) {
        group.position.y = Math.sin(t * 0.55) * 0.08;
        ring1.rotation.z = t * 0.05;
        ring2.rotation.z = -t * 0.04;
      }
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    return () => {
      cancelAnimationFrame(rafId);
      resizeObserver.disconnect();
      renderer.domElement.removeEventListener("pointermove", onPointerMove);
      renderer.domElement.removeEventListener("click", onPointerClick);
      controls.dispose();
      geometries.forEach((g) => g.dispose());
      materials.forEach((m) => m.dispose());
      renderer.dispose();
      if (renderer.domElement.parentNode === container) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  const handleReset = () => {
    if (cameraRef.current && controlsRef.current) {
      cameraRef.current.position.copy(INITIAL_CAM);
      controlsRef.current.target.set(0, 0, 0);
      controlsRef.current.update();
    }
    setSelectedNode(null);
  };

  if (!webglOk) {
    return <QuantumNetworkSvgFallback />;
  }

  return (
    <div style={{ position: "relative", width: "100%", height }}>
      <div
        ref={containerRef}
        style={{ width: "100%", height: "100%", touchAction: "none" }}
        aria-label="Interactive 3D quantum network sculpture. Drag to rotate, click nodes to inspect."
      />

      {/* Floating glass reset button */}
      <button
        type="button"
        onClick={handleReset}
        className="btn btn-sm"
        style={{
          position: "absolute",
          top: 12,
          right: 12,
          borderRadius: "999px",
          background: "rgba(255, 255, 255, 0.72)",
          backdropFilter: "blur(12px)",
        }}
        aria-label="Reset 3D camera view"
        title="Reset camera"
      >
        <RotateCcw size={13} /> Reset view
      </button>

      {/* Subtle hover indicator */}
      {hoveredLabel && !selectedNode && (
        <div
          className="badge"
          style={{
            position: "absolute",
            bottom: 12,
            left: 12,
            pointerEvents: "none",
            background: "rgba(255, 255, 255, 0.85)",
          }}
        >
          Click {hoveredLabel}
        </div>
      )}

      {/* Click contextual tooltip */}
      {selectedNode && (
        <div
          style={{
            position: "absolute",
            bottom: 12,
            left: 12,
            maxWidth: 240,
            padding: "10px 13px",
            borderRadius: 14,
            background: "rgba(255, 252, 255, 0.9)",
            border: "1px solid rgba(146, 113, 232, 0.28)",
            boxShadow: "0 8px 24px rgba(146, 113, 232, 0.16)",
            backdropFilter: "blur(16px)",
            textAlign: "left",
            display: "flex",
            flexDirection: "column",
            gap: 3,
          }}
        >
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
            <strong style={{ fontSize: "var(--text-xs)", color: "var(--text-strong)", display: "inline-flex", alignItems: "center", gap: 6 }}>
              <span style={{ width: 9, height: 9, borderRadius: "50%", background: selectedNode.coreColor, display: "inline-block" }} />
              {selectedNode.label}
            </strong>
            <button
              type="button"
              onClick={() => setSelectedNode(null)}
              style={{ border: "none", background: "transparent", cursor: "pointer", padding: 0, color: "var(--text-muted)" }}
              aria-label="Close node tooltip"
            >
              <X size={13} />
            </button>
          </div>
          <span style={{ fontSize: "0.72rem", color: "var(--text-secondary)" }}>
            {selectedNode.role} (conceptual node)
          </span>
        </div>
      )}
    </div>
  );
}
