/**
 * Decorative light quantum-inspired ambient layer (CSS radial washes + SVG orbitals/waves).
 * Strictly visual atmosphere — does NOT represent real qubit states or measurements.
 */
export function QuantumAtmosphere() {
  return (
    <div className="quantum-atmosphere" aria-hidden="true">
      <div className="quantum-grid" />
      <svg
        viewBox="0 0 1440 900"
        preserveAspectRatio="xMidYMid slice"
        style={{
          position: "absolute",
          inset: 0,
          width: "100%",
          height: "100%",
          opacity: 0.55,
        }}
      >
        <defs>
          <linearGradient id="orbLight" x1="0%" y1="0%" x2="100%" y2="100%">
            <stop offset="0%" stopColor="#9271e8" stopOpacity="0.32" />
            <stop offset="50%" stopColor="#36cfc9" stopOpacity="0.28" />
            <stop offset="100%" stopColor="#ff9dad" stopOpacity="0.18" />
          </linearGradient>
        </defs>
        <ellipse cx="1180" cy="170" rx="340" ry="112" transform="rotate(-16 1180 170)" fill="none" stroke="url(#orbLight)" strokeWidth="1.2" />
        <ellipse cx="1180" cy="170" rx="220" ry="72" transform="rotate(24 1180 170)" fill="none" stroke="#e99bc5" strokeOpacity="0.3" strokeWidth="1" />
        <circle cx="1180" cy="170" r="4" fill="#9271e8" fillOpacity="0.4" />
        <circle cx="940" cy="240" r="3" fill="#36cfc9" fillOpacity="0.45" />
        <circle cx="260" cy="190" r="3" fill="#78d8b0" fillOpacity="0.4" />
        <path
          d="M 0 735 Q 260 660, 520 735 T 1040 735 T 1440 695"
          fill="none"
          stroke="#9271e8"
          strokeOpacity="0.18"
          strokeWidth="1.2"
        />
        <path
          d="M 0 770 Q 290 830, 580 760 T 1160 760 T 1440 795"
          fill="none"
          stroke="#36cfc9"
          strokeOpacity="0.2"
          strokeWidth="1.1"
        />
      </svg>
    </div>
  );
}
