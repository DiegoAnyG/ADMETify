/**
 * Clinical Vector Translucent Mannequin — Interactive Organ Hazard Diagram.
 *
 * Implements the 4:3 clinical translucent mannequin specification:
 *  - No internal header (canvas-first visual centerpiece)
 *  - Radial cool-clinical background (#FFFFFF -> #EEF3F8) with 80px grid & corner accents
 *  - Translucent anatomical front mannequin (#EAF0F6 / #7B8FA1) with soft specular highlights
 *  - Single-source vector organ layers (<g id="organ-{key}" data-state="...">) linked to
 *    callout nodes (<g id="node-{key}" data-state="...">) so state switches cleanly via
 *    data-state="unaffected | low | moderate | high" without duplicating vector geometry.
 */

export const SEVERITY_PALETTE = {
  unaffected: {
    primary: "#8A9BAE",
    badgeFill: "#F4F7FA",
    badgeStroke: "#8A9BAE",
    organFill: "#DCE4EC",
    organStroke: "#8A9BAE",
    iconFill: "#CBD5E1",
    iconStroke: "#64748B",
    connector: "#94A3B8",
    pillBg: "#8A9BAE",
    label: "NO SIGNAL",
    bar: "#94A3B8",
    tier: "unaffected",
  },
  low: {
    primary: "#5B8FB9",
    badgeFill: "#EFF6FF",
    badgeStroke: "#5B8FB9",
    organFill: "#93C5FD",
    organStroke: "#2563EB",
    iconFill: "#BFDBFE",
    iconStroke: "#2563EB",
    connector: "#5B8FB9",
    pillBg: "#5B8FB9",
    label: "LOW",
    bar: "#5B8FB9",
    tier: "low",
  },
  moderate: {
    primary: "#D98A2B",
    badgeFill: "#FEF5E7",
    badgeStroke: "#D98A2B",
    organFill: "#E6A259",
    organStroke: "#B45309",
    iconFill: "#F6C88B",
    iconStroke: "#B45309",
    connector: "#D98A2B",
    pillBg: "#D98A2B",
    label: "MODERATE",
    bar: "#D98A2B",
    tier: "moderate",
  },
  high: {
    primary: "#E56B38",
    badgeFill: "#FDECE4",
    badgeStroke: "#E56B38",
    organFill: "#F28B66",
    organStroke: "#C2410C",
    iconFill: "#F7B094",
    iconStroke: "#C2410C",
    connector: "#E56B38",
    pillBg: "#E56B38",
    label: "HIGH",
    bar: "#E56B38",
    tier: "high",
  },
  critical: {
    primary: "#DC4A2D",
    badgeFill: "#FDE8E4",
    badgeStroke: "#DC4A2D",
    organFill: "#EE785B",
    organStroke: "#9A3412",
    iconFill: "#F5A08B",
    iconStroke: "#9A3412",
    connector: "#DC4A2D",
    pillBg: "#DC4A2D",
    label: "CRITICAL",
    bar: "#DC4A2D",
    tier: "high",
  },
};

/**
 * Shared style helper used by both the bar chart and the mannequin diagram.
 * Scores below 0.10 (or empty contributions) remain in neutral "unaffected" slate.
 */
export function organStateFromScore(score, alertLevel = "low") {
  const s = Number(score ?? 0);
  if (s >= 0.75 || alertLevel === "critical") return SEVERITY_PALETTE.critical;
  if (s >= 0.50 || alertLevel === "high") return SEVERITY_PALETTE.high;
  if (s >= 0.25 || alertLevel === "moderate") return SEVERITY_PALETTE.moderate;
  if (s >= 0.10) return SEVERITY_PALETTE.low;
  return SEVERITY_PALETTE.unaffected;
}

export function alertStyle(alertLevel, score = null) {
  if (score !== null && score !== undefined) {
    return organStateFromScore(score, alertLevel);
  }
  if (alertLevel === "critical") return SEVERITY_PALETTE.critical;
  if (alertLevel === "high") return SEVERITY_PALETTE.high;
  if (alertLevel === "moderate") return SEVERITY_PALETTE.moderate;
  return SEVERITY_PALETTE.unaffected;
}

const W = 600;
const H = 450;
const BADGE_R = 34; // Balanced 68px diameter inside 600x450 canvas for generous vertical breathing room

// Symmetrical 3-left / 3-right clinical callout layout with zero pill-to-badge overlap
const ORGAN_NODES = [
  {
    organId: "organ-brain",
    key: "brain",
    label: "BRAIN",
    column: "left",
    bx: Math.round(0.165 * W),
    by: Math.round(0.17 * H),
    ax: Math.round(0.488 * W),
    ay: Math.round(0.155 * H),
    pathType: "straight_horizontal",
  },
  {
    organId: "organ-lungs",
    key: "lungs",
    label: "LUNGS",
    column: "left",
    bx: Math.round(0.165 * W),
    by: Math.round(0.47 * H),
    ax: Math.round(0.460 * W),
    ay: Math.round(0.460 * H),
    pathType: "straight_horizontal",
  },
  {
    organId: "organ-kidney",
    key: "kidneys",
    label: "KIDNEYS",
    column: "left",
    bx: Math.round(0.165 * W),
    by: Math.round(0.77 * H),
    ax: Math.round(0.464 * W),
    ay: Math.round(0.648 * H),
    pathType: "elbow_up_right",
  },
  {
    organId: "organ-heart",
    key: "heart",
    label: "HEART",
    column: "right",
    bx: Math.round(0.835 * W),
    by: Math.round(0.20 * H),
    ax: Math.round(0.514 * W),
    ay: Math.round(0.465 * H),
    pathType: "elbow_down_left",
  },
  {
    organId: "organ-liver",
    key: "liver",
    label: "LIVER",
    column: "right",
    bx: Math.round(0.835 * W),
    by: Math.round(0.50 * H),
    ax: Math.round(0.474 * W),
    ay: Math.round(0.556 * H),
    pathType: "straight_horizontal",
  },
  {
    organId: "organ-gi",
    key: "gi_tract",
    label: "GI TRACT",
    column: "right",
    bx: Math.round(0.835 * W),
    by: Math.round(0.79 * H),
    ax: Math.round(0.526 * W),
    ay: Math.round(0.728 * H),
    pathType: "elbow_up_left",
  },
];

function connectorPath(node) {
  const startX = node.column === "left" ? node.bx + BADGE_R : node.bx - BADGE_R;
  const startY = node.by;
  if (node.pathType === "straight_horizontal") {
    if (Math.abs(startY - node.ay) <= 6) {
      return `M ${startX} ${node.ay} L ${node.ax} ${node.ay}`;
    }
    const midX = node.column === "left" ? startX + 38 : startX - 38;
    return `M ${startX} ${startY} L ${midX} ${startY} L ${midX + (node.column === "left" ? 18 : -18)} ${node.ay} L ${node.ax} ${node.ay}`;
  }
  if (node.pathType === "elbow_up_right") {
    const kneeX = startX + 44;
    return `M ${startX} ${startY} L ${kneeX} ${startY} L ${node.ax} ${node.ay}`;
  }
  if (node.pathType === "elbow_down_left") {
    const kneeX = startX - 52;
    return `M ${startX} ${startY} L ${kneeX} ${startY} L ${node.ax} ${node.ay}`;
  }
  // elbow_up_left
  const kneeX = startX - 42;
  return `M ${startX} ${startY} L ${kneeX} ${startY} L ${node.ax} ${node.ay}`;
}

function renderDetailedBadgeIcon(key, fill, stroke) {
  switch (key) {
    case "brain":
      return `
        <g transform="scale(1.12)">
          <path d="M-15,3 C-19,-3 -17,-12 -9,-15 C-5,-18 3,-18 8,-15 C16,-12 19,-4 16,4 C15,9 10,12 5,11 C3,14 -2,15 -6,12 C-11,13 -16,9 -15,3 Z"
                fill="${fill}" stroke="${stroke}" stroke-width="1.5" stroke-linejoin="round"/>
          <path d="M-9,-9 C-5,-11 -2,-7 -4,-3 C-1,-6 4,-7 7,-3 M-11,0 C-7,-2 -4,2 -6,6 M2,-11 C6,-10 10,-6 8,-1 M3,2 C7,1 11,4 9,8 M-2,4 C1,6 3,10 1,13"
                fill="none" stroke="${stroke}" stroke-width="1.15" stroke-linecap="round"/>
          <path d="M-2,12 L-1,18 C1,18 3,17 4,14" fill="none" stroke="${stroke}" stroke-width="1.4" stroke-linecap="round"/>
        </g>`;
    case "lungs":
      return `
        <g transform="scale(1.08)">
          <path d="M0,-18 L0,-5 M0,-7 L-6,-2 M0,-7 L6,-2" fill="none" stroke="${stroke}" stroke-width="1.7" stroke-linecap="round"/>
          <path d="M-2,-15 L2,-15 M-2,-12 L2,-12" stroke="${stroke}" stroke-width="1.1" stroke-linecap="round"/>
          <path d="M-3,-8 C-11,-9 -18,1 -18,12 C-18,16 -13,17 -8,14 C-4,12 -3,8 -3,-8 Z"
                fill="${fill}" stroke="${stroke}" stroke-width="1.5" stroke-linejoin="round"/>
          <path d="M3,-8 C11,-9 18,1 18,12 C18,16 13,17 8,14 C4,12 3,8 3,-8 Z"
                fill="${fill}" stroke="${stroke}" stroke-width="1.5" stroke-linejoin="round"/>
          <path d="M-8,-1 C-11,2 -13,6 -12,10 M8,-1 C11,2 13,6 12,10" fill="none" stroke="${stroke}" stroke-width="1.05" stroke-linecap="round" opacity="0.7"/>
        </g>`;
    case "kidneys":
      return `
        <g transform="scale(1.06)">
          <path d="M-7,-12 C-15,-12 -19,-4 -18,5 C-17,12 -11,15 -6,12 C-3,10 -3,5 -5,2 C-7,-1 -5,-4 -3,-6 C-2,-9 -4,-12 -7,-12 Z"
                fill="${fill}" stroke="${stroke}" stroke-width="1.5" stroke-linejoin="round"/>
          <path d="M7,-12 C15,-12 19,-4 18,5 C17,12 11,15 6,12 C3,10 3,5 5,2 C7,-1 5,-4 3,-6 C2,-9 4,-12 7,-12 Z"
                fill="${fill}" stroke="${stroke}" stroke-width="1.5" stroke-linejoin="round"/>
          <path d="M-4,1 L-1,1 L-1,16 M4,1 L1,1 L1,16" fill="none" stroke="${stroke}" stroke-width="1.35" stroke-linecap="round"/>
        </g>`;
    case "heart":
      return `
        <g transform="scale(1.08)">
          <path d="M-4,-15 L-4,-8 M1,-16 C5,-16 8,-12 6,-7 M-8,-11 L-5,-6"
                fill="none" stroke="${stroke}" stroke-width="1.6" stroke-linecap="round"/>
          <path d="M-1,-8 C-9,-12 -16,-3 -13,6 C-10,13 -2,17 2,18 C6,15 14,9 14,0 C14,-8 6,-11 -1,-8 Z"
                fill="${fill}" stroke="${stroke}" stroke-width="1.5" stroke-linejoin="round"/>
          <path d="M-2,-4 C-4,2 -1,7 3,11 M-6,3 C-2,4 2,3 6,1" fill="none" stroke="${stroke}" stroke-width="1.15" stroke-linecap="round" opacity="0.8"/>
        </g>`;
    case "liver":
      return `
        <g transform="scale(1.08)">
          <path d="M-18,7 C-19,-3 -12,-12 0,-12 C9,-12 18,-9 18,-2 C18,3 11,5 4,6 C-3,7 -10,13 -15,12 C-17,11 -18,9 -18,7 Z"
                fill="${fill}" stroke="${stroke}" stroke-width="1.5" stroke-linejoin="round"/>
          <path d="M1,-11 C0,-4 1,1 3,5" fill="none" stroke="${stroke}" stroke-width="1.2" stroke-linecap="round"/>
          <ellipse cx="4" cy="9" rx="3.4" ry="2.2" fill="${fill}" stroke="${stroke}" stroke-width="1.2"/>
        </g>`;
    case "gi_tract":
      return `
        <g transform="scale(1.05)">
          <path d="M-13,-14 C-15,-6 -13,3 -13,11 C-13,15 -9,16 -5,14 L-5,18 M13,-12 C15,-4 13,4 13,11 C13,15 8,16 4,14"
                fill="none" stroke="${stroke}" stroke-width="3.2" stroke-linecap="round" opacity="0.28"/>
          <path d="M-12,-11 C-16,-11 -16,-3 -12,-3 L11,-3 C15,-3 15,4 11,4 L-11,4 C-15,4 -15,11 -10,11 L8,11 C12,11 12,16 7,16 L0,16 L0,20"
                fill="none" stroke="${stroke}" stroke-width="4.4" stroke-linecap="round" stroke-linejoin="round" opacity="0.45"/>
          <path d="M-12,-11 C-16,-11 -16,-3 -12,-3 L11,-3 C15,-3 15,4 11,4 L-11,4 C-15,4 -15,11 -10,11 L8,11 C12,11 12,16 7,16 L0,16 L0,20"
                fill="none" stroke="${stroke}" stroke-width="1.55" stroke-linecap="round" stroke-linejoin="round"/>
          <path d="M-11,-11 L10,-11 C14,-11 14,-3 11,-3" fill="none" stroke="${stroke}" stroke-width="1.55" stroke-linecap="round"/>
        </g>`;
    default:
      return "";
  }
}

export function renderHumanBodySvg(organs = {}, selectedOrganId = null) {
  const getOrganInfo = (organId) => {
    const o = organs?.[organId];
    const score = Number(o?.score ?? 0);
    const st = organStateFromScore(score, o?.alert_level);
    return { score, st, isAffected: st.tier !== "unaffected" };
  };

  const stBrain = getOrganInfo("organ-brain");
  const stLungs = getOrganInfo("organ-lungs");
  const stHeart = getOrganInfo("organ-heart");
  const stLiver = getOrganInfo("organ-liver");
  const stKidney = getOrganInfo("organ-kidney");
  const stGi = getOrganInfo("organ-gi");

  // 80px clinical background grid lines with corner registration accents
  const gridLines = [];
  for (let x = 80; x < W; x += 80) {
    gridLines.push(`<line x1="${x}" y1="0" x2="${x}" y2="${H}" stroke="#E2E8F0" stroke-width="1" opacity="0.6"/>`);
  }
  for (let y = 80; y < H; y += 80) {
    gridLines.push(`<line x1="0" y1="${y}" x2="${W}" y2="${y}" stroke="#E2E8F0" stroke-width="1" opacity="0.6"/>`);
  }

  const nodesMarkup = ORGAN_NODES.map((node) => {
    const { score, st, isAffected } = getOrganInfo(node.organId);
    const isSelected = selectedOrganId === node.organId;
    const strokeW = isSelected ? 3.2 : isAffected ? 2.8 : 2.2;
    const connW = isSelected ? 2.2 : isAffected ? 1.9 : 1.4;
    const pathD = connectorPath(node);
    const labelY = node.by + BADGE_R + 15;
    const pillY = node.by + BADGE_R + 21;

    return `
      <g id="node-${node.key}"
         class="body-organ-node ${isSelected ? "is-selected" : ""}"
         data-organ-id="${node.organId}"
         data-state="${st.tier}"
         role="button"
         tabindex="0"
         aria-pressed="${isSelected ? "true" : "false"}"
         aria-label="${node.label}: perturbation score ${score.toFixed(2)}, ${st.label}">
        <path d="${pathD}"
              fill="none"
              stroke="${st.connector}"
              stroke-width="${connW}"
              stroke-linecap="round"
              stroke-linejoin="round"
              class="body-connector"/>
        <circle cx="${node.ax}" cy="${node.ay}" r="4.5"
                fill="${st.connector}"
                stroke="#FFFFFF"
                stroke-width="2"
                class="body-anchor-dot"/>
        ${
          isSelected
            ? `<circle cx="${node.bx}" cy="${node.by}" r="${BADGE_R + 5}" fill="none" stroke="${st.primary}" stroke-width="1.6" stroke-dasharray="4 3" opacity="0.75"/>`
            : ""
        }
        <circle cx="${node.bx}" cy="${node.by}" r="${BADGE_R}"
                fill="${st.badgeFill}"
                stroke="${st.badgeStroke}"
                stroke-width="${strokeW}"
                filter="${isAffected ? `url(#glow-${st.tier})` : "none"}"
                class="body-badge-circle"/>
        <g transform="translate(${node.bx}, ${node.by}) scale(0.92)" class="body-badge-icon">
          ${renderDetailedBadgeIcon(node.key, st.iconFill, st.iconStroke)}
        </g>
        <text x="${node.bx}" y="${labelY}"
              text-anchor="middle"
              font-size="11.5"
              font-weight="700"
              letter-spacing="0.06em"
              fill="#1E293B">${node.label}</text>
        <rect x="${node.bx - 25}" y="${pillY}" width="50" height="19" rx="9.5"
              fill="${st.pillBg}"
              class="body-value-pill"/>
        <text x="${node.bx}" y="${pillY + 13.5}"
              text-anchor="middle"
              font-size="11"
              font-weight="600"
              fill="#FFFFFF"
              style="font-variant-numeric:tabular-nums">${score.toFixed(2)}</text>
      </g>
    `;
  }).join("");

  return `
    <svg class="human-body-svg" viewBox="0 0 ${W} ${H}" role="img"
         aria-label="Interactive human anatomical organ perturbation diagram">
      <title>ADMETify Organ Distribution Diagram</title>
      <defs>
        <radialGradient id="clinical-bg-grad" cx="50%" cy="46%" r="64%">
          <stop offset="0%" stop-color="#FFFFFF"/>
          <stop offset="100%" stop-color="#EEF3F8"/>
        </radialGradient>
        <linearGradient id="mannequin-body-grad" x1="25%" y1="0%" x2="75%" y2="100%">
          <stop offset="0%" stop-color="#F6F9FC" stop-opacity="0.95"/>
          <stop offset="48%" stop-color="#EAF0F6" stop-opacity="0.86"/>
          <stop offset="100%" stop-color="#DCE5EF" stop-opacity="0.88"/>
        </linearGradient>
        <linearGradient id="mannequin-highlight" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%" stop-color="#FFFFFF" stop-opacity="0.65"/>
          <stop offset="45%" stop-color="#FFFFFF" stop-opacity="0.05"/>
          <stop offset="100%" stop-color="#94A3B8" stop-opacity="0.16"/>
        </linearGradient>
        <filter id="glow-low" x="-25%" y="-25%" width="150%" height="150%">
          <feDropShadow dx="0" dy="2" stdDeviation="4" flood-color="#5B8FB9" flood-opacity="0.22"/>
        </filter>
        <filter id="glow-moderate" x="-25%" y="-25%" width="150%" height="150%">
          <feDropShadow dx="0" dy="2" stdDeviation="5" flood-color="#D98A2B" flood-opacity="0.24"/>
        </filter>
        <filter id="glow-high" x="-25%" y="-25%" width="150%" height="150%">
          <feDropShadow dx="0" dy="2" stdDeviation="6" flood-color="#E56B38" flood-opacity="0.28"/>
        </filter>
      </defs>

      <!-- Radial clinical background & subtle 80px calibration grid -->
      <rect x="0" y="0" width="${W}" height="${H}" rx="18" fill="url(#clinical-bg-grad)"/>
      <g class="clinical-grid" aria-hidden="true">
        ${gridLines.join("")}
        <!-- Subtle corner registration brackets -->
        <path d="M18,32 L18,18 L32,18 M568,18 L582,18 L582,32 M18,418 L18,432 L32,432 M568,432 L582,432 L582,418"
              fill="none" stroke="#CBD5E1" stroke-width="1.4" stroke-linecap="round"/>
      </g>

      <!-- Translucent Clinical Mannequin Silhouette (head to upper thighs, neutral front pose) -->
      <g class="mannequin-shell" aria-hidden="true">
        <!-- Main body contour -->
        <path d="M300,32
                 C318,32 330,45 330,66
                 C330,82 323,95 316,102
                 L316,118
                 C335,123 364,132 377,151
                 C389,169 399,228 411,298
                 C413,309 422,318 426,331
                 C428,337 424,342 420,340
                 L412,330
                 L414,347 C414,352 409,353 407,348 L403,332
                 L401,351 C400,355 395,355 394,350 L393,331
                 L389,346 C388,350 383,349 384,344 L387,316
                 C377,264 367,220 359,192
                 L353,195
                 C352,238 354,284 360,334
                 C364,368 364,405 360,444
                 L314,444
                 L306,368
                 C305,361 295,361 294,368
                 L286,444
                 L240,444
                 C236,405 236,368 240,334
                 C246,284 248,238 247,195
                 L241,192
                 C233,220 223,264 213,316
                 L216,344 C217,349 212,350 211,346 L207,331
                 L206,350 C205,355 200,355 199,351 L197,332
                 L193,348 C191,353 186,352 186,347 L188,330
                 L180,340 C176,342 172,337 174,331
                 C178,318 187,309 189,298
                 C201,228 211,169 223,151
                 C236,132 265,123 284,118
                 L284,102
                 C277,95 270,82 270,66
                 C270,45 282,32 300,32 Z"
              fill="url(#mannequin-body-grad)"
              stroke="#7B8FA1"
              stroke-width="1.8"
              stroke-linejoin="round"/>
        <!-- Soft anatomical translucent highlights (clavicle, neck, sternum, ears) -->
        <path d="M270,65 C265,67 265,78 271,82 M330,65 C335,67 335,78 329,82"
              fill="#EAF0F6" stroke="#7B8FA1" stroke-width="1.4" stroke-linecap="round"/>
        <path d="M262,135 C278,139 291,141 300,141 C309,141 322,139 338,135"
              fill="none" stroke="#94A3B8" stroke-width="1.1" opacity="0.55" stroke-linecap="round"/>
        <!-- Trachea subtle anatomical guide -->
        <path d="M294,122 L294,174 M306,122 L306,174 M295,130 L305,130 M295,138 L305,138 M295,146 L305,146 M295,154 L305,154 M295,162 L305,162"
              fill="none" stroke="#94A3B8" stroke-width="1.1" opacity="0.5" stroke-linecap="round"/>
      </g>

      <!-- Anatomical Internal Organ Layers (state-driven via data-state attribute) -->
      <!-- 1. BRAIN -->
      <g id="organ-brain" class="mannequin-organ-layer" data-organ-id="organ-brain" data-state="${stBrain.st.tier}">
        <path d="M299,42 C284,42 276,53 277,67 C278,77 286,84 297,83 L299,83 Z"
              fill="${stBrain.st.organFill}" stroke="${stBrain.st.organStroke}" stroke-width="1.35" stroke-linejoin="round"/>
        <path d="M301,42 C316,42 324,53 323,67 C322,77 314,84 303,83 L301,83 Z"
              fill="${stBrain.st.organFill}" stroke="${stBrain.st.organStroke}" stroke-width="1.35" stroke-linejoin="round"/>
        <path d="M285,54 C290,56 293,61 288,65 M283,68 C288,70 293,73 291,77 M315,54 C310,56 307,61 312,65 M317,68 C312,70 307,73 309,77"
              fill="none" stroke="${stBrain.st.organStroke}" stroke-width="1.0" stroke-linecap="round" opacity="0.75"/>
      </g>

      <!-- 2. LUNGS -->
      <g id="organ-lungs" class="mannequin-organ-layer" data-organ-id="organ-lungs" data-state="${stLungs.st.tier}">
        <path d="M294,162 C275,162 257,183 256,219 C256,232 269,237 283,229 C291,224 294,213 294,162 Z"
              fill="${stLungs.st.organFill}" stroke="${stLungs.st.organStroke}" stroke-width="1.4" stroke-linejoin="round"/>
        <path d="M306,162 C325,162 343,183 344,219 C344,232 331,237 317,229 C309,224 306,213 306,162 Z"
              fill="${stLungs.st.organFill}" stroke="${stLungs.st.organStroke}" stroke-width="1.4" stroke-linejoin="round"/>
        <path d="M290,182 C280,188 272,200 270,214 M310,182 C320,188 328,200 330,214"
              fill="none" stroke="${stLungs.st.organStroke}" stroke-width="1.05" stroke-linecap="round" opacity="0.55"/>
      </g>

      <!-- 3. HEART -->
      <g id="organ-heart" class="mannequin-organ-layer" data-organ-id="organ-heart" data-state="${stHeart.st.tier}">
        <path d="M303,186 C303,180 309,179 311,185 L311,192"
              fill="none" stroke="${stHeart.st.organStroke}" stroke-width="2.2" stroke-linecap="round"/>
        <path d="M302,193 C293,190 288,200 292,211 C296,220 306,226 312,226 C318,222 323,213 321,202 C319,192 310,190 302,193 Z"
              fill="${stHeart.st.organFill}" stroke="${stHeart.st.organStroke}" stroke-width="1.45" stroke-linejoin="round"/>
        <path d="M303,200 C301,207 305,213 310,217" fill="none" stroke="${stHeart.st.organStroke}" stroke-width="1.0" opacity="0.7" stroke-linecap="round"/>
      </g>

      <!-- 4. KIDNEYS (paired retroperitoneal behind GI/liver edges) -->
      <g id="organ-kidney" class="mannequin-organ-layer" data-organ-id="organ-kidney" data-state="${stKidney.st.tier}">
        <path d="M276,277 C269,277 265,285 266,295 C267,303 273,306 278,303 C281,300 280,295 278,292 C276,289 278,285 280,283 C281,280 279,277 276,277 Z"
              fill="${stKidney.st.organFill}" stroke="${stKidney.st.organStroke}" stroke-width="1.35" stroke-linejoin="round"/>
        <path d="M324,277 C331,277 335,285 334,295 C333,303 327,306 322,303 C319,300 320,295 322,292 C324,289 322,285 320,283 C319,280 321,277 324,277 Z"
              fill="${stKidney.st.organFill}" stroke="${stKidney.st.organStroke}" stroke-width="1.35" stroke-linejoin="round"/>
      </g>

      <!-- 5. LIVER -->
      <g id="organ-liver" class="mannequin-organ-layer" data-organ-id="organ-liver" data-state="${stLiver.st.tier}">
        <path d="M261,252 C260,238 271,231 289,232 C303,233 318,236 320,244 C317,252 302,257 288,263 C275,269 262,265 261,252 Z"
              fill="${stLiver.st.organFill}" stroke="${stLiver.st.organStroke}" stroke-width="1.45" stroke-linejoin="round"/>
        <path d="M294,234 C293,244 294,251 296,257" fill="none" stroke="${stLiver.st.organStroke}" stroke-width="1.05" opacity="0.65"/>
      </g>

      <!-- 6. GI TRACT (stomach + colon + coiled small intestine) -->
      <g id="organ-gi" class="mannequin-organ-layer" data-organ-id="organ-gi" data-state="${stGi.st.tier}">
        <!-- Stomach -->
        <path d="M306,245 C318,242 332,250 331,264 C330,275 316,280 303,276 C295,274 293,267 298,262 C303,257 303,249 306,245 Z"
              fill="${stGi.st.organFill}" stroke="${stGi.st.organStroke}" stroke-width="1.35" stroke-linejoin="round"/>
        <!-- Large & Small Intestines -->
        <path d="M269,290 C264,290 264,344 274,348 L293,348 C297,348 299,353 299,363
                 C303,363 305,354 308,349 L326,348 C336,344 336,290 331,290
                 C323,286 277,286 269,290 Z"
              fill="${stGi.st.organFill}" stroke="${stGi.st.organStroke}" stroke-width="1.35" stroke-linejoin="round" opacity="0.88"/>
        <!-- Coiled intestinal loops -->
        <path d="M277,301 C287,298 313,298 323,302 C325,307 321,312 313,312 L285,312 C277,312 275,319 283,321 L317,321 C324,322 324,330 315,331 L283,331 C277,331 277,339 286,340 L314,340"
              fill="none" stroke="${stGi.st.organStroke}" stroke-width="1.35" stroke-linecap="round" stroke-linejoin="round"/>
      </g>

      <!-- Linked Callout Nodes (3 left, 3 right) -->
      ${nodesMarkup}
    </svg>
  `;
}
