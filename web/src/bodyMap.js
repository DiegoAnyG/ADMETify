/**
 * Anatomical Multi-Organ Risk Diagram (Medical-Illustration Layered SVG).
 *
 * Uses 7 pixel-registered high-resolution PNG sprites extracted cleanly from the
 * Stage-4 anatomical model (`base_body.png` + 6 organ luminance sprites) inside an
 * interactive `600x450` SVG viewBox, tinted dynamically by organ severity via
 * `<feComponentTransfer color-interpolation-filters="sRGB">` and paired with floating
 * horizontal severity bars and non-crossing pointer lines.
 */

import baseBodyUrl from "./assets/anatomy/base_body.png";
import organBrainUrl from "./assets/anatomy/organ_brain.png";
import organLungsUrl from "./assets/anatomy/organ_lungs.png";
import organHeartUrl from "./assets/anatomy/organ_heart.png";
import organLiverUrl from "./assets/anatomy/organ_liver.png";
import organKidneyUrl from "./assets/anatomy/organ_kidney.png";
import organGiUrl from "./assets/anatomy/organ_gi.png";

export const SEVERITY_PALETTE = {
  unaffected: {
    primary: "#64748B",
    badgeFill: "#F8FAFC",
    badgeStroke: "#CBD5E1",
    organFill: "#DDE4EC",
    organStroke: "#7A8A9C",
    iconFill: "#CBD5E1",
    iconStroke: "#64748B",
    connector: "#94A3B8",
    pillBg: "#64748B",
    label: "NO SIGNAL",
    bar: "#94A3B8",
    tier: "unaffected",
    filterKey: "unaffected",
  },
  low: {
    primary: "#3B82F6",
    badgeFill: "#EFF6FF",
    badgeStroke: "#5B8FB9",
    organFill: "#A9CFF7",
    organStroke: "#2A60A6",
    iconFill: "#BFDBFE",
    iconStroke: "#2563EB",
    connector: "#475569",
    pillBg: "#5B8FB9",
    label: "LOW",
    bar: "#5B8FB9",
    tier: "low",
    filterKey: "low",
  },
  moderate: {
    primary: "#D9822B",
    badgeFill: "#FEF5E7",
    badgeStroke: "#D98A2B",
    organFill: "#FACB9B",
    organStroke: "#A95314",
    iconFill: "#F6C88B",
    iconStroke: "#B45309",
    connector: "#475569",
    pillBg: "#D98A2B",
    label: "MODERATE",
    bar: "#EE9B4D",
    tier: "moderate",
    filterKey: "moderate",
  },
  high: {
    primary: "#DC5A32",
    badgeFill: "#FDECE4",
    badgeStroke: "#E56B38",
    organFill: "#F5A486",
    organStroke: "#A63D1C",
    iconFill: "#F7B094",
    iconStroke: "#C2410C",
    connector: "#475569",
    pillBg: "#E56B38",
    label: "HIGH",
    bar: "#E56B38",
    tier: "high",
    filterKey: "high",
  },
  critical: {
    primary: "#C8432B",
    badgeFill: "#FDE8E4",
    badgeStroke: "#DC4A2D",
    organFill: "#ED8468",
    organStroke: "#8C2812",
    iconFill: "#F5A08B",
    iconStroke: "#9A3412",
    connector: "#334155",
    pillBg: "#DC4A2D",
    label: "CRITICAL",
    bar: "#DF5840",
    tier: "high",
    filterKey: "critical",
  },
};

/**
 * Compute linear transfer parameters mapping standardized sprite luminance
 * [L_ink = 85/255, L_fill = 235/255] onto any target (strokeRgb, fillRgb).
 */
function buildTintFilter(id, strokeRgb, fillRgb) {
  const L_INK = 85 / 255;
  const SPAN = (235 - 85) / 255;
  const funcs = ["R", "G", "B"].map((ch, idx) => {
    const slope = (fillRgb[idx] - strokeRgb[idx]) / SPAN;
    const intercept = strokeRgb[idx] - slope * L_INK;
    return `<feFunc${ch} type="linear" slope="${slope.toFixed(4)}" intercept="${intercept.toFixed(4)}"/>`;
  });
  return `
    <filter id="${id}" color-interpolation-filters="sRGB">
      <feComponentTransfer>
        ${funcs.join("\n        ")}
      </feComponentTransfer>
    </filter>
  `;
}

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
const BAR_W = 104;
const BAR_H = 8.5;

// Centered anatomical mannequin sprite box matching extraction coordinates
const IMG_X = 148;
const IMG_Y = 14;
const IMG_W = 304;
const IMG_H = 416;

// Anatomical draw order + sprite mapping (painter's algorithm)
const ORGAN_LAYERS = [
  { organId: "organ-brain", url: organBrainUrl },
  { organId: "organ-kidney", url: organKidneyUrl },
  { organId: "organ-lungs", url: organLungsUrl },
  { organId: "organ-gi", url: organGiUrl },
  { organId: "organ-liver", url: organLiverUrl },
  { organId: "organ-heart", url: organHeartUrl },
];

// Pixel-verified SVG anchors + non-crossing floating callouts (Stage-4 style)
const ORGAN_NODES = [
  {
    organId: "organ-lungs",
    key: "lungs",
    label: "Lungs",
    column: "left",
    x: 28,
    y: 152,
    ax: 274.8,
    ay: 173.0,
  },
  {
    organId: "organ-liver",
    key: "liver",
    label: "Liver",
    column: "left",
    x: 28,
    y: 221,
    ax: 275.6,
    ay: 220.5,
  },
  {
    organId: "organ-brain",
    key: "brain",
    label: "Brain",
    column: "right",
    x: 462,
    y: 51,
    ax: 310.6,
    ay: 50.8,
  },
  {
    organId: "organ-heart",
    key: "heart",
    label: "Heart",
    column: "right",
    x: 462,
    y: 138,
    ax: 305.7,
    ay: 178.1,
  },
  {
    organId: "organ-kidney",
    key: "kidneys",
    label: "Kidneys",
    column: "right",
    x: 462,
    y: 212,
    ax: 325.5,
    ay: 243.3,
  },
  {
    organId: "organ-gi",
    key: "gi_tract",
    label: "GI Tract",
    column: "right",
    x: 462,
    y: 284,
    ax: 300.9,
    ay: 291.4,
  },
];

export function renderHumanBodySvg(organs = {}, selectedOrganId = null) {
  const getOrganInfo = (organId) => {
    const o = organs?.[organId];
    const score = Number(o?.score ?? 0);
    const st = organStateFromScore(score, o?.alert_level);
    return { score, st, isAffected: st.tier !== "unaffected" };
  };

  const organImagesMarkup = ORGAN_LAYERS.map(({ organId, url }) => {
    const { st, isAffected } = getOrganInfo(organId);
    const opacity = isAffected ? "1" : "0.52";
    return `
      <g id="${organId}" class="mannequin-organ-layer" data-organ-id="${organId}" data-state="${st.tier}">
        <image href="${url}"
               x="${IMG_X}" y="${IMG_Y}" width="${IMG_W}" height="${IMG_H}"
               preserveAspectRatio="xMidYMid meet"
               filter="url(#organ-tint-${st.filterKey})"
               opacity="${opacity}"/>
      </g>
    `;
  }).join("");

  const nodesMarkup = ORGAN_NODES.map((node) => {
    const { score, st, isAffected } = getOrganInfo(node.organId);
    const isSelected = selectedOrganId === node.organId;
    const connStroke = isSelected ? "#0F172A" : isAffected ? "#475569" : "#94A3B8";
    const connW = isSelected ? 1.75 : 1.35;
    const dotFill = isSelected ? "#0F172A" : isAffected ? "#475569" : "#64748B";
    const clamped = Math.max(0, Math.min(1, score));
    const fillW = clamped > 0 ? Math.max(5, Math.round(clamped * BAR_W)) : 0;

    const lineStartX = node.column === "left" ? node.x + BAR_W + 10 : node.x - 10;
    const lineStartY = node.y;
    const hitX = node.x - 8;
    const hitY = node.y - 22;

    return `
      <g id="node-${node.key}"
         class="body-organ-node ${isSelected ? "is-selected" : ""}"
         data-organ-id="${node.organId}"
         data-state="${st.tier}"
         role="button"
         tabindex="0"
         aria-pressed="${isSelected ? "true" : "false"}"
         aria-label="${node.label}: perturbation score ${score.toFixed(2)}, ${st.label}">
        <line x1="${lineStartX}" y1="${lineStartY}" x2="${node.ax}" y2="${node.ay}"
              stroke="${connStroke}"
              stroke-width="${connW}"
              stroke-linecap="round"
              class="body-connector"/>
        <circle cx="${node.ax}" cy="${node.ay}" r="3.2"
                fill="${dotFill}"
                stroke="#FFFFFF"
                stroke-width="1.2"
                class="body-anchor-dot"/>
        <rect x="${hitX}" y="${hitY}" width="${BAR_W + 16}" height="42" rx="8"
              fill="${isSelected ? "#F1F5F9" : "transparent"}"
              stroke="${isSelected ? "#CBD5E1" : "none"}"
              stroke-width="1"
              class="body-callout-bg"/>
        <text x="${node.x}" y="${node.y - 3}"
              text-anchor="start"
              font-size="14"
              font-weight="600"
              fill="#0F172A">${node.label}</text>
        <text x="${node.x + BAR_W}" y="${node.y - 3}"
              text-anchor="end"
              font-size="12"
              font-weight="600"
              fill="${isAffected ? st.primary : "#64748B"}"
              style="font-variant-numeric:tabular-nums">${score.toFixed(2)}</text>
        <rect x="${node.x}" y="${node.y + 4}" width="${BAR_W}" height="${BAR_H}" rx="4.25"
              fill="#E2E8F0"/>
        ${
          fillW > 0
            ? `<rect x="${node.x}" y="${node.y + 4}" width="${fillW}" height="${BAR_H}" rx="4.25" fill="${st.bar}"/>`
            : ""
        }
      </g>
    `;
  }).join("");

  return `
    <svg class="human-body-svg" viewBox="0 0 ${W} ${H}" role="img"
         aria-label="Interactive human anatomical organ perturbation diagram">
      <title>ADMETify Anatomical Organ Risk Map</title>
      <defs>
        ${buildTintFilter("organ-tint-unaffected", [0.478, 0.541, 0.612], [0.867, 0.894, 0.925])}
        ${buildTintFilter("organ-tint-low", [0.165, 0.376, 0.651], [0.663, 0.812, 0.969])}
        ${buildTintFilter("organ-tint-moderate", [0.663, 0.325, 0.078], [0.980, 0.796, 0.608])}
        ${buildTintFilter("organ-tint-high", [0.651, 0.239, 0.110], [0.961, 0.643, 0.525])}
        ${buildTintFilter("organ-tint-critical", [0.549, 0.157, 0.071], [0.929, 0.518, 0.408])}
      </defs>

      <!-- Clean pure white canvas -->
      <rect x="0" y="0" width="${W}" height="${H}" rx="12" fill="#FFFFFF"/>

      <!-- Translucent Medical Mannequin Base Silhouette -->
      <image href="${baseBodyUrl}"
             x="${IMG_X}" y="${IMG_Y}" width="${IMG_W}" height="${IMG_H}"
             preserveAspectRatio="xMidYMid meet"/>

      <!-- Pixel-Registered Interactive Anatomical Organ Layers -->
      ${organImagesMarkup}

      <!-- Floating Stage-4 Callouts -->
      ${nodesMarkup}
    </svg>
  `;
}
