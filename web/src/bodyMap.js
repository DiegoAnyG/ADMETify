/**
 * Anatomical Multi-Organ Risk Diagram (Stage-4 Medical Illustration Style).
 *
 * Implements the clean `unslop-ui` floating callout design:
 *  - Pure crisp white canvas with zero gridlines or boxed callout chrome on idle
 *  - Translucent anatomical silhouette (head to upper thighs, neutral front pose)
 *  - Dimensional linear-gradient organ shading (<g id="organ-{key}" data-state="...">)
 *  - Floating clickable callouts (<g id="node-{key}" data-state="...">) with straight
 *    pointer lines, circular organ anchor dots, tabular numeric scores, and rounded bars
 */

export const SEVERITY_PALETTE = {
  unaffected: {
    primary: "#64748B",
    badgeFill: "#F8FAFC",
    badgeStroke: "#CBD5E1",
    organFill: "url(#org-grad-unaffected)",
    organStroke: "#64748B",
    iconFill: "#CBD5E1",
    iconStroke: "#64748B",
    connector: "#64748B",
    pillBg: "#64748B",
    label: "NO SIGNAL",
    bar: "#94A3B8",
    tier: "unaffected",
  },
  low: {
    primary: "#3B82F6",
    badgeFill: "#EFF6FF",
    badgeStroke: "#5B8FB9",
    organFill: "url(#org-grad-low)",
    organStroke: "#2563EB",
    iconFill: "#BFDBFE",
    iconStroke: "#2563EB",
    connector: "#475569",
    pillBg: "#5B8FB9",
    label: "LOW",
    bar: "#5B8FB9",
    tier: "low",
  },
  moderate: {
    primary: "#D9822B",
    badgeFill: "#FEF5E7",
    badgeStroke: "#D98A2B",
    organFill: "url(#org-grad-moderate)",
    organStroke: "#B45309",
    iconFill: "#F6C88B",
    iconStroke: "#B45309",
    connector: "#475569",
    pillBg: "#D98A2B",
    label: "MODERATE",
    bar: "#EE9B4D",
    tier: "moderate",
  },
  high: {
    primary: "#DC5A32",
    badgeFill: "#FDECE4",
    badgeStroke: "#E56B38",
    organFill: "url(#org-grad-high)",
    organStroke: "#B93815",
    iconFill: "#F7B094",
    iconStroke: "#C2410C",
    connector: "#475569",
    pillBg: "#E56B38",
    label: "HIGH",
    bar: "#E56B38",
    tier: "high",
  },
  critical: {
    primary: "#C8432B",
    badgeFill: "#FDE8E4",
    badgeStroke: "#DC4A2D",
    organFill: "url(#org-grad-critical)",
    organStroke: "#9A3412",
    iconFill: "#F5A08B",
    iconStroke: "#9A3412",
    connector: "#334155",
    pillBg: "#DC4A2D",
    label: "CRITICAL",
    bar: "#DF5840",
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
const BAR_W = 104;
const BAR_H = 8.5;

// Stage-4 floating callout positions (Lungs & Liver left; Brain, Heart, Kidneys, GI Tract right)
const ORGAN_NODES = [
  {
    organId: "organ-lungs",
    key: "lungs",
    label: "Lungs",
    column: "left",
    x: 28,
    y: 158,
    ax: 273,
    ay: 184,
  },
  {
    organId: "organ-liver",
    key: "liver",
    label: "Liver",
    column: "left",
    x: 28,
    y: 242,
    ax: 274,
    ay: 242,
  },
  {
    organId: "organ-brain",
    key: "brain",
    label: "Brain",
    column: "right",
    x: 462,
    y: 58,
    ax: 314,
    ay: 58,
  },
  {
    organId: "organ-heart",
    key: "heart",
    label: "Heart",
    column: "right",
    x: 462,
    y: 148,
    ax: 309,
    ay: 198,
  },
  {
    organId: "organ-kidney",
    key: "kidneys",
    label: "Kidneys",
    column: "right",
    x: 462,
    y: 224,
    ax: 329,
    ay: 274,
  },
  {
    organId: "organ-gi",
    key: "gi_tract",
    label: "GI Tract",
    column: "right",
    x: 462,
    y: 298,
    ax: 314,
    ay: 322,
  },
];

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
        <linearGradient id="mannequin-body-grad" x1="25%" y1="0%" x2="75%" y2="100%">
          <stop offset="0%" stop-color="#F8FAFC" stop-opacity="0.96"/>
          <stop offset="52%" stop-color="#EDF2F7" stop-opacity="0.92"/>
          <stop offset="100%" stop-color="#E2E8F0" stop-opacity="0.92"/>
        </linearGradient>
        <linearGradient id="org-grad-unaffected" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stop-color="#E2E8F0"/>
          <stop offset="100%" stop-color="#CBD5E1"/>
        </linearGradient>
        <linearGradient id="org-grad-low" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stop-color="#BFDBFE"/>
          <stop offset="100%" stop-color="#93C5FD"/>
        </linearGradient>
        <linearGradient id="org-grad-moderate" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stop-color="#FBD5A5"/>
          <stop offset="100%" stop-color="#F4A862"/>
        </linearGradient>
        <linearGradient id="org-grad-high" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stop-color="#FBB69B"/>
          <stop offset="100%" stop-color="#EC7D58"/>
        </linearGradient>
        <linearGradient id="org-grad-critical" x1="0%" y1="0%" x2="100%" y2="100%">
          <stop offset="0%" stop-color="#F6A28B"/>
          <stop offset="100%" stop-color="#DF6042"/>
        </linearGradient>
      </defs>

      <!-- Clean pure white canvas -->
      <rect x="0" y="0" width="${W}" height="${H}" rx="12" fill="#FFFFFF"/>

      <!-- Translucent Anatomical Mannequin Silhouette (head to upper thighs, relaxed front pose) -->
      <g class="mannequin-shell" aria-hidden="true">
        <path d="M300,24
                 C319,24 331,38 331,60
                 C331,77 324,90 316,97
                 L316,113
                 C336,118 365,127 378,146
                 C390,164 401,224 413,294
                 C415,305 424,315 428,328
                 C430,334 426,339 422,337
                 L414,327
                 L416,344 C416,349 411,350 409,345 L405,329
                 L403,348 C402,352 397,352 396,347 L395,328
                 L391,343 C390,347 385,346 386,341 L389,313
                 C379,261 368,216 360,188
                 L354,191
                 C353,235 355,281 361,332
                 C365,366 365,402 361,434
                 M239,434
                 C235,402 235,366 239,332
                 C245,281 247,235 246,191
                 L240,188
                 C232,216 221,261 211,313
                 L214,341 C215,346 210,347 209,343 L205,328
                 L204,347 C203,352 198,352 197,348 L195,329
                 L191,345 C189,350 184,349 184,344 L186,327
                 L178,337 C174,339 170,334 172,328
                 C176,315 185,305 187,294
                 C199,224 210,164 222,146
                 C235,127 264,118 284,113
                 L284,97
                 C276,90 269,77 269,60
                 C269,38 281,24 300,24 Z"
              fill="url(#mannequin-body-grad)"
              stroke="#8A9BAE"
              stroke-width="1.45"
              stroke-linejoin="round"
              stroke-linecap="round"/>
        <!-- Inner thigh contour & subtle clavicles -->
        <path d="M286,434 L294,366 C295,359 305,359 306,366 L314,434
                 M269,58 C264,61 264,72 270,76 M331,58 C336,61 336,72 330,76"
              fill="none" stroke="#8A9BAE" stroke-width="1.35" stroke-linecap="round"/>
        <path d="M262,132 C278,137 291,139 300,139 C309,139 322,137 338,132"
              fill="none" stroke="#94A3B8" stroke-width="1.0" opacity="0.55" stroke-linecap="round"/>
        <!-- Trachea leading into lungs -->
        <path d="M296,105 L296,154 M304,105 L304,154 M296,113 L304,113 M296,120 L304,120 M296,127 L304,127 M296,134 L304,134 M296,141 L304,141"
              fill="none" stroke="#94A3B8" stroke-width="1.0" opacity="0.6" stroke-linecap="round"/>
      </g>

      <!-- Single-Source Anatomical Organ Layers -->
      <!-- 1. BRAIN -->
      <g id="organ-brain" class="mannequin-organ-layer" data-organ-id="organ-brain" data-state="${stBrain.st.tier}">
        <path d="M299,34 C283,34 274,45 275,60 C276,70 284,77 295,76 L299,76 Z"
              fill="${stBrain.st.organFill}" stroke="${stBrain.st.organStroke}" stroke-width="1.3" stroke-linejoin="round"/>
        <path d="M301,34 C317,34 326,45 325,60 C324,70 316,77 305,76 L301,76 Z"
              fill="${stBrain.st.organFill}" stroke="${stBrain.st.organStroke}" stroke-width="1.3" stroke-linejoin="round"/>
        <path d="M296,76 L304,76 L302,86 L298,86 Z"
              fill="${stBrain.st.organFill}" stroke="${stBrain.st.organStroke}" stroke-width="1.05" stroke-linejoin="round"/>
        <path d="M284,44 C289,46 293,50 288,55 M280,56 C286,58 291,61 288,66 M285,68 C290,69 294,72 293,74
                 M316,44 C311,46 307,50 312,55 M320,56 C314,58 309,61 312,66 M315,68 C310,69 306,72 307,74"
              fill="none" stroke="${stBrain.st.organStroke}" stroke-width="0.95" stroke-linecap="round" opacity="0.72"/>
      </g>

      <!-- 2. LUNGS -->
      <g id="organ-lungs" class="mannequin-organ-layer" data-organ-id="organ-lungs" data-state="${stLungs.st.tier}">
        <path d="M295,150 C275,150 257,172 255,211 C255,225 268,231 284,223 C292,218 295,206 295,150 Z"
              fill="${stLungs.st.organFill}" stroke="${stLungs.st.organStroke}" stroke-width="1.35" stroke-linejoin="round"/>
        <path d="M305,150 C325,150 343,172 345,211 C345,225 332,231 318,223 C310,218 305,206 305,150 Z"
              fill="${stLungs.st.organFill}" stroke="${stLungs.st.organStroke}" stroke-width="1.35" stroke-linejoin="round"/>
        <path d="M295,158 L282,173 M286,168 L273,190 M283,178 L269,205 M305,158 L318,173 M314,168 L327,190 M317,178 L331,205
                 M261,184 C272,186 282,185 291,180 M338,193 C329,196 320,202 313,210"
              fill="none" stroke="${stLungs.st.organStroke}" stroke-width="0.95" stroke-linecap="round" opacity="0.58"/>
      </g>

      <!-- 3. HEART -->
      <g id="organ-heart" class="mannequin-organ-layer" data-organ-id="organ-heart" data-state="${stHeart.st.tier}">
        <path d="M298,174 L298,188 M302,174 C302,167 311,167 312,175 L311,186 M307,177 L314,183"
              fill="none" stroke="${stHeart.st.organStroke}" stroke-width="2.1" stroke-linecap="round"/>
        <path d="M300,185 C291,183 286,194 290,206 C294,216 305,222 313,222 C320,218 325,208 322,196 C320,186 309,183 300,185 Z"
              fill="${stHeart.st.organFill}" stroke="${stHeart.st.organStroke}" stroke-width="1.4" stroke-linejoin="round"/>
        <path d="M302,193 C301,201 305,208 311,214"
              fill="none" stroke="${stHeart.st.organStroke}" stroke-width="1.0" opacity="0.72" stroke-linecap="round"/>
      </g>

      <!-- 4. KIDNEYS -->
      <g id="organ-kidney" class="mannequin-organ-layer" data-organ-id="organ-kidney" data-state="${stKidney.st.tier}">
        <path d="M274,264 C267,264 263,272 264,283 C265,291 271,295 276,292 C279,289 278,284 276,281 C274,278 276,274 278,271 C279,268 277,264 274,264 Z"
              fill="${stKidney.st.organFill}" stroke="${stKidney.st.organStroke}" stroke-width="1.3" stroke-linejoin="round"/>
        <path d="M326,264 C333,264 337,272 336,283 C335,291 329,295 324,292 C321,289 322,284 324,281 C326,278 324,274 322,271 C321,268 323,264 326,264 Z"
              fill="${stKidney.st.organFill}" stroke="${stKidney.st.organStroke}" stroke-width="1.3" stroke-linejoin="round"/>
        <path d="M277,283 L283,312 M323,283 L317,312"
              fill="none" stroke="${stKidney.st.organStroke}" stroke-width="0.95" opacity="0.55" stroke-linecap="round"/>
      </g>

      <!-- 5. LIVER -->
      <g id="organ-liver" class="mannequin-organ-layer" data-organ-id="organ-liver" data-state="${stLiver.st.tier}">
        <path d="M259,246 C258,231 270,224 290,225 C305,226 320,229 322,237 C318,245 302,251 287,258 C274,264 260,260 259,246 Z"
              fill="${stLiver.st.organFill}" stroke="${stLiver.st.organStroke}" stroke-width="1.4" stroke-linejoin="round"/>
        <path d="M294,227 C293,237 294,245 296,251"
              fill="none" stroke="${stLiver.st.organStroke}" stroke-width="1.05" opacity="0.65" stroke-linecap="round"/>
      </g>

      <!-- 6. GI TRACT (stomach + haustrated colon frame + coiled small intestine) -->
      <g id="organ-gi" class="mannequin-organ-layer" data-organ-id="organ-gi" data-state="${stGi.st.tier}">
        <path d="M306,239 C319,236 333,244 332,259 C331,270 317,275 304,271 C296,269 294,262 299,257 C304,252 303,243 306,239 Z"
              fill="${stGi.st.organFill}" stroke="${stGi.st.organStroke}" stroke-width="1.3" stroke-linejoin="round"/>
        <path d="M268,286 C262,286 262,344 273,348 L292,348 C296,348 298,356 298,366
                 C302,366 305,356 308,349 L327,348 C338,344 338,286 332,286
                 C323,281 277,281 268,286 Z"
              fill="${stGi.st.organFill}" stroke="${stGi.st.organStroke}" stroke-width="1.3" stroke-linejoin="round" opacity="0.92"/>
        <path d="M276,298 C286,295 314,295 324,299 C326,304 322,309 314,309 L284,309
                 C276,309 274,316 282,318 L318,318 C325,319 325,327 316,328 L282,328
                 C276,328 276,336 285,337 L314,337"
              fill="none" stroke="${stGi.st.organStroke}" stroke-width="1.25" stroke-linecap="round" stroke-linejoin="round"/>
      </g>

      <!-- Floating Stage-4 Callouts -->
      ${nodesMarkup}
    </svg>
  `;
}
