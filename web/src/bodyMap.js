/**
 * Original interactive anatomical body map & vector organ badge component for ADMETify Web.
 */

export const ALERT_STYLE = {
  low: {
    fill: "#e2e8f0",
    stroke: "#64748b",
    badgeBg: "#f1f5f9",
    badgeText: "#334155",
    bar: "#64748b",
    label: "NO SIGNAL",
  },
  moderate: {
    fill: "#fef3c7",
    stroke: "#d97706",
    badgeBg: "#fffbeb",
    badgeText: "#92400e",
    bar: "#f59e0b",
    label: "MODERATE",
  },
  high: {
    fill: "#ffedd5",
    stroke: "#ea580c",
    badgeBg: "#fff7ed",
    badgeText: "#9a3412",
    bar: "#f97316",
    label: "HIGH",
  },
  critical: {
    fill: "#fee2e2",
    stroke: "#dc2626",
    badgeBg: "#fef2f2",
    badgeText: "#991b1b",
    bar: "#ef4444",
    label: "CRITICAL",
  },
};

const ORGAN_CALLOUTS = [
  {
    id: "organ-brain",
    title: "BRAIN",
    shortLabel: "CNS / Brain",
    side: "left",
    bx: 52,
    by: 54,
    ax: 200,
    ay: 44,
    elbowX: 112,
  },
  {
    id: "organ-lungs",
    title: "LUNGS",
    shortLabel: "Lungs",
    side: "left",
    bx: 52,
    by: 162,
    ax: 174,
    ay: 158,
    elbowX: 110,
  },
  {
    id: "organ-kidney",
    title: "KIDNEYS",
    shortLabel: "Kidneys",
    side: "left",
    bx: 52,
    by: 274,
    ax: 174,
    ay: 244,
    elbowX: 112,
  },
  {
    id: "organ-heart",
    title: "HEART",
    shortLabel: "Heart",
    side: "right",
    bx: 348,
    by: 108,
    ax: 205,
    ay: 164,
    elbowX: 288,
  },
  {
    id: "organ-liver",
    title: "LIVER",
    shortLabel: "Liver",
    side: "right",
    bx: 348,
    by: 214,
    ax: 186,
    ay: 214,
    elbowX: 288,
  },
  {
    id: "organ-gi",
    title: "GI TRACT",
    shortLabel: "GI Tract",
    side: "right",
    bx: 348,
    by: 320,
    ax: 204,
    ay: 296,
    elbowX: 288,
  },
];

function organIconPaths(organId, stroke) {
  switch (organId) {
    case "organ-brain":
      return `
        <path d="M-11,2 C-14,-6 -8,-12 0,-11 C8,-12 14,-6 11,2 C13,8 7,12 1,10 L-1,10 C-7,12 -13,8 -11,2 Z" fill="none" stroke="${stroke}" stroke-width="1.8" stroke-linejoin="round"/>
        <path d="M0,-10 L0,10 M-7,-4 C-4,-2 -4,3 -7,5 M7,-4 C4,-2 4,3 7,5" fill="none" stroke="${stroke}" stroke-width="1.4" stroke-linecap="round"/>
      `;
    case "organ-lungs":
      return `
        <path d="M0,-11 L0,-3 M0,-3 L-5,2 M0,-3 L5,2" fill="none" stroke="${stroke}" stroke-width="1.6" stroke-linecap="round"/>
        <path d="M-2,-2 C-9,-2 -13,5 -12,11 C-11,13 -4,12 -2,9 Z" fill="none" stroke="${stroke}" stroke-width="1.7" stroke-linejoin="round"/>
        <path d="M2,-2 C9,-2 13,5 12,11 C11,13 4,12 2,9 Z" fill="none" stroke="${stroke}" stroke-width="1.7" stroke-linejoin="round"/>
      `;
    case "organ-heart":
      return `
        <path d="M0,11 C-8,5 -12,-1 -10,-6 C-8,-10 -3,-10 0,-6 C3,-10 8,-10 10,-6 C12,-1 8,5 0,11 Z" fill="none" stroke="${stroke}" stroke-width="1.8" stroke-linejoin="round"/>
        <path d="M-4,-9 L-4,-13 M2,-8 L5,-13" fill="none" stroke="${stroke}" stroke-width="1.5" stroke-linecap="round"/>
      `;
    case "organ-liver":
      return `
        <path d="M-12,-4 C-4,-9 9,-9 12,-2 C12,4 4,7 -3,8 C-9,9 -13,3 -12,-4 Z" fill="none" stroke="${stroke}" stroke-width="1.8" stroke-linejoin="round"/>
        <path d="M-1,-7 C-1,-1 -2,4 -3,8" fill="none" stroke="${stroke}" stroke-width="1.4" stroke-linecap="round"/>
      `;
    case "organ-kidney":
      return `
        <path d="M-4,-9 C-10,-9 -12,-2 -10,5 C-9,10 -4,11 -2,7 C-1,4 -4,2 -3,0 C-2,-2 -1,-5 -4,-9 Z" fill="none" stroke="${stroke}" stroke-width="1.7"/>
        <path d="M4,-9 C10,-9 12,-2 10,5 C9,10 4,11 2,7 C1,4 4,2 3,0 C2,-2 1,-5 4,-9 Z" fill="none" stroke="${stroke}" stroke-width="1.7"/>
      `;
    case "organ-gi":
    default:
      return `
        <path d="M-8,-10 L-8,-3 C-8,1 8,0 8,4 C8,8 -8,7 -8,10 M-5,10 L6,10" fill="none" stroke="${stroke}" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"/>
        <rect x="-10" y="-6" width="20" height="15" rx="6" fill="none" stroke="${stroke}" stroke-width="1.3" stroke-dasharray="2.5 2"/>
      `;
  }
}

export function renderHumanBodySvg(organsMap, selectedOrganId) {
  const getOrgan = (id) =>
    organsMap?.[id] || { organ_id: id, score: 0, alert_level: "low", label: id };

  const styleOf = (id) => ALERT_STYLE[getOrgan(id).alert_level] || ALERT_STYLE.low;

  const brain = styleOf("organ-brain");
  const lungs = styleOf("organ-lungs");
  const heart = styleOf("organ-heart");
  const liver = styleOf("organ-liver");
  const kidney = styleOf("organ-kidney");
  const gi = styleOf("organ-gi");

  const calloutsSvg = ORGAN_CALLOUTS.map((c) => {
    const org = getOrgan(c.id);
    const st = ALERT_STYLE[org.alert_level] || ALERT_STYLE.low;
    const isSel = selectedOrganId === c.id;
    const scoreStr = Number(org.score || 0).toFixed(2);
    const ringStroke = isSel ? "#0f172a" : st.stroke;
    const ringWidth = isSel ? "3" : "2";
    const edgeX = c.side === "left" ? c.bx + 26 : c.bx - 26;

    return `
      <g class="organ-callout-group ${isSel ? "is-selected" : ""}"
         data-organ-id="${c.id}"
         role="button"
         tabindex="0"
         aria-pressed="${isSel ? "true" : "false"}"
         aria-label="${c.shortLabel}: score ${scoreStr}, ${st.label} risk">
        <polyline
          points="${edgeX},${c.by} ${c.elbowX},${c.by} ${c.ax},${c.ay}"
          fill="none"
          stroke="${isSel ? "#0f172a" : "#64748b"}"
          stroke-width="${isSel ? "2" : "1.35"}"
          stroke-linecap="round"
          stroke-linejoin="round"
        />
        <circle cx="${c.ax}" cy="${c.ay}" r="3.4" fill="${st.stroke}" stroke="#ffffff" stroke-width="1.2"/>
        <circle cx="${c.bx}" cy="${c.by}" r="25" fill="${st.badgeBg}" stroke="${ringStroke}" stroke-width="${ringWidth}"/>
        <g transform="translate(${c.bx}, ${c.by - 2})">
          ${organIconPaths(c.id, st.stroke)}
        </g>
        <text x="${c.bx}" y="${c.by + 37}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#1e293b" letter-spacing="0.05em">${c.title}</text>
        <rect x="${c.bx - 19}" y="${c.by + 41}" width="38" height="15" rx="7.5" fill="${st.fill}" stroke="${st.stroke}" stroke-width="1"/>
        <text x="${c.bx}" y="${c.by + 51.5}" text-anchor="middle" font-size="9.5" font-weight="700" fill="${st.badgeText}">${scoreStr}</text>
      </g>
    `;
  }).join("");

  return `
    <svg class="human-body-svg" viewBox="0 0 400 415" role="img" aria-label="Interactive human organ hazard diagram">
      <defs>
        <linearGradient id="bodySkin" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stop-color="#f7dfd0"/>
          <stop offset="100%" stop-color="#f0cbbb"/>
        </linearGradient>
      </defs>

      <!-- Clean anatomical human torso and head silhouette -->
      <g class="body-silhouette">
        <!-- Head & Neck -->
        <path d="M174,48 C172,24 185,12 200,12 C215,12 228,24 226,48 C225,65 216,78 212,84 L212,98 C228,104 256,112 268,128 C278,142 280,192 276,246 L262,246 L260,162 L252,162 L252,256 C252,292 248,334 244,368 L210,368 L205,305 L195,305 L190,368 L156,368 C152,334 148,292 148,256 L148,162 L140,162 L138,246 L124,246 C120,192 122,142 132,128 C144,112 172,104 188,98 L188,84 C184,78 175,65 174,48 Z"
              fill="url(#bodySkin)" stroke="#dba895" stroke-width="1.5" stroke-linejoin="round"/>
        <!-- Trachea hint -->
        <path d="M200,88 L200,132" stroke="#d89e8c" stroke-width="4" stroke-linecap="round" opacity="0.7"/>
      </g>

      <!-- Organ: Brain -->
      <g class="organ-shape ${selectedOrganId === "organ-brain" ? "is-selected" : ""}" data-organ-id="organ-brain">
        <path d="M180,44 C178,29 188,20 200,20 C212,20 222,29 220,44 C220,53 211,57 201,55 C191,57 180,53 180,44 Z"
              fill="${brain.fill}" stroke="${brain.stroke}" stroke-width="2"/>
        <path d="M200,21 L200,54 M186,34 C191,36 191,43 187,46 M214,34 C209,36 209,43 213,46"
              fill="none" stroke="${brain.stroke}" stroke-width="1.2" opacity="0.8"/>
      </g>

      <!-- Organ: Lungs -->
      <g class="organ-shape ${selectedOrganId === "organ-lungs" ? "is-selected" : ""}" data-organ-id="organ-lungs">
        <path d="M196,125 C177,125 162,146 163,174 C164,185 180,185 194,177 Z"
              fill="${lungs.fill}" stroke="${lungs.stroke}" stroke-width="2" stroke-linejoin="round"/>
        <path d="M204,125 C223,125 238,146 237,174 C236,185 220,185 206,177 Z"
              fill="${lungs.fill}" stroke="${lungs.stroke}" stroke-width="2" stroke-linejoin="round"/>
      </g>

      <!-- Organ: Heart -->
      <g class="organ-shape ${selectedOrganId === "organ-heart" ? "is-selected" : ""}" data-organ-id="organ-heart">
        <path d="M204,176 C194,170 190,160 195,153 C199,149 203,152 205,156 C208,151 214,151 217,156 C220,163 214,172 204,176 Z"
              fill="${heart.fill}" stroke="${heart.stroke}" stroke-width="2" stroke-linejoin="round"/>
      </g>

      <!-- Organ: Liver -->
      <g class="organ-shape ${selectedOrganId === "organ-liver" ? "is-selected" : ""}" data-organ-id="organ-liver">
        <path d="M167,196 C178,187 206,188 214,199 C211,208 193,213 182,218 C170,222 164,210 167,196 Z"
              fill="${liver.fill}" stroke="${liver.stroke}" stroke-width="2" stroke-linejoin="round"/>
      </g>

      <!-- Organ: Kidneys -->
      <g class="organ-shape ${selectedOrganId === "organ-kidney" ? "is-selected" : ""}" data-organ-id="organ-kidney">
        <path d="M174,230 C166,230 164,242 168,251 C172,257 179,255 179,248 C179,243 175,242 177,238 C179,234 178,230 174,230 Z"
              fill="${kidney.fill}" stroke="${kidney.stroke}" stroke-width="1.9"/>
        <path d="M226,230 C234,230 236,242 232,251 C228,257 221,255 221,248 C221,243 225,242 223,238 C221,234 222,230 226,230 Z"
              fill="${kidney.fill}" stroke="${kidney.stroke}" stroke-width="1.9"/>
      </g>

      <!-- Organ: GI Tract (Stomach + Intestines) -->
      <g class="organ-shape ${selectedOrganId === "organ-gi" ? "is-selected" : ""}" data-organ-id="organ-gi">
        <path d="M204,205 C220,204 229,218 220,231 C212,240 198,236 196,226 C195,219 204,217 204,205 Z"
              fill="${gi.fill}" stroke="${gi.stroke}" stroke-width="1.8" stroke-linejoin="round"/>
        <rect x="171" y="258" width="58" height="62" rx="14"
              fill="${gi.fill}" stroke="${gi.stroke}" stroke-width="2"/>
        <path d="M180,273 C188,266 212,266 220,273 C222,282 178,282 180,291 C182,300 218,300 220,309"
              fill="none" stroke="${gi.stroke}" stroke-width="1.6" stroke-linecap="round"/>
      </g>

      <!-- Callout badges & leader lines -->
      ${calloutsSvg}
    </svg>
  `;
}
