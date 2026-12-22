import "./styles.css";
import { alertStyle, renderHumanBodySvg } from "./bodyMap.js";
import { getPdbAssets } from "./pdbCatalog.js";

const DEFAULT_PRESET_KEY = "CYP3A4 Mixture Conflict (Ketoconazole + Midazolam)";

const FLASK_FALLBACK_SVG = `
  <svg class="flask-placeholder" viewBox="0 0 84 96" width="84" height="96" aria-hidden="true">
    <path d="M31 10h22v6h-4v19l19 38c3 6-1 13-8 13H24c-7 0-11-7-8-13l19-38V16h-4z"
          fill="#eff6ff" stroke="#1e293b" stroke-width="2.6" stroke-linejoin="round"/>
    <path d="M23 56h38l7 15c2 4-1 9-6 9H22c-5 0-8-5-6-9z" fill="#38bdf8" opacity="0.85"/>
    <circle cx="37" cy="67" r="2.5" fill="#e0f2fe"/>
    <circle cx="48" cy="72" r="1.8" fill="#e0f2fe"/>
    <circle cx="43" cy="61" r="1.5" fill="#e0f2fe"/>
  </svg>
`;

const state = {
  worker: null,
  pending: new Map(),
  nextMsgId: 1,
  meta: null,
  inputs: [],
  options: {
    use_adme_gates: true,
    use_qsar: true,
    simulate_metabolites: true,
    simulate_phase2: true,
    physiological_state: "healthy_basal",
  },
  evaluation: null,
  svgs: {},
  qsarPanels: {},
  selectedCompoundIdx: 0,
  selectedOrganId: "organ-liver",
  loadedIfyInfo: null,
};

function escapeHtml(text) {
  return String(text ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#39;");
}

function callWorker(type, payload = {}) {
  return new Promise((resolve, reject) => {
    const id = state.nextMsgId++;
    state.pending.set(id, { resolve, reject });
    state.worker.postMessage({ id, type, payload });
  });
}

function parseCompoundLines(rawText) {
  const rows = [];
  for (const line of rawText.split(/\r?\n/)) {
    const trimmed = line.trim();
    if (!trimmed || trimmed.startsWith("#")) continue;
    if (trimmed.toLowerCase().startsWith("name,smiles") || trimmed.toLowerCase().startsWith("smiles,")) {
      continue;
    }
    let parts = [];
    if (trimmed.includes("\t")) parts = trimmed.split("\t").map((s) => s.trim());
    else if (trimmed.includes(",")) parts = trimmed.split(",").map((s) => s.trim());
    else parts = [trimmed];

    if (parts.length === 1) {
      rows.push({ name: `Compound ${rows.length + 1}`, smiles: parts[0], dose_mg: "", route: "oral" });
    } else if (parts.length >= 2) {
      const maybeDose = parts[2] !== undefined && parts[2] !== "" && !Number.isNaN(Number(parts[2])) ? parts[2] : "";
      const maybeRoute = parts[3] && ["oral", "iv"].includes(parts[3].toLowerCase()) ? parts[3].toLowerCase() : "oral";
      rows.push({ name: parts[0] || `Compound ${rows.length + 1}`, smiles: parts[1], dose_mg: maybeDose, route: maybeRoute });
    }
  }
  return rows;
}

function normalizedInputsPayload() {
  return state.inputs
    .filter((row) => String(row.smiles || "").trim().length > 0)
    .map((row, idx) => ({
      name: String(row.name || `Compound ${idx + 1}`).trim(),
      smiles: String(row.smiles).trim(),
      dose_mg: row.dose_mg !== "" && row.dose_mg !== null && row.dose_mg !== undefined ? Number(row.dose_mg) : null,
      route: row.route || "oral",
    }));
}

function downloadTextFile(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function safeSlug(raw) {
  return String(raw || "admetify")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "_")
    .replace(/^_+|_+$/g, "")
    .slice(0, 48) || "admetify_session";
}

function renderCompoundRows() {
  const container = document.getElementById("compound-rows");
  if (!state.inputs.length) {
    state.inputs.push({ name: "Compound 1", smiles: "", dose_mg: "", route: "oral" });
  }
  container.innerHTML = state.inputs
    .map(
      (row, idx) => `
      <div class="compound-row" data-row-idx="${idx}">
        <input id="cmpd-name-${idx}" name="cmpd-name-${idx}" class="input-name" type="text" placeholder="Name" aria-label="Compound ${idx + 1} name" value="${escapeHtml(row.name)}" />
        <input id="cmpd-dose-${idx}" name="cmpd-dose-${idx}" class="input-dose" type="number" min="0.01" step="any" placeholder="Dose mg" aria-label="Compound ${idx + 1} dose in mg" value="${escapeHtml(row.dose_mg)}" />
        <select id="cmpd-route-${idx}" name="cmpd-route-${idx}" class="input-route" aria-label="Compound ${idx + 1} administration route">
          <option value="oral" ${row.route === "oral" ? "selected" : ""}>oral</option>
          <option value="iv" ${row.route === "iv" ? "selected" : ""}>iv</option>
        </select>
        <button type="button" class="btn-remove-row" aria-label="Remove compound ${idx + 1}" ${state.inputs.length <= 1 ? "disabled" : ""}>&times;</button>
        <input id="cmpd-smiles-${idx}" name="cmpd-smiles-${idx}" class="input-smiles" type="text" placeholder="SMILES string" aria-label="Compound ${idx + 1} SMILES" value="${escapeHtml(row.smiles)}" />
      </div>
    `
    )
    .join("");

  container.querySelectorAll(".compound-row").forEach((el) => {
    const idx = Number(el.dataset.rowIdx);
    el.querySelector(".input-name").addEventListener("input", (e) => {
      state.inputs[idx].name = e.target.value;
    });
    el.querySelector(".input-smiles").addEventListener("input", (e) => {
      state.inputs[idx].smiles = e.target.value;
      state.loadedIfyInfo = null;
    });
    el.querySelector(".input-dose").addEventListener("input", (e) => {
      state.inputs[idx].dose_mg = e.target.value;
      state.loadedIfyInfo = null;
    });
    el.querySelector(".input-route").addEventListener("change", (e) => {
      state.inputs[idx].route = e.target.value;
      state.loadedIfyInfo = null;
    });
    el.querySelector(".btn-remove-row").addEventListener("click", () => {
      if (state.inputs.length > 1) {
        state.inputs.splice(idx, 1);
        state.selectedCompoundIdx = 0;
        renderCompoundRows();
      }
    });
  });
}

function renderCompoundPropertiesAndDescriptors() {
  const ev = state.evaluation;
  const tabsEl = document.getElementById("compound-tabs");
  const structEl = document.getElementById("structure-box");
  const domainPill = document.getElementById("compound-domain-pill");
  const descGrid = document.getElementById("descriptor-grid");

  if (!ev) {
    structEl.innerHTML = FLASK_FALLBACK_SVG;
    descGrid.innerHTML = "";
    return;
  }

  const allShown = [...ev.compounds, ...ev.out_of_domain_compounds];
  if (state.selectedCompoundIdx >= allShown.length) state.selectedCompoundIdx = 0;

  if (allShown.length > 1) {
    tabsEl.innerHTML = allShown
      .map(
        (c, i) => `
        <button type="button" class="compound-tab ${i === state.selectedCompoundIdx ? "is-active" : ""}" role="tab" aria-selected="${i === state.selectedCompoundIdx}" data-cidx="${i}">
          ${escapeHtml(c.name)}
        </button>
      `
      )
      .join("");
    tabsEl.querySelectorAll(".compound-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.selectedCompoundIdx = Number(btn.dataset.cidx);
        renderCompoundPropertiesAndDescriptors();
        renderLayerBSystemicToxicity();
        renderLayerCAdme();
        renderAdmeProfile();
        renderTopPdbTargets();
        renderViewMore();
      });
    });
  } else {
    tabsEl.innerHTML = "";
  }

  const active = allShown[state.selectedCompoundIdx];
  if (!active) {
    structEl.innerHTML = FLASK_FALLBACK_SVG;
    document.getElementById("prop-name").textContent = "No valid molecule";
    document.getElementById("prop-smiles").textContent = "—";
    document.getElementById("prop-dosing").textContent = "—";
    domainPill.className = "badge badge-critical";
    domainPill.textContent = "Invalid Input";
    descGrid.innerHTML = "";
    return;
  }

  const svgMarkup = state.svgs[active.canonical_smiles];
  structEl.innerHTML = svgMarkup || FLASK_FALLBACK_SVG;

  document.getElementById("prop-name").textContent = active.name;
  const smiEl = document.getElementById("prop-smiles");
  smiEl.textContent = active.canonical_smiles;
  smiEl.title = active.canonical_smiles;

  const iv = active.ivive_exposure;
  document.getElementById("prop-dosing").textContent =
    iv && iv.dose_mg !== null
      ? `${iv.dose_mg} mg · ${String(iv.route || "oral").toUpperCase()} (Cmax,u=${iv.systemic_cmax_unbound_uM ?? "—"} µM)`
      : "Hazard-only (1.0× exposure)";

  const inDom = active.applicability_domain?.in_domain;
  domainPill.className = `badge ${inDom ? "badge-low" : "badge-critical"}`;
  domainPill.textContent = inDom ? "In Domain" : "Out of Domain";

  const d = active.descriptors || {};
  const lipViol = active.lipinski_violations ?? 0;
  const stereo = active.stereochemistry || {};
  const tiles = [
    { k: "Lipinski Violations", v: `${lipViol} / 4`, warn: lipViol > 1 },
    { k: "MW (Da)", v: Number(d.mw ?? 0).toFixed(1), warn: d.mw > 500 },
    { k: "cLogP", v: Number(d.logp ?? 0).toFixed(2), warn: d.logp > 5 },
    { k: "TPSA (Å²)", v: Number(d.tpsa ?? 0).toFixed(1), warn: d.tpsa > 140 },
    { k: "HBD / HBA", v: `${d.hbd ?? 0} / ${d.hba ?? 0}`, warn: d.hbd > 5 || d.hba > 10 },
    { k: "Rot. Bonds", v: `${d.rotatable_bonds ?? 0}`, warn: d.rotatable_bonds > 10 },
    { k: "QED", v: Number(d.qed ?? 0).toFixed(3), warn: false },
    { k: "Fsp³", v: Number(d.fraction_csp3 ?? 0).toFixed(3), warn: false },
    {
      k: "Chiral Centers",
      v: `${stereo.chiral_centers_total ?? d.chiral_centers ?? 0}${
        stereo.has_unassigned_stereocenters ? ` (${stereo.unassigned_centers} unspec.)` : ""
      }`,
      warn: Boolean(stereo.has_unassigned_stereocenters),
    },
    { k: "Heavy Atoms", v: `${d.heavy_atoms ?? 0}`, warn: false },
  ];

  descGrid.innerHTML = tiles
    .map(
      (t) => `
      <div class="desc-tile ${t.warn ? "is-warn" : ""}">
        <span class="desc-k">${t.k}</span>
        <span class="desc-v">${t.v}</span>
      </div>
    `
    )
    .join("");
}

function renderOverviewHeaderAndWarnings() {
  const ev = state.evaluation;
  const badge = document.getElementById("overall-alert-badge");
  const ifyPill = document.getElementById("ify-manifest-pill");
  const warnEl = document.getElementById("warnings-banner");
  const kpisEl = document.getElementById("summary-kpis");

  const level = ev.summary.overall_alert_level || "low";
  const epistemic = ev.summary.epistemic_status || "moderate_panel_signal";
  const panelCount = Number(ev.summary.panel_target_count || 15);
  const broadAlerts = Number(ev.summary.broad_toxicity_alert_count || 0);
  if (epistemic === "no_panel_signal_unverified") {
    badge.className = "badge badge-low";
    badge.textContent = `NO PANEL SIGNAL (${panelCount} targets)`;
  } else if (broadAlerts > 0 && Number(ev.summary.max_organ_score) < 0.5) {
    badge.className = "badge badge-critical";
    badge.textContent = `SYSTEMIC / GENOTOX ALERT (${broadAlerts})`;
  } else {
    badge.className = `badge badge-${level}`;
    badge.textContent = `${level.toUpperCase()} (${Number(ev.summary.max_organ_score).toFixed(2)})`;
  }

  if (state.loadedIfyInfo) {
    ifyPill.hidden = false;
    ifyPill.className = `badge ${state.loadedIfyInfo.manifest_matches ? "badge-low" : "badge-moderate"}`;
    ifyPill.textContent = state.loadedIfyInfo.manifest_matches
      ? `.ify SHA Verified (${state.loadedIfyInfo.runtime})`
      : `.ify SHA Differs (${state.loadedIfyInfo.runtime})`;
  } else {
    ifyPill.hidden = true;
  }

  const pic50Count = Number(ev.pic50_models_loaded || 0);
  const layerBCount = Number(ev.layer_b_endpoints_loaded || 0);
  const layerCCount = Number(ev.layer_c_endpoints_loaded || 0);
  document.getElementById("overview-subtitle").textContent =
    `${ev.physiological_state.label} · ${ev.qsar_models_loaded} QSAR + ${pic50Count} pIC50 + ${layerBCount} Layer-B${layerCCount ? ` + ${layerCCount} Layer-C ADME` : ""}`;

  const warnings = [
    ...(ev.invalid_inputs || []).map((x) => `Invalid SMILES for ${x.name}: ${x.error}`),
    ...(ev.applicability_domain_warnings || []),
    ...(ev.model_ad_warnings || []),
    ...(ev.stereochemistry_warnings || []),
  ];
  if (epistemic === "no_panel_signal_unverified" && ev.in_domain_count > 0) {
    warnings.push(
      `No target-interaction, bioactivation, or Layer B alert triggered across the ${panelCount}-target Bowes panel. Absence of signal does NOT guarantee global safety for untested targets (e.g., GlyR, GABA-A, tubulin, mitochondrial Complex I).`
    );
  }
  if (warnings.length > 0) {
    warnEl.hidden = false;
    warnEl.innerHTML = `<ul>${warnings.map((w) => `<li>${escapeHtml(w)}</li>`).join("")}</ul>`;
  } else {
    warnEl.hidden = true;
    warnEl.innerHTML = "";
  }

  const kpis = [
    {
      label: "Top Perturbed Organ",
      value: Number(ev.summary.max_organ_score) > 0 ? ev.summary.highest_risk_organ_label : "None in panel",
    },
    { label: "Target / Enzyme Hits", value: `${ev.compound_hits.length} (${ev.summary.metabolite_activation_hit_count} met.)` },
    {
      label: "Layer B / Bioactivation",
      value: `${broadAlerts} systemic · ${ev.summary.bioactivation_alert_count + ev.summary.metabolite_bioactivation_count} reactive`,
    },
    { label: "Mixture DDI Signals", value: `${ev.mixture_interactions.length}` },
  ];
  kpisEl.innerHTML = kpis
    .map(
      (k) => `
      <div class="kpi-box">
        <span class="kpi-label">${escapeHtml(k.label)}</span>
        <span class="kpi-value">${escapeHtml(k.value)}</span>
      </div>
    `
    )
    .join("");
}

function renderOrganBarChart() {
  const ev = state.evaluation;
  const chartEl = document.getElementById("organ-bar-chart");
  const organs = Object.values(ev.organs).sort((a, b) => b.score - a.score);

  chartEl.innerHTML = organs
    .map((org) => {
      const st = alertStyle(org.alert_level, org.score);
      const pct = Math.round(Math.min(1, Math.max(0, org.score)) * 100);
      const isSel = org.organ_id === state.selectedOrganId;
      return `
        <button type="button" class="organ-bar-row ${isSel ? "is-selected" : ""}" data-organ-id="${org.organ_id}">
          <span class="organ-bar-label">${escapeHtml(org.label)}</span>
          <span class="bar-track" aria-hidden="true">
            <span class="bar-fill" style="width:${pct}%;background:${st.bar}"></span>
          </span>
          <span class="organ-bar-score">${Number(org.score).toFixed(2)}</span>
          <span class="badge badge-${st.tier}">${st.label}</span>
        </button>
      `;
    })
    .join("");

  chartEl.querySelectorAll(".organ-bar-row").forEach((btn) => {
    btn.addEventListener("click", () => selectOrgan(btn.dataset.organId));
  });
}

function renderLayerBSystemicToxicity() {
  const ev = state.evaluation;
  const el = document.getElementById("layer-b-panel");
  if (!el) return;
  const active = ev.compounds[state.selectedCompoundIdx] || ev.compounds[0];
  if (!active || !active.broad_toxicity) {
    el.innerHTML = `<p class="muted-note">No in-domain compound available for Layer B screening.</p>`;
    return;
  }
  const bt = active.broad_toxicity;
  const tiles = [];

  if (bt.ames) {
    const a = bt.ames;
    const cls = a.positive ? "is-flagged" : a.probability >= 0.45 ? "is-caution" : "";
    const statusLabel = a.positive ? "MUTAGEN" : a.in_model_domain ? "NEGATIVE" : "OOD";
    const ciStr = Array.isArray(a.prob_interval_90)
      ? ` <span class="muted-note" style="font-weight:400">[${Number(a.prob_interval_90[0]).toFixed(2)}–${Number(a.prob_interval_90[1]).toFixed(2)}]</span>`
      : "";
    tiles.push(`
      <div class="layer-b-tile ${cls}">
        <div class="layer-b-head">
          <span>Ames Mutagenicity</span>
          <span class="badge ${a.positive ? "badge-critical" : "badge-low"}">${statusLabel}</span>
        </div>
        <div class="layer-b-val">p = ${Number(a.probability).toFixed(2)}${ciStr}</div>
        <div class="layer-b-sub">
          Thr ${Number(a.threshold).toFixed(2)} · 90% CI · AD: ${escapeHtml(a.ad_confidence_tier)} (sim=${Number(a.max_train_tanimoto).toFixed(2)})
        </div>
      </div>
    `);
  }

  if (bt.ld50) {
    const l = bt.ld50;
    const cls = l.acute_toxic_flag ? "is-flagged" : l.ghs_class === 4 ? "is-caution" : "";
    const statusLabel = `GHS-${l.ghs_class}`;
    const piStr = Array.isArray(l.ld50_interval_90_mg_kg)
      ? `90% PI: ${Math.round(Number(l.ld50_interval_90_mg_kg[0])).toLocaleString()}–${Math.round(Number(l.ld50_interval_90_mg_kg[1])).toLocaleString()} mg/kg · `
      : "";
    tiles.push(`
      <div class="layer-b-tile ${cls}">
        <div class="layer-b-head">
          <span>Acute Oral LD50</span>
          <span class="badge ${l.acute_toxic_flag ? "badge-critical" : l.ghs_class === 4 ? "badge-moderate" : "badge-low"}">${statusLabel}</span>
        </div>
        <div class="layer-b-val">~${Math.round(Number(l.ld50_mg_kg)).toLocaleString()} mg/kg</div>
        <div class="layer-b-sub">
          ${piStr}AD: ${escapeHtml(l.ad_confidence_tier)} (sim=${Number(l.max_train_tanimoto).toFixed(2)}) · caution on unique alkaloids
        </div>
      </div>
    `);
  }

  if (bt.clintox) {
    const c = bt.clintox;
    const cls = c.positive ? "is-flagged" : c.probability >= 0.3 ? "is-caution" : "";
    const statusLabel = c.positive ? "ALERT" : c.in_model_domain ? "NO FLAG" : "OOD";
    const ciStr = Array.isArray(c.prob_interval_90)
      ? ` <span class="muted-note" style="font-weight:400">[${Number(c.prob_interval_90[0]).toFixed(2)}–${Number(c.prob_interval_90[1]).toFixed(2)}]</span>`
      : "";
    tiles.push(`
      <div class="layer-b-tile ${cls}">
        <div class="layer-b-head">
          <span>FDA ClinTox</span>
          <span class="badge ${c.positive ? "badge-critical" : "badge-low"}">${statusLabel}</span>
        </div>
        <div class="layer-b-val">p = ${Number(c.probability).toFixed(2)}${ciStr}</div>
        <div class="layer-b-sub">
          Thr ${Number(c.threshold).toFixed(2)} · AD: ${escapeHtml(c.ad_confidence_tier)} (sim=${Number(c.max_train_tanimoto).toFixed(2)}) · low prevalence (100/1,344, MCC=0.27); triage flag only
        </div>
      </div>
    `);
  }

  el.innerHTML = tiles.length
    ? tiles.join("")
    : `<p class="muted-note">Layer B models not loaded in this bundle.</p>`;
}

function renderLayerCAdme() {
  const ev = state.evaluation;
  const el = document.getElementById("layer-c-panel");
  if (!el) return;
  const active = ev.compounds[state.selectedCompoundIdx] || ev.compounds[0];
  const adme = active?.adme_properties || {};
  const tiles = [];

  const adBadgeClass = (tier) =>
    tier === "high_confidence" ? "badge-low" : tier === "borderline_extrapolation" ? "badge-moderate" : "badge-critical";

  if (adme.solubility_aqsoldb) {
    const s = adme.solubility_aqsoldb;
    tiles.push(`
      <div class="layer-b-tile">
        <div class="layer-b-head">
          <span>Solubility (AqSolDB)</span>
          <span class="badge ${s.category === "poor" ? "badge-moderate" : "badge-low"}">${escapeHtml(s.category)}</span>
        </div>
        <div class="layer-b-val">${Number(s.log_s).toFixed(2)} logS</div>
        <div class="layer-b-sub">
          90% PI [${Number(s.interval_90[0]).toFixed(2)}, ${Number(s.interval_90[1]).toFixed(2)}] · ${escapeHtml(s.model_type)}<br/>
          <span class="badge ${adBadgeClass(s.ad_confidence_tier)}">${escapeHtml(s.ad_confidence_tier)}</span> sim=${Number(s.max_train_tanimoto).toFixed(2)}
        </div>
      </div>
    `);
  }
  if (adme.caco2_wang) {
    const c = adme.caco2_wang;
    tiles.push(`
      <div class="layer-b-tile">
        <div class="layer-b-head">
          <span>Caco-2 Perm.</span>
          <span class="badge ${c.category === "low" ? "badge-moderate" : "badge-low"}">${escapeHtml(c.category)}</span>
        </div>
        <div class="layer-b-val">${Number(c.log_papp).toFixed(2)} logPapp</div>
        <div class="layer-b-sub">
          90% PI [${Number(c.interval_90[0]).toFixed(2)}, ${Number(c.interval_90[1]).toFixed(2)}] · ${escapeHtml(c.model_type)}<br/>
          <span class="badge ${adBadgeClass(c.ad_confidence_tier)}">${escapeHtml(c.ad_confidence_tier)}</span> sim=${Number(c.max_train_tanimoto).toFixed(2)}
        </div>
      </div>
    `);
  }
  if (adme.ppbr_az) {
    const p = adme.ppbr_az;
    tiles.push(`
      <div class="layer-b-tile">
        <div class="layer-b-head">
          <span>PPB (Human)</span>
          <span class="badge ${p.category === "very_high" ? "badge-moderate" : "badge-low"}">${escapeHtml(p.category.replace("_", " "))}</span>
        </div>
        <div class="layer-b-val">${Number(p.ppbr_percent).toFixed(1)}%</div>
        <div class="layer-b-sub">
          90% PI [${Number(p.interval_90[0]).toFixed(1)}, ${Number(p.interval_90[1]).toFixed(1)}] · fu,p≈${Number(p.derived_fup).toFixed(3)}<br/>
          <span class="badge ${adBadgeClass(p.ad_confidence_tier)}">${escapeHtml(p.ad_confidence_tier)}</span> sim=${Number(p.max_train_tanimoto).toFixed(2)}
        </div>
      </div>
    `);
  }
  if (adme.clearance_hepatocyte_az) {
    const cl = adme.clearance_hepatocyte_az;
    tiles.push(`
      <div class="layer-b-tile">
        <div class="layer-b-head">
          <span>Hep. CLint</span>
          <span class="badge ${cl.category === "high" ? "badge-moderate" : "badge-low"}">${escapeHtml(cl.category)}</span>
        </div>
        <div class="layer-b-val">${Number(cl.clint_uL_min_1e6cells).toFixed(1)} µL/min</div>
        <div class="layer-b-sub">
          90% PI [${Number(cl.interval_90_clint[0]).toFixed(1)}, ${Number(cl.interval_90_clint[1]).toFixed(1)}] · ${escapeHtml(cl.model_type)}<br/>
          <span class="badge ${adBadgeClass(cl.ad_confidence_tier)}">${escapeHtml(cl.ad_confidence_tier)}</span> sim=${Number(cl.max_train_tanimoto).toFixed(2)}
        </div>
      </div>
    `);
  }

  el.innerHTML = tiles.length
    ? tiles.join("")
    : `<p class="muted-note">Layer C quantitative ADME models not loaded in this bundle.</p>`;
}

function renderAdmeProfile() {
  const ev = state.evaluation;
  const el = document.getElementById("adme-profile-bars");
  const active = ev.compounds[state.selectedCompoundIdx] || ev.compounds[0];
  if (!active) {
    el.innerHTML = `<p class="muted-note">No in-domain compound available for ADME gates.</p>`;
    return;
  }
  const af = active.admet.access_factors;
  const bars = [
    ["GI access", af.gi_access],
    ["Hepatic access", af.hepatic_access],
    ["Systemic access", af.systemic_access],
    ["BBB permeability", af.bbb_permeability],
    ["Renal access", af.renal_access],
  ];
  const iv = active.ivive_exposure;
  const pk = active.admet.pk_properties || {};
  el.innerHTML =
    bars
      .map(([label, val]) => {
        const pct = Math.round(val * 100);
        const barTone = val >= 0.75 ? "var(--primary)" : "var(--ink-secondary)";
        return `
          <div class="adme-bar-item">
            <div class="adme-bar-head"><span>${label}</span><span class="tabular-num">${Number(val).toFixed(2)}</span></div>
            <div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${barTone}"></div></div>
          </div>
        `;
      })
      .join("") +
    `
      <div class="ivive-summary-note">
        <strong>PK / IVIVE (${escapeHtml(active.name)}):</strong>
        F=${Number(pk.oral_bioavailability ?? 0).toFixed(2)},
        fu,p=${Number(pk.fraction_unbound_plasma ?? 0).toFixed(3)},
        Vdss=${Number(iv?.vdss_l ?? 0).toFixed(1)} L<br/>
        <span>${escapeHtml(iv?.notes || "")}</span>
      </div>
    `;
}

function renderHighlights() {
  const ev = state.evaluation;
  const el = document.getElementById("highlights-list");
  const items = [];

  for (const mix of ev.mixture_interactions.slice(0, 4)) {
    items.push(`
      <div class="highlight-chip is-ddi">
        <strong>Mixture ${escapeHtml(mix.enzyme)} (${escapeHtml(mix.type)})</strong><br/>
        ${escapeHtml(mix.rationale)}
      </div>
    `);
  }
  for (const cmpd of ev.compounds) {
    for (const alert of cmpd.bioactivation_alerts) {
      items.push(`
        <div class="highlight-chip is-alert">
          <strong>Bioactivation · ${escapeHtml(cmpd.name)}: ${escapeHtml(alert.name)}</strong><br/>
          ${escapeHtml(alert.reactive_metabolite)} (${escapeHtml(alert.primary_enzymes.join(", "))})
        </div>
      `);
    }
  }
  for (const hit of ev.compound_hits.slice(0, 5)) {
    const ciStr = Array.isArray(hit.prob_interval_90)
      ? ` [${Number(hit.prob_interval_90[0]).toFixed(2)}–${Number(hit.prob_interval_90[1]).toFixed(2)}]`
      : "";
    items.push(`
      <div class="highlight-chip">
        <strong>${escapeHtml(hit.compound)} → ${escapeHtml(hit.enzyme)} (${escapeHtml(hit.action)})</strong>
        · score=${Number(hit.affinity_score).toFixed(2)}${ciStr} [${escapeHtml(hit.ad_confidence_tier)}]
      </div>
    `);
  }

  el.innerHTML = items.length
    ? items.join("")
    : `<p class="muted-note">No enzyme, bioactivation, or mixture flags triggered above threshold.</p>`;
}

function renderViewMore() {
  const ev = state.evaluation;
  const container = document.getElementById("view-more-body");
  if (!ev) {
    container.innerHTML = "";
    return;
  }

  const active = ev.compounds[state.selectedCompoundIdx] || ev.compounds[0];
  const WEAK_MODEL_NOTES = {
    CYP2E1: { tag: "sparse", tip: "Low ChEMBL sample size (n=125 cls / 150 reg; AUC=0.77, rho=0.51)." },
    "5-HT2B": { tag: "caution", tip: "Moderate reliability (AUC=0.82, MCC=0.46, rho=0.50)." },
    CYP2C19: { tag: "caution", tip: "Lower discrimination/rank accuracy (AUC=0.81, MCC=0.47, rho=0.52)." },
    "MAO-A": { tag: "caution", tip: "Lower discrimination/rank accuracy (AUC=0.80, MCC=0.43, rho=0.53)." },
    BSEP: { tag: "weak pIC50", tip: "Strong classifier (AUC=0.94) but weak quantitative pIC50 ranking (rho=0.34)." },
    "COX-1": { tag: "weak pIC50", tip: "Strong classifier (AUC=0.91) but weak quantitative pIC50 ranking (rho=0.50)." },
  };
  let qsarSection = `<p class="muted-note">No in-domain compound selected for QSAR table.</p>`;
  if (active && state.qsarPanels[active.canonical_smiles]) {
    const panel = state.qsarPanels[active.canonical_smiles];
    const rows = Object.entries(panel)
      .sort((a, b) => b[1].probability - a[1].probability)
      .map(([sym, p]) => {
        const isHit = p.in_model_domain && p.probability >= p.threshold;
        const weak = WEAK_MODEL_NOTES[sym];
        const weakBadge = weak
          ? ` <span class="badge badge-moderate" title="${escapeHtml(weak.tip)}">${escapeHtml(weak.tag)}</span>`
          : "";
        const ciStr = Array.isArray(p.prob_interval_90)
          ? `[${Number(p.prob_interval_90[0]).toFixed(2)}–${Number(p.prob_interval_90[1]).toFixed(2)}]`
          : "—";
        return `
          <tr>
            <td><strong>${escapeHtml(sym)}</strong>${weakBadge}</td>
            <td>${escapeHtml(p.model_type)}</td>
            <td><strong>${Number(p.probability).toFixed(3)}</strong></td>
            <td class="tabular-num">${ciStr}</td>
            <td>${Number(p.threshold).toFixed(2)}</td>
            <td>${Number(p.max_train_tanimoto).toFixed(2)}</td>
            <td><span class="badge ${
              p.ad_confidence_tier === "high_confidence"
                ? "badge-low"
                : p.ad_confidence_tier === "borderline_extrapolation"
                ? "badge-moderate"
                : "badge-critical"
            }">${escapeHtml(p.ad_confidence_tier)}</span></td>
            <td>${isHit ? "HIT" : "—"}</td>
          </tr>
        `;
      })
      .join("");
    qsarSection = `
      <div>
        <h4>ChEMBL QSAR ${Object.keys(panel).length}-Target Panel (${escapeHtml(active.name)})</h4>
        <table class="qsar-table">
          <thead>
            <tr><th>Target</th><th>Model</th><th>Prob</th><th>90% CI</th><th>Thr</th><th>Max Sim</th><th>AD Tier</th><th>Call</th></tr>
          </thead>
          <tbody>${rows}</tbody>
        </table>
        <p class="muted-note" style="margin-top:6px">
          <strong>Not shown above:</strong> <code>UGT1A1</code> is rule-based only (sparse ChEMBL data, n=33). <code>MRP2</code> (ABCC2) has no binary classifier and uses continuous pIC50 regression only (&rho;=0.25, low rank reliability) plus efflux rules. See <code>MODEL_CARDS.md</code> for per-target metrics.
        </p>
      </div>
    `;
  }

  const metCards = ev.metabolites.length
    ? `<div class="metabolite-grid">${ev.metabolites
        .map(
          (m) => `
          <div class="met-card">
            <div class="met-svg">${state.svgs[m.canonical_smiles] || ""}</div>
            <strong>${escapeHtml(m.metabolite_name)}</strong><br/>
            <span>P=${Number(m.formation_probability).toFixed(2)} · ${escapeHtml(m.primary_enzymes.join(", "))}</span><br/>
            ${
              m.new_bioactivation_alert_ids.length
                ? `<span class="badge badge-critical" style="margin-top:4px">New alert: ${escapeHtml(m.new_bioactivation_alert_ids.join(", "))}</span>`
                : ""
            }
            ${
              m.novel_enzyme_activations.length
                ? `<div class="muted-note" style="margin-top:3px">Gained: ${escapeHtml(m.novel_enzyme_activations.join(", "))}</div>`
                : ""
            }
          </div>
        `
        )
        .join("")}</div>`
    : `<p class="muted-note">No Phase I metabolites generated above formation threshold (P &ge; 0.15).</p>`;

  const p2Summary = ev.compounds.length
    ? ev.compounds
        .map(
          (c) =>
            `<li><strong>${escapeHtml(c.name)}:</strong> ${
              c.phase2_conjugation.matched_rules.length
                ? `${escapeHtml(c.phase2_conjugation.matched_rules.join(", "))} (retention=${c.phase2_conjugation.retention_factor})`
                : "No Phase II conjugation motifs matched (retention=1.0)"
            }</li>`
        )
        .join("")
    : "";

  container.innerHTML = `
    ${qsarSection}
    <div>
      <h4>Predicted Phase I Metabolites (${ev.metabolites.length})</h4>
      ${metCards}
    </div>
    <div>
      <h4>Phase II Detoxification &amp; Retention</h4>
      <ul style="margin:4px 0 0;padding-left:18px;font-size:0.78rem">${p2Summary || "<li>—</li>"}</ul>
    </div>
    <div class="limitations-box">
      <strong>Honest Scope &amp; Web vs Python Local Limitations (v${escapeHtml(ev.engine_version || state.meta?.engine_version || "2.1.0")})</strong>
      <ul>
        <li><strong>Identical in Browser &amp; Python:</strong> ECFP4 2048-bit QSAR (33 calibrated classifiers + 34 quantitative pIC50 regressors across 35-target Bowes et al. safety panel), Layer B TDC models (Ames, LD50/GHS, ClinTox), 17 reactive SMARTS bioactivation alerts, 12 Phase I reaction rules, 6 Phase II pathways, IVIVE oral/IV dosing, physiological states, and <code>.ify</code> reproducibility.</li>
        <li><strong>Local Python CLI only:</strong> Chemprop <code>admet-ai</code> 41-endpoint TDC panel (falls back cleanly to Clark/Lipinski/Veber RDKit heuristics in browser, matching <code>--no-admet-ai</code>), RDKit C++ Brenk/PAINS/NIH <code>FilterCatalog</code>, and 3D <code>ETKDGv3+MMFF94</code> shape descriptors.</li>
        <li><strong>Explicit Scope &amp; Niche:</strong> ADMETify specializes in <em>zero-upload, auditable multi-organ mixture DDI, Phase I/II bioactivation, IVIVE exposure, and calibrated per-prediction uncertainty (90% CI / AD tier)</em>. It is designed as an open-source second opinion — not a replacement for full enterprise suites (ADMET Predictor / ADMETlab) on proprietary 3D/PBPK endpoints (e.g., full human Vdss/t½, hERG kinetics, GlyR/GABA-A/tubulin off-targets).</li>
        <li><strong>Upcoming P2:</strong> Receptor-specific 3D AutoDock Vina docking via PoliScreen handoff (available via the <em>Run with VINA</em> button below).</li>
      </ul>
    </div>
  `;
}

function renderBodyMapAndInspector() {
  const ev = state.evaluation;
  const mapEl = document.getElementById("body-map-container");
  const organs = ev?.organs || {};
  if (!state.selectedOrganId || !organs[state.selectedOrganId]) {
    state.selectedOrganId = ev?.summary?.highest_risk_organ || "organ-liver";
  }

  mapEl.innerHTML = renderHumanBodySvg(organs, state.selectedOrganId);
  mapEl.querySelectorAll("[data-organ-id]").forEach((el) => {
    const oid = el.getAttribute("data-organ-id");
    el.addEventListener("click", () => selectOrgan(oid));
    el.addEventListener("keydown", (e) => {
      if (e.key === "Enter") selectOrgan(oid);
      if (e.key === " ") e.preventDefault();
    });
    el.addEventListener("keyup", (e) => {
      if (e.key === " ") selectOrgan(oid);
    });
  });

  const organ = organs[state.selectedOrganId];
  const titleEl = document.getElementById("inspector-title");
  const badgeEl = document.getElementById("inspector-badge");
  const listEl = document.getElementById("inspector-list");

  if (!organ) {
    titleEl.textContent = "Select an organ";
    badgeEl.className = "badge badge-neutral";
    badgeEl.textContent = "0.00";
    listEl.innerHTML = `<p class="muted-note">Click any organ node in the diagram to inspect mechanism drivers.</p>`;
    return;
  }

  const st = alertStyle(organ.alert_level, organ.score);
  titleEl.textContent = `${organ.label} · ${organ.physiological_system}`;
  badgeEl.className = `badge badge-${st.tier}`;
  badgeEl.textContent = `${Number(organ.score).toFixed(2)} · ${st.label}`;

  if (!organ.contributions.length) {
    listEl.innerHTML = `<p class="muted-note">No mechanism contributions triggered for ${escapeHtml(organ.label)}.</p>`;
    return;
  }

  listEl.innerHTML = organ.contributions
    .map((c) => {
      const pic50Meta =
        c.predicted_ic50_uM !== undefined && c.fractional_occupancy !== undefined
          ? ` · IC50≈${Number(c.predicted_ic50_uM).toFixed(2)} µM, C_u=${Number(c.organ_unbound_uM).toFixed(3)} µM, θ=${Math.round(Number(c.fractional_occupancy) * 100)}%`
          : c.predicted_ic50_uM !== undefined
          ? ` · pred IC50≈${Number(c.predicted_ic50_uM).toFixed(2)} µM`
          : "";
      return `
      <div class="contrib-row">
        <div class="contrib-top">
          <span>${escapeHtml(c.enzyme)} · ${escapeHtml(c.mechanism)}</span>
          <span>+${Number(c.contribution).toFixed(3)}</span>
        </div>
        <div class="muted-note">
          ${escapeHtml(c.compounds.join(" + "))} · ${escapeHtml(c.rule)}
          (ADME=${Number(c.adme_factor).toFixed(2)}, IVIVE=${Number(c.ivive_scale).toFixed(2)}${pic50Meta})
        </div>
      </div>
    `;
    })
    .join("");
}

function selectOrgan(organId) {
  state.selectedOrganId = organId;
  if (state.evaluation) {
    renderOrganBarChart();
    renderBodyMapAndInspector();
  }
}

async function runEvaluation() {
  const inputs = normalizedInputsPayload();
  if (!inputs.length || !state.worker) return;
  const evalBtn = document.getElementById("evaluate-btn");
  evalBtn.disabled = true;
  evalBtn.textContent = "Analyzing…";
  try {
    const res = await callWorker("evaluate", {
      inputs,
      options: state.options,
    });
    state.evaluation = res.evaluation;
    state.svgs = res.svgs || {};
    state.qsarPanels = res.qsarPanels || {};
    state.selectedOrganId = state.evaluation.summary.highest_risk_organ || "organ-liver";
    state.selectedCompoundIdx = 0;
    renderAll();
  } catch (err) {
    alertBoxError(`Evaluation error: ${err.message}`);
  } finally {
    evalBtn.disabled = false;
    evalBtn.textContent = "Analyze in Browser";
  }
}

function alertBoxError(msg) {
  const warnEl = document.getElementById("warnings-banner");
  warnEl.hidden = false;
  warnEl.innerHTML = `<p style="margin:0"><strong>Error:</strong> ${escapeHtml(msg)}</p>`;
}

function renderTopPdbTargets() {
  const ev = state.evaluation;
  const listEl = document.getElementById("pdb-targets-list");
  const subEl = document.getElementById("pdb-panel-subtitle");
  if (!listEl) return;

  if (!ev) {
    listEl.innerHTML = `<p class="muted-note">Run an analysis to preview RCSB PDB structures for the top affected targets.</p>`;
    return;
  }

  // Merge active compound_hits + QSAR panel probabilities across the mixture so we always rank top 4-5 targets cleanly.
  const rankedBySym = new Map();

  for (const hit of ev.compound_hits || []) {
    const prev = rankedBySym.get(hit.enzyme);
    const score = Number(hit.affinity_score ?? 0);
    if (!prev || score > prev.score) {
      rankedBySym.set(hit.enzyme, {
        symbol: hit.enzyme,
        score,
        isHit: true,
        action: hit.action,
        compound: hit.compound,
        ic50_uM: hit.predicted_ic50_uM,
        adTier: hit.ad_confidence_tier || "high_confidence",
        maxSim: hit.max_train_tanimoto,
      });
    }
  }

  const active = ev.compounds[state.selectedCompoundIdx] || ev.compounds[0];
  const qsarPanel = active ? state.qsarPanels[active.canonical_smiles] : null;
  if (qsarPanel) {
    for (const [sym, p] of Object.entries(qsarPanel)) {
      if (!p.in_model_domain) continue;
      const prob = Number(p.probability ?? 0);
      const isHit = prob >= Number(p.threshold ?? 0.5);
      const prev = rankedBySym.get(sym);
      if (!prev) {
        rankedBySym.set(sym, {
          symbol: sym,
          score: prob,
          isHit,
          action: "inhibitor",
          compound: active.name,
          ic50_uM: undefined,
          adTier: p.ad_confidence_tier || "borderline_extrapolation",
          maxSim: p.max_train_tanimoto,
        });
      } else if (prev.maxSim == null && p.max_train_tanimoto != null) {
        prev.maxSim = p.max_train_tanimoto;
      }
    }
  }

  const topTargets = [...rankedBySym.values()]
    .filter((t) => t.isHit || t.score >= 0.35)
    .sort((a, b) => Number(b.isHit) - Number(a.isHit) || b.score - a.score)
    .slice(0, 4);

  if (!topTargets.length) {
    if (subEl) subEl.textContent = "No targets above screening threshold";
    listEl.innerHTML = `<p class="muted-note">No panel targets reached threshold (p &ge; 0.35) for this input.</p>`;
    return;
  }

  const hitCount = topTargets.filter((t) => t.isHit).length;
  if (subEl) {
    subEl.textContent = `${hitCount > 0 ? `${hitCount} active hit${hitCount > 1 ? "s" : ""}` : "Top ranked"} · RCSB PDB`;
  }

  listEl.innerHTML = topTargets
    .map((t) => {
      const pdb = getPdbAssets(t.symbol);
      const pct = Math.round(Math.min(1, Math.max(0, t.score)) * 100);
      const barColor = t.isHit ? (t.score >= 0.75 ? "#E56B38" : "#D98A2B") : "#5B8FB9";
      const resText = pdb?.res ? `${pdb.res.toFixed(1)} Å ${pdb.method}` : pdb?.method || "Structure";
      const ic50Text =
        t.ic50_uM !== undefined && t.ic50_uM !== null
          ? `IC50 ≈ ${Number(t.ic50_uM) < 10 ? Number(t.ic50_uM).toFixed(2) : Math.round(Number(t.ic50_uM))} µM`
          : t.maxSim !== undefined && t.maxSim !== null
          ? `Sim ${Number(t.maxSim).toFixed(2)}`
          : t.adTier;

      const thumbHtml = pdb?.primaryImg
        ? `<img class="pdb-thumb" src="${pdb.primaryImg}" data-fallback="${pdb.fallbackImg || ""}" alt="${escapeHtml(t.symbol)} 3D structure (${escapeHtml(pdb.pdbId)})" loading="lazy" decoding="async" />`
        : `<div class="pdb-thumb-fallback" aria-hidden="true"><span>${escapeHtml(t.symbol)}</span></div>`;

      return `
        <a class="pdb-card" href="${pdb?.externalUrl || "https://www.rcsb.org"}" target="_blank" rel="noopener noreferrer" title="${escapeHtml(pdb?.badgeText || "PDB")} · ${escapeHtml(resText)}">
          <div class="pdb-thumb-box">${thumbHtml}</div>
          <div class="pdb-meta">
            <div class="pdb-top-row">
              <span class="pdb-symbol">${escapeHtml(t.symbol)}</span>
              <span class="pdb-score-val tabular-num">${pct}%</span>
            </div>
            <div class="pdb-protein-name">${escapeHtml(pdb?.name || t.symbol)}</div>
            <div class="pdb-bar-track" aria-hidden="true">
              <span class="pdb-bar-fill" style="width:${pct}%;background:${barColor}"></span>
            </div>
            <div class="pdb-foot-row">
              <span class="pdb-id-tag">${escapeHtml(pdb?.badgeText || "PDB")}</span>
              <span class="pdb-ic50 tabular-num">${escapeHtml(ic50Text)}</span>
            </div>
          </div>
        </a>
      `;
    })
    .join("");

  // Attach graceful fallback from RCSB CDN -> PDBe EBI PNG -> clean monogram placeholder
  listEl.querySelectorAll("img.pdb-thumb").forEach((img) => {
    img.addEventListener("error", () => {
      const fb = img.dataset.fallback;
      if (fb && img.src !== fb) {
        img.dataset.fallback = "";
        img.src = fb;
      } else {
        const box = img.parentElement;
        if (box) {
          box.innerHTML = `<div class="pdb-thumb-fallback" aria-hidden="true"><span>3D</span></div>`;
        }
      }
    });
  });
}

function renderAll() {
  const safeRun = (fn) => {
    try {
      fn();
    } catch (err) {
      console.error("[ADMETify UI render error]", err);
    }
  };
  safeRun(renderCompoundPropertiesAndDescriptors);
  if (state.evaluation) {
    safeRun(renderOverviewHeaderAndWarnings);
    safeRun(renderOrganBarChart);
    safeRun(renderLayerBSystemicToxicity);
    safeRun(renderLayerCAdme);
    safeRun(renderAdmeProfile);
    safeRun(renderHighlights);
    safeRun(renderViewMore);
    safeRun(renderBodyMapAndInspector);
    safeRun(renderTopPdbTargets);
    document.getElementById("export-csv-btn").disabled = false;
    document.getElementById("export-ify-btn").disabled = false;
    document.getElementById("run-vina-btn").disabled = false;
  } else {
    safeRun(renderBodyMapAndInspector);
    safeRun(renderTopPdbTargets);
  }
}

function buildCsvReport(ev) {
  const lines = [];
  lines.push(["section", "entity", "metric", "value", "details"].join(","));
  for (const org of Object.values(ev.organs)) {
    lines.push(["organ", org.label, "risk_score", org.score, org.alert_level].map(csvCell).join(","));
  }
  for (const c of ev.compounds) {
    const d = c.descriptors;
    lines.push(
      [
        "compound",
        c.name,
        "descriptors",
        `MW=${d.mw};LogP=${d.logp};TPSA=${d.tpsa};QED=${d.qed};Lipinski=${c.lipinski_violations}`,
        c.canonical_smiles,
      ]
        .map(csvCell)
        .join(",")
    );
    const bt = c.broad_toxicity || {};
    if (bt.ames) {
      lines.push(["layer_b", c.name, "ames_mutagenicity", bt.ames.probability, `${bt.ames.positive ? "POSITIVE" : "NEGATIVE"};AD=${bt.ames.ad_confidence_tier}`].map(csvCell).join(","));
    }
    if (bt.ld50) {
      lines.push(["layer_b", c.name, "acute_oral_ld50_mg_kg", bt.ld50.ld50_mg_kg, `GHS-${bt.ld50.ghs_class};AD=${bt.ld50.ad_confidence_tier}`].map(csvCell).join(","));
    }
    if (bt.clintox) {
      lines.push(["layer_b", c.name, "clintox", bt.clintox.probability, `${bt.clintox.positive ? "ALERT" : "NO_FLAG"};AD=${bt.clintox.ad_confidence_tier}`].map(csvCell).join(","));
    }
  }
  for (const h of ev.compound_hits) {
    lines.push(
      [
        "target_hit",
        `${h.compound} -> ${h.enzyme}`,
        h.action,
        h.affinity_score,
        `${h.ad_confidence_tier}${h.predicted_ic50_uM !== undefined ? `;pred_IC50_uM=${h.predicted_ic50_uM}` : ""}`,
      ]
        .map(csvCell)
        .join(",")
    );
  }
  for (const m of ev.metabolites) {
    lines.push(
      [
        "phase1_metabolite",
        m.metabolite_name,
        `P=${m.formation_probability}`,
        m.canonical_smiles,
        m.new_bioactivation_alert_ids.join(";"),
      ]
        .map(csvCell)
        .join(",")
    );
  }
  for (const org of Object.values(ev.organs)) {
    for (const c of org.contributions) {
      lines.push(
        ["contribution", org.label, `${c.enzyme} (${c.rule})`, c.contribution, c.compounds.join(" + ")]
          .map(csvCell)
          .join(",")
      );
    }
  }
  return lines.join("\n") + "\n";
}

function csvCell(val) {
  const s = String(val ?? "");
  return `"${s.replaceAll('"', '""')}"`;
}

function buildVinaSmi(ev) {
  const lines = [];
  for (const c of ev.compounds) {
    lines.push(`${c.canonical_smiles}\t${c.name.replace(/\s+/g, "_")}`);
  }
  for (const m of ev.metabolites) {
    lines.push(`${m.canonical_smiles}\t${m.metabolite_name.replace(/\s+/g, "_")}`);
  }
  return lines.join("\n") + "\n";
}

async function handleUploadedFile(file) {
  const text = await file.text();
  if (file.name.toLowerCase().endsWith(".ify") || text.trim().startsWith("{")) {
    const parsed = await callWorker("parseIfy", { rawText: text });
    state.inputs = parsed.inputs.map((x) => ({
      name: x.name || "",
      smiles: x.smiles || "",
      dose_mg: x.dose_mg ?? "",
      route: x.route || "oral",
    }));
    state.options = {
      ...state.options,
      ...(parsed.parameters || {}),
    };
    syncParamControlsFromState();
    state.loadedIfyInfo = {
      manifest_matches: parsed.manifest_matches,
      runtime: parsed.runtime || "unknown",
    };
    renderCompoundRows();
    await runEvaluation();
    return;
  }

  const parsedRows = parseCompoundLines(text);
  if (!parsedRows.length) {
    alertBoxError(`No valid compound SMILES found in ${file.name}.`);
    return;
  }
  state.inputs = parsedRows;
  state.loadedIfyInfo = null;
  renderCompoundRows();
  await runEvaluation();
}

function syncParamControlsFromState() {
  document.getElementById("phys-state-select").value = state.options.physiological_state || "healthy_basal";
  document.getElementById("opt-adme").checked = Boolean(state.options.use_adme_gates);
  document.getElementById("opt-qsar").checked = Boolean(state.options.use_qsar);
  document.getElementById("opt-met").checked = Boolean(state.options.simulate_metabolites);
  document.getElementById("opt-p2").checked = Boolean(state.options.simulate_phase2);
  const profile = state.meta?.physiological_states?.[state.options.physiological_state];
  document.getElementById("phys-state-desc").textContent = profile?.description || "";
}

async function initApp() {
  const statusPill = document.getElementById("worker-status-pill");
  state.worker = new Worker(new URL("./worker/admetifyWorker.js", import.meta.url), {
    type: "module",
  });
  state.worker.addEventListener("message", (event) => {
    const { id, ok, result, error } = event.data || {};
    const entry = state.pending.get(id);
    if (!entry) return;
    state.pending.delete(id);
    if (ok) entry.resolve(result);
    else entry.reject(new Error(error || "Worker failure"));
  });

  try {
    const baseUrl = new URL(".", window.location.href).href;
    state.meta = await callWorker("init", { baseUrl });
    statusPill.className = "privacy-pill is-ready";
    statusPill.textContent = `v${state.meta.engine_version} · Client-Side WASM Ready`;

    const presetSelect = document.getElementById("preset-select");
    presetSelect.innerHTML = Object.keys(state.meta.presets)
      .map((name) => `<option value="${escapeHtml(name)}">${escapeHtml(name)}</option>`)
      .join("");
    presetSelect.disabled = false;
    if (state.meta.presets[DEFAULT_PRESET_KEY]) {
      presetSelect.value = DEFAULT_PRESET_KEY;
    }

    const physSelect = document.getElementById("phys-state-select");
    physSelect.innerHTML = Object.values(state.meta.physiological_states)
      .map((s) => `<option value="${escapeHtml(s.state_id)}">${escapeHtml(s.label)}</option>`)
      .join("");
    syncParamControlsFromState();

    const activePreset = state.meta.presets[presetSelect.value];
    if (activePreset) {
      state.inputs = parseCompoundLines(activePreset.input_text);
    }
    renderCompoundRows();
    document.getElementById("evaluate-btn").disabled = false;
    await runEvaluation();
  } catch (err) {
    statusPill.className = "privacy-pill is-error";
    statusPill.textContent = `Init failed: ${err.message}`;
    alertBoxError(err.message);
  }
}

// Event wiring
document.getElementById("preset-select").addEventListener("change", async (e) => {
  const p = state.meta?.presets?.[e.target.value];
  if (!p) return;
  state.inputs = parseCompoundLines(p.input_text);
  state.loadedIfyInfo = null;
  renderCompoundRows();
  await runEvaluation();
});

document.getElementById("add-compound-btn").addEventListener("click", () => {
  state.inputs.push({ name: `Compound ${state.inputs.length + 1}`, smiles: "", dose_mg: "", route: "oral" });
  renderCompoundRows();
});

document.getElementById("evaluate-btn").addEventListener("click", runEvaluation);

document.getElementById("phys-state-select").addEventListener("change", (e) => {
  state.options.physiological_state = e.target.value;
  syncParamControlsFromState();
  runEvaluation();
});

for (const [id, key] of [
  ["opt-adme", "use_adme_gates"],
  ["opt-qsar", "use_qsar"],
  ["opt-met", "simulate_metabolites"],
  ["opt-p2", "simulate_phase2"],
]) {
  document.getElementById(id).addEventListener("change", (e) => {
    state.options[key] = e.target.checked;
    runEvaluation();
  });
}

const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
dropzone.addEventListener("click", () => fileInput.click());
dropzone.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    fileInput.click();
  }
});
dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("is-dragover");
});
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("is-dragover"));
dropzone.addEventListener("drop", async (e) => {
  e.preventDefault();
  dropzone.classList.remove("is-dragover");
  const file = e.dataTransfer?.files?.[0];
  if (file) await handleUploadedFile(file);
});
fileInput.addEventListener("change", async (e) => {
  const file = e.target.files?.[0];
  if (file) await handleUploadedFile(file);
  fileInput.value = "";
});

document.getElementById("export-csv-btn").addEventListener("click", () => {
  if (!state.evaluation) return;
  const slug = safeSlug(state.evaluation.compounds[0]?.name);
  downloadTextFile(`${slug}_admetify.csv`, buildCsvReport(state.evaluation), "text/csv;charset=utf-8");
});

document.getElementById("export-ify-btn").addEventListener("click", async () => {
  if (!state.evaluation) return;
  const payload = await callWorker("buildIfy", {
    inputs: normalizedInputsPayload(),
    evaluation: state.evaluation,
    meta: {
      mode: state.evaluation.is_mixture ? "mixture" : "single",
      runtime: "web_wasm",
      parameters: state.options,
    },
  });
  const slug = safeSlug(state.evaluation.compounds[0]?.name);
  downloadTextFile(`${slug}.ify`, JSON.stringify(payload, null, 2), "application/json");
});

const vinaDialog = document.getElementById("vina-dialog");
document.getElementById("run-vina-btn").addEventListener("click", () => {
  if (!state.evaluation) return;
  document.getElementById("vina-ligand-preview").textContent = buildVinaSmi(state.evaluation);
  vinaDialog.showModal();
});
vinaDialog.addEventListener("click", (e) => {
  if (e.target === vinaDialog) vinaDialog.close();
});
document.getElementById("download-vina-smi-btn").addEventListener("click", async () => {
  if (!state.evaluation) return;
  const slug = safeSlug(state.evaluation.compounds[0]?.name);
  downloadTextFile(`${slug}_vina_ligands.smi`, buildVinaSmi(state.evaluation), "text/plain;charset=utf-8");
  const payload = await callWorker("buildIfy", {
    inputs: normalizedInputsPayload(),
    evaluation: state.evaluation,
    meta: {
      mode: state.evaluation.is_mixture ? "mixture" : "single",
      runtime: "web_wasm",
      parameters: state.options,
    },
  });
  downloadTextFile(`${slug}.ify`, JSON.stringify(payload, null, 2), "application/json");
});

// Render neutral clinical mannequin immediately on initial paint (before WASM resolves)
renderBodyMapAndInspector();
renderTopPdbTargets();
initApp();
