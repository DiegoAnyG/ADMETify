/**
 * ADMETify Client-Side Deterministic Engine (RDKit WASM + ChEMBL QSAR + Mechanistic Rules)
 * Mirrors core/ Python evaluation logic deterministically without server dependencies.
 */

const ATOMIC_SYMBOL = {
  1: "H", 2: "He", 3: "Li", 4: "Be", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 10: "Ne",
  11: "Na", 12: "Mg", 13: "Al", 14: "Si", 15: "P", 16: "S", 17: "Cl", 18: "Ar",
  19: "K", 20: "Ca", 21: "Sc", 22: "Ti", 23: "V", 24: "Cr", 25: "Mn", 26: "Fe",
  27: "Co", 28: "Ni", 29: "Cu", 30: "Zn", 31: "Ga", 32: "Ge", 33: "As", 34: "Se",
  35: "Br", 36: "Kr", 37: "Rb", 38: "Sr", 47: "Ag", 48: "Cd", 50: "Sn", 51: "Sb",
  52: "Te", 53: "I", 54: "Xe", 78: "Pt", 79: "Au", 80: "Hg", 82: "Pb", 83: "Bi",
};

const POPCOUNT16 = (() => {
  const table = new Uint8Array(65536);
  for (let i = 1; i < 65536; i++) {
    table[i] = table[i >> 1] + (i & 1);
  }
  return table;
})();

const ORGAN_EXPOSURE_COMPARTMENT = {
  "organ-liver": "hepatic",
  "organ-gi": "gi",
  "organ-brain": "bbb",
  "organ-kidney": "renal",
  "organ-heart": "systemic",
  "organ-lungs": "systemic",
};

const STANDARD_UNCHARGE_SMIRKS = [
  "[#7+;H1,H2,H3:1]>>[#7+0:1]",
  "[n+;H1:1]>>[n+0:1]",
  "[O-;H0;!$([O-]-[#7+]);!$([O-]=[*]):1]>>[O+0:1]",
  "[S-;H0:1]>>[S+0:1]",
  "[N-;H0,H1:1]>>[N+0:1]",
];

export function roundN(value, digits) {
  const factor = 10 ** digits;
  return Math.round((Number(value) + Number.EPSILON) * factor) / factor;
}

export function clamp(value, lo, hi) {
  return Math.max(lo, Math.min(hi, value));
}

export function normalizeRoute(route) {
  if (route === null || route === undefined || !String(route).trim()) {
    return "oral";
  }
  const norm = String(route).trim().toLowerCase();
  if (["oral", "po", "per_os", "enteral"].includes(norm)) return "oral";
  if (["iv", "intravenous", "i.v."].includes(norm)) return "iv";
  throw new Error(`Unsupported administration route '${route}'. Choose from: oral, iv.`);
}

export function fpBitStringToU32(bitString) {
  const words = new Uint32Array(64);
  const n = Math.min(bitString.length, 2048);
  for (let bit = 0; bit < n; bit++) {
    if (bitString.charCodeAt(bit) === 49) {
      words[bit >>> 5] |= (1 << (bit & 31)) >>> 0;
    }
  }
  return words;
}

export function tanimotoU32(aWords, bWords, aOff = 0, bOff = 0) {
  let intersection = 0;
  let union = 0;
  for (let i = 0; i < 64; i++) {
    const a = aWords[aOff + i];
    const b = bWords[bOff + i];
    const inter = a & b;
    const uni = a | b;
    if (inter !== 0) {
      intersection += POPCOUNT16[inter & 0xffff] + POPCOUNT16[inter >>> 16];
    }
    if (uni !== 0) {
      union += POPCOUNT16[uni & 0xffff] + POPCOUNT16[uni >>> 16];
    }
  }
  return union === 0 ? 0.0 : intersection / union;
}

function classifyAdConfidence(maxSim, inDescriptorBox, highConfidenceTanimoto = 0.45) {
  if (!inDescriptorBox || maxSim < 0.20) return "out_of_domain";
  if (maxSim >= highConfidenceTanimoto) return "high_confidence";
  return "borderline_extrapolation";
}

function adConfidenceWeight(maxSim, inDescriptorBox, adTanimoto = 0.20, highConfidenceTanimoto = 0.45) {
  if (!inDescriptorBox || maxSim < adTanimoto) return 0.0;
  if (maxSim >= highConfidenceTanimoto) return 1.0;
  const span = Math.max(highConfidenceTanimoto - adTanimoto, 1e-6);
  const frac = (maxSim - adTanimoto) / span;
  return roundN(0.05 + 0.95 * (frac * frac), 4);
}

export function combineRisks(contributions) {
  if (!contributions || contributions.length === 0) return 0.0;
  let survival = 1.0;
  for (const val of contributions) {
    const bounded = clamp(Number(val), 0.0, 1.0);
    survival *= 1.0 - bounded;
  }
  return roundN(clamp(1.0 - survival, 0.0, 1.0), 4);
}

export function combineRisksWithFloor(contributions, floor = 0.10) {
  if (!contributions || contributions.length === 0) return 0.0;
  const eff = contributions.map((raw) => {
    const v = clamp(Number(raw), 0.0, 1.0);
    return v >= floor ? v : v * (v / Math.max(floor, 1e-6));
  });
  return combineRisks(eff);
}

export function ghsClassFromLd50(ld50MgKg) {
  const v = Number(ld50MgKg);
  if (v <= 5.0) return [1, "GHS I (Fatal if swallowed, <=5 mg/kg)"];
  if (v <= 50.0) return [2, "GHS II (Fatal if swallowed, 5-50 mg/kg)"];
  if (v <= 300.0) return [3, "GHS III (Toxic if swallowed, 50-300 mg/kg)"];
  if (v <= 2000.0) return [4, "GHS IV (Harmful if swallowed, 300-2000 mg/kg)"];
  if (v <= 5000.0) return [5, "GHS V (May be harmful, 2000-5000 mg/kg)"];
  return [6, "GHS VI (Non-toxic acute oral, >5000 mg/kg)"];
}

function parseTreeForest(weightsBuffer, forestOffset, nTrees) {
  const trees = [];
  let cursor = forestOffset;
  const dv = new DataView(weightsBuffer);
  for (let tIdx = 0; tIdx < nTrees; tIdx++) {
    const nNodes = dv.getUint32(cursor, true);
    cursor += 4;
    const childrenLeft = new Int32Array(weightsBuffer, cursor, nNodes);
    cursor += nNodes * 4;
    const childrenRight = new Int32Array(weightsBuffer, cursor, nNodes);
    cursor += nNodes * 4;
    const feature = new Int32Array(weightsBuffer, cursor, nNodes);
    cursor += nNodes * 4;
    const threshold = new Float32Array(weightsBuffer, cursor, nNodes);
    cursor += nNodes * 4;
    const leafProb = new Float32Array(weightsBuffer, cursor, nNodes);
    cursor += nNodes * 4;
    trees.push({ nNodes, childrenLeft, childrenRight, feature, threshold, leafProb });
  }
  return trees;
}

function compileMlpLayers(entry, weightsBuffer) {
  const weights = entry.weights_offsets.map(
    (off, idx) => new Float32Array(weightsBuffer, off, entry.weights_counts[idx])
  );
  const biases = entry.biases_offsets.map(
    (off, idx) => new Float32Array(weightsBuffer, off, entry.biases_counts[idx])
  );
  return { layerDims: entry.layer_dims, weights, biases };
}

function evalMlpForward(mlp, featVec, applySigmoid) {
  let cur = featVec;
  const nLayers = mlp.weights.length;
  for (let l = 0; l < nLayers; l++) {
    const inDim = mlp.layerDims[l];
    const outDim = mlp.layerDims[l + 1];
    const w = mlp.weights[l];
    const b = mlp.biases[l];
    const next = new Float64Array(outDim);
    const isLast = l === nLayers - 1;
    for (let j = 0; j < outDim; j++) next[j] = Number(b[j]);
    for (let i = 0; i < inDim; i++) {
      const xi = Number(cur[i]);
      if (xi === 0.0) continue;
      const rowOff = i * outDim;
      for (let j = 0; j < outDim; j++) {
        next[j] += xi * Number(w[rowOff + j]);
      }
    }
    if (!isLast) {
      for (let j = 0; j < outDim; j++) {
        if (next[j] < 0.0) next[j] = 0.0;
      }
    }
    cur = next;
  }
  const out = Number(cur[0]);
  return applySigmoid ? 1.0 / (1.0 + Math.exp(-out)) : out;
}

function evalTreeForestSum(trees, featVec) {
  let valSum = 0.0;
  for (const tree of trees) {
    let node = 0;
    while (tree.childrenLeft[node] !== -1) {
      const fIdx = tree.feature[node];
      node = featVec[fIdx] <= tree.threshold[node] ? tree.childrenLeft[node] : tree.childrenRight[node];
    }
    valSum += tree.leafProb[node];
  }
  return valSum;
}

function compileClassifierFold(fold, modelType, weightsBuffer) {
  if (modelType === "logistic_l2") {
    return {
      ...fold,
      coef: new Float32Array(weightsBuffer, fold.coef_offset, fold.coef_length),
    };
  }
  if (modelType === "mlp_relu") {
    return {
      ...fold,
      mlp: compileMlpLayers(fold, weightsBuffer),
    };
  }
  return { ...fold, trees: parseTreeForest(weightsBuffer, fold.forest_offset, fold.n_trees) };
}

function computeClassifierUncertainty(foldProbs, adTier, targetEce = 0.1) {
  const n = foldProbs.length;
  const mean = n ? foldProbs.reduce((s, v) => s + v, 0) / n : 0.5;
  const variance = n > 1 ? foldProbs.reduce((s, v) => s + (v - mean) ** 2, 0) / n : 0.0;
  const pStd = Math.sqrt(variance);
  const scale = adTier === "high_confidence" ? 1.0 : adTier === "borderline_extrapolation" ? 1.35 : 1.8;
  const halfW = Math.sqrt((1.645 * pStd) ** 2 + (0.5 * Math.max(0.0, Number(targetEce))) ** 2) * scale;
  const lo = Math.max(0.0, mean - halfW);
  const hi = Math.min(1.0, mean + halfW);
  const tier =
    halfW <= 0.12 && adTier === "high_confidence"
      ? "low"
      : halfW <= 0.22 && adTier !== "out_of_domain"
      ? "moderate"
      : "high";
  return {
    prob_std: roundN(pStd, 4),
    prob_interval_90: [roundN(lo, 4), roundN(hi, 4)],
    uncertainty_tier: tier,
  };
}

function computeRegressionInterval(pred, residualQ90, adTier = "high_confidence") {
  const scale = adTier === "high_confidence" ? 1.0 : adTier === "borderline_extrapolation" ? 1.35 : 1.8;
  const halfW = Math.max(0.0, Number(residualQ90)) * scale;
  return {
    interval_90: [roundN(Number(pred) - halfW, 4), roundN(Number(pred) + halfW, 4)],
    half_width_90: roundN(halfW, 4),
  };
}

function compileRegressorEntry(entry, weightsBuffer) {
  if (entry.model_type === "ridge" || entry.model_type === "tobit_l2") {
    return {
      ...entry,
      coef: new Float32Array(weightsBuffer, entry.coef_offset, entry.coef_length),
    };
  }
  if (entry.model_type === "mlp_reg") {
    return {
      ...entry,
      mlp: compileMlpLayers(entry, weightsBuffer),
    };
  }
  return {
    ...entry,
    trees: parseTreeForest(weightsBuffer, entry.forest_offset, entry.n_trees),
  };
}

export function classifyAlert(score, thresholds) {
  for (const [thr, label] of thresholds) {
    if (score >= thr) return label;
  }
  return "low";
}

function adsDesirability(x, params) {
  const exp1 = 1.0 + Math.exp((-1.0 * (x - params.C + params.D / 2.0)) / params.E);
  const exp2 = 1.0 + Math.exp((-1.0 * (x - params.C - params.D / 2.0)) / params.F);
  const dx = params.A + (params.B / exp1) * (1.0 - 1.0 / exp2);
  return dx / params.DMAX;
}

function countSubstructMatches(mol, qmol) {
  if (!qmol) return 0;
  const raw = mol.get_substruct_matches(qmol);
  if (!raw || raw === "[]" || raw === "{}") return 0;
  const parsed = JSON.parse(raw);
  if (Array.isArray(parsed)) return parsed.length;
  return Array.isArray(parsed?.atoms) ? 1 : 0;
}

function hasSubstructMatch(mol, qmol) {
  if (!qmol) return false;
  const raw = mol.get_substruct_match(qmol);
  return Boolean(raw && raw !== "{}" && raw !== "");
}

function parseAtomMetadata(mol) {
  const jsonStr = mol.get_json();
  const data = JSON.parse(jsonStr);
  const atoms = data?.molecules?.[0]?.atoms || [];
  let formalCharge = 0;
  let hasCarbon = false;
  const atomicNums = new Set();
  for (const atom of atoms) {
    const z = Number(atom.z ?? 6);
    const chg = Number(atom.chg ?? 0);
    atomicNums.add(z);
    if (z === 6) hasCarbon = true;
    formalCharge += chg;
  }
  return { formalCharge, hasCarbon, atomicNums };
}

function runSingleProductReaction(rxn, mol, rdkit) {
  const molList = new rdkit.MolList();
  let prodListList = null;
  const products = [];
  try {
    molList.append(mol);
    prodListList = rxn.run_reactants(molList, 20);
    const nSets = prodListList.size();
    for (let i = 0; i < nSets; i++) {
      const prodSet = prodListList.get(i);
      const nProds = prodSet.size();
      for (let j = 0; j < nProds; j++) {
        const prodMol = prodSet.at(j);
        try {
          const smi = prodMol.get_smiles();
          if (smi) products.push(smi);
        } catch {
          // Ignore invalid generated product valences
        } finally {
          prodMol.delete();
        }
      }
      prodSet.delete();
    }
  } finally {
    if (prodListList) prodListList.delete();
    molList.delete();
  }
  return products;
}

export class AdmetifyEngine {
  /**
   * Construct an initialized client-side engine from RDKit WASM, bundle JSON, and weights ArrayBuffer.
   */
  constructor(rdkit, bundle, weightsBuffer) {
    this.rdkit = rdkit;
    this.bundle = bundle;
    this.weightsBuffer = weightsBuffer;

    this._qmolCache = new Map();
    this._standardCache = new Map();
    this._unchargeRxns = STANDARD_UNCHARGE_SMIRKS.map((s) => rdkit.get_rxn(s));
    this._permChargeQmol = rdkit.get_qmol(bundle.constants.perm_charge_n_smarts);
    this._acidicGroupQmol = rdkit.get_qmol(bundle.constants.acidic_group_smarts);
    this._opOxonQmol = rdkit.get_qmol(bundle.constants.op_oxon_ache_smarts);
    this._ohPatternQmol = rdkit.get_qmol(bundle.constants.oh_pattern_smarts);

    this._qedAcceptors = bundle.qed.acceptors_smarts.map((s) => rdkit.get_qmol(s));
    this._qedAlerts = bundle.qed.alerts_smarts.map((s) => rdkit.get_qmol(s));
    this._qedAliphaticRing = rdkit.get_qmol(bundle.qed.aliphatic_rings_smarts);

    this._phase1Compiled = bundle.phase1_rules.map((r) => ({
      ...r,
      rxn: rdkit.get_rxn(r.smarts),
    }));
    this._phase2Compiled = bundle.phase2_rules.map((r) => ({
      ...r,
      qmol: rdkit.get_qmol(r.smarts),
    }));
    this._bioactivationCompiled = bundle.bioactivation_rules.map((r) => ({
      ...r,
      qmol: rdkit.get_qmol(r.smarts),
    }));

    // Preload TypedArray views over binary weight buffer for zero-copy QSAR inference.
    this._qsarCompiled = {};
    for (const [symbol, entry] of Object.entries(bundle.qsar_models)) {
      const fpsView = new Uint32Array(weightsBuffer, entry.fps_offset, entry.n_train_fps * 64);
      const compiledFolds = entry.folds.map((fold) => compileClassifierFold(fold, entry.model_type, weightsBuffer));
      this._qsarCompiled[symbol] = {
        ...entry,
        fpsView,
        compiledFolds,
      };
    }

    this._pic50Compiled = {};
    for (const [symbol, entry] of Object.entries(bundle.pic50_models || {})) {
      this._pic50Compiled[symbol] = compileRegressorEntry(entry, weightsBuffer);
    }

    this._layerBCompiled = {};
    for (const [key, entry] of Object.entries(bundle.layer_b_models || {})) {
      const fpsView = new Uint32Array(weightsBuffer, entry.fps_offset, entry.n_train_fps * 64);
      if (entry.task_type === "regression") {
        this._layerBCompiled[key] = {
          ...compileRegressorEntry(entry, weightsBuffer),
          fpsView,
        };
      } else {
        const compiledFolds = entry.folds.map((fold) => compileClassifierFold(fold, entry.model_type, weightsBuffer));
        this._layerBCompiled[key] = {
          ...entry,
          fpsView,
          compiledFolds,
        };
      }
    }

    this._layerCCompiled = {};
    for (const [key, entry] of Object.entries(bundle.layer_c_models || {})) {
      const fpsView = new Uint32Array(weightsBuffer, entry.fps_offset, entry.n_train_fps * 64);
      this._layerCCompiled[key] = {
        ...compileRegressorEntry(entry, weightsBuffer),
        fpsView,
      };
    }

    // Materialize reference ligand Uint32Array footprints cleanly.
    this._enzymes = bundle.subgraph.enzymes.map((enz) => ({
      ...enz,
      reference_ligands: (enz.reference_ligands || []).map((lig) => ({
        ...lig,
        fpU32: Uint32Array.from(lig.fp_words),
      })),
    }));
  }

  _unchargeSmiles(smiles) {
    let curSmiles = smiles;
    for (let iter = 0; iter < 6; iter++) {
      let changed = false;
      for (const rxn of this._unchargeRxns) {
        const curMol = this.rdkit.get_mol(curSmiles);
        if (!curMol || !curMol.is_valid()) {
          if (curMol) curMol.delete();
          break;
        }
        try {
          const prods = runSingleProductReaction(rxn, curMol, this.rdkit);
          if (prods.length > 0 && prods[0] && prods[0] !== curSmiles) {
            curSmiles = prods[0];
            changed = true;
          }
        } finally {
          curMol.delete();
        }
      }
      if (!changed) break;
    }
    return curSmiles;
  }

  _pickLargestFragment(mol) {
    const fragsOut = mol.get_frags();
    const fragList = fragsOut?.molList || (typeof fragsOut?.size === "function" ? fragsOut : null);
    if (fragList && typeof fragList.size === "function") {
      try {
        const n = fragList.size();
        if (n <= 1) {
          return mol.get_smiles();
        }
        let bestSmi = null;
        let bestScore = [-1, -1, ""];
        for (let i = 0; i < n; i++) {
          const frag = fragList.at(i);
          try {
            const desc = JSON.parse(frag.get_descriptors());
            const ha = Number(desc.NumHeavyAtoms || 0);
            const na = Number(desc.NumAtoms || 0);
            const smi = frag.get_smiles();
            if (
              ha > bestScore[0] ||
              (ha === bestScore[0] && na > bestScore[1]) ||
              (ha === bestScore[0] && na === bestScore[1] && (bestSmi === null || smi < bestSmi))
            ) {
              bestScore = [ha, na, smi];
              bestSmi = smi;
            }
          } finally {
            frag.delete();
          }
        }
        return bestSmi || mol.get_smiles();
      } finally {
        fragList.delete();
      }
    }
    return mol.get_smiles();
  }

  _computeQed(mol, desc) {
    const qedCfg = this.bundle.qed;
    let hbaAcceptors = 0;
    for (const q of this._qedAcceptors) {
      hbaAcceptors += countSubstructMatches(mol, q);
    }
    let alertsCount = 0;
    for (const q of this._qedAlerts) {
      if (hasSubstructMatch(mol, q)) alertsCount += 1;
    }
    const props = {
      MW: Number(desc.amw),
      ALOGP: Number(desc.CrippenClogP),
      HBA: hbaAcceptors,
      HBD: Number(desc.NumHBD),
      PSA: Number(desc.tpsa),
      ROTB: Number(desc.NumRotatableBonds),
      AROM: Number(desc.NumAromaticRings),
      ALERTS: alertsCount,
    };
    const w = qedCfg.weights;
    const names = ["MW", "ALOGP", "HBA", "HBD", "PSA", "ROTB", "AROM", "ALERTS"];
    let weightedLogSum = 0.0;
    let wSum = 0.0;
    for (let i = 0; i < names.length; i++) {
      const d = Math.max(1e-12, adsDesirability(props[names[i]], qedCfg.ads_parameters[names[i]]));
      weightedLogSum += w[i] * Math.log(d);
      wSum += w[i];
    }
    return Math.exp(weightedLogSum / wSum);
  }

  standardizeSmiles(smiles, name = null) {
    if (typeof smiles !== "string") {
      throw new Error(`SMILES must be a string, got ${typeof smiles}.`);
    }
    const cleaned = smiles.trim();
    if (!cleaned) {
      throw new Error("Empty SMILES string.");
    }

    let cached = this._standardCache.get(cleaned);
    if (!cached) {
      const rawMol = this.rdkit.get_mol(cleaned);
      if (!rawMol || !rawMol.is_valid() || rawMol.get_num_atoms() === 0) {
        if (rawMol) rawMol.delete();
        throw new Error(`Invalid SMILES string: '${cleaned}'`);
      }

      let largestSmi;
      try {
        largestSmi = this._pickLargestFragment(rawMol);
      } finally {
        rawMol.delete();
      }

      const neutralSmi = this._unchargeSmiles(largestSmi);
      const normMol = this.rdkit.get_mol(neutralSmi);
      if (!normMol || !normMol.is_valid()) {
        if (normMol) normMol.delete();
        throw new Error(`Failed to standardize SMILES '${cleaned}'`);
      }

      try {
        const canonical = normMol.get_smiles();
        if (!canonical) {
          throw new Error(`Could not generate canonical SMILES for '${cleaned}'`);
        }
        const rawDesc = JSON.parse(normMol.get_descriptors());
        const atomMeta = parseAtomMetadata(normMol);
        const permChargeCount = countSubstructMatches(normMol, this._permChargeQmol);
        const acidicGroupCount = countSubstructMatches(normMol, this._acidicGroupQmol);
        const qedVal = this._computeQed(normMol, rawDesc);

        let stereoTags = null;
        if (typeof normMol.get_stereo_tags === "function") {
          try {
            stereoTags = JSON.parse(normMol.get_stereo_tags());
          } catch {
            stereoTags = null;
          }
        }
        const cipAtoms = (stereoTags?.CIP_atoms || []).map(([idx, tag]) => [
          idx,
          String(tag).replace(/[()]/g, ""),
        ]);
        const totalStereo =
          cipAtoms.length > 0 ? cipAtoms.length : Number(rawDesc.NumAtomStereoCenters || 0);
        const assignedStereo =
          cipAtoms.length > 0
            ? cipAtoms.filter(([, cfg]) => cfg === "R" || cfg === "S").length
            : Math.max(0, totalStereo - Number(rawDesc.NumUnspecifiedAtomStereoCenters || 0));
        const unassignedStereo =
          cipAtoms.length > 0
            ? cipAtoms.filter(([, cfg]) => cfg === "?").length
            : Number(rawDesc.NumUnspecifiedAtomStereoCenters || 0);
        const configurations =
          cipAtoms.length > 0 ? cipAtoms.map(([idx, cfg]) => `${idx}:${cfg}`) : [];

        const stereochemistry = {
          chiral_centers_total: totalStereo,
          assigned_centers: assignedStereo,
          unassigned_centers: unassignedStereo,
          configurations,
          has_unassigned_stereocenters: unassignedStereo > 0,
        };

        const descriptors = {
          mw: roundN(rawDesc.amw, 3),
          logp: roundN(rawDesc.CrippenClogP, 3),
          tpsa: roundN(rawDesc.tpsa, 3),
          hbd: Math.trunc(Number(rawDesc.NumHBD)),
          hba: Math.trunc(Number(rawDesc.NumHBA)),
          rotatable_bonds: Math.trunc(Number(rawDesc.NumRotatableBonds)),
          heavy_atoms: Math.trunc(Number(rawDesc.NumHeavyAtoms)),
          formal_charge: Math.trunc(atomMeta.formalCharge),
          permanent_charge_atoms: Math.trunc(permChargeCount),
          acidic_groups: Math.trunc(acidicGroupCount),
          qed: roundN(qedVal, 4),
          fraction_csp3: roundN(rawDesc.FractionCSP3, 4),
          chiral_centers: totalStereo,
          unassigned_chiral_centers: unassignedStereo,
          spiro_atoms: Math.trunc(Number(rawDesc.NumSpiroAtoms || 0)),
          bridgehead_atoms: Math.trunc(Number(rawDesc.NumBridgeheadAtoms || 0)),
        };

        const lipinskiViolations =
          (descriptors.mw > 500 ? 1 : 0) +
          (descriptors.logp > 5 ? 1 : 0) +
          (descriptors.hbd > 5 ? 1 : 0) +
          (descriptors.hba > 10 ? 1 : 0);

        const c = this.bundle.constants;
        const allowedSet = new Set(c.allowed_organic_atomic_nums);
        const unsupported = [];
        for (const z of atomMeta.atomicNums) {
          if (!allowedSet.has(z)) {
            unsupported.push(ATOMIC_SYMBOL[z] || `Z=${z}`);
          }
        }
        unsupported.sort();
        const reasons = [];
        if (unsupported.length > 0) {
          reasons.push(
            `Unsupported non-organic / heavy-metal elements for small-molecule domain: ${unsupported.join(", ")}`
          );
        }
        if (!atomMeta.hasCarbon) {
          reasons.push("No carbon atoms present (inorganic compound outside organic small-molecule domain).");
        }
        if (descriptors.heavy_atoms < c.min_heavy_atoms) {
          reasons.push(`Molecule too small (< ${c.min_heavy_atoms} heavy atoms) for 2D ECFP4 screening.`);
        }
        if (descriptors.mw > c.max_molecular_weight) {
          reasons.push(`Molecular weight exceeds small-molecule limit (> ${c.max_molecular_weight.toFixed(0)} Da).`);
        }
        const applicabilityDomain = {
          in_domain: reasons.length === 0,
          status: reasons.length === 0 ? "in_domain" : "out_of_domain",
          reasons,
          unsupported_elements: unsupported,
        };

        const fpStr = normMol.get_morgan_fp(
          JSON.stringify({
            radius: c.default_morgan_radius,
            nBits: c.default_morgan_bits,
            useChirality: true,
          })
        );
        const fpWords = fpBitStringToU32(fpStr);

        cached = {
          canonical_smiles: canonical,
          descriptors,
          lipinski_violations: lipinskiViolations,
          stereochemistry,
          applicability_domain: applicabilityDomain,
          fpWords,
        };
        if (this._standardCache.size > 2048) this._standardCache.clear();
        this._standardCache.set(cleaned, cached);
      } finally {
        normMol.delete();
      }
    }

    return {
      name: name ? String(name).trim() : cached.canonical_smiles,
      input_smiles: cleaned,
      ...cached,
    };
  }

  predictAdmetFallback(cmpd) {
    const d = cmpd.descriptors;
    const mw = Number(d.mw);
    const logp = Number(d.logp);
    const tpsa = Number(d.tpsa);
    const hbd = Number(d.hbd);
    const rotb = Number(d.rotatable_bonds);
    const formalCharge = Math.trunc(Number(d.formal_charge ?? 0));
    const permChargeAtoms = Math.trunc(Number(d.permanent_charge_atoms ?? 0));
    const acidicGroups = Math.trunc(Number(d.acidic_groups ?? 0));

    const mwPen = Math.max(0.0, (mw - 420.0) / 250.0);
    const tpsaPen = Math.max(0.0, (tpsa - 90.0) / 90.0);
    const hbdPen = Math.max(0.0, (hbd - 3.0) * 0.18);
    const logpPen = Math.max(0.0, (logp - 4.5) * 0.12) + Math.max(0.0, (-0.5 - logp) * 0.12);
    const chargePen = Math.abs(formalCharge) > 0 || permChargeAtoms > 0 ? 0.72 : 0.0;
    const acidPen = acidicGroups > 0 ? 0.35 : 0.0;
    const bbb = clamp(0.92 - 0.38 * mwPen - 0.45 * tpsaPen - hbdPen - logpPen - chargePen - acidPen, 0.05, 0.95);

    const giPen =
      Math.max(0.0, (tpsa - 140.0) / 100.0) * 0.45 +
      Math.max(0.0, (rotb - 10.0) / 10.0) * 0.20 +
      Math.max(0.0, (mw - 500.0) / 300.0) * 0.30 +
      Math.max(0.0, (hbd - 5.0) * 0.12);
    const giAccess = clamp(0.92 - giPen, 0.15, 0.95);

    const lipoLiver = clamp((logp + 1.0) / 5.0, 0.2, 1.0);
    const hepaticAccess = clamp(0.30 + 0.45 * giAccess + 0.20 * lipoLiver, 0.30, 0.95);
    const systemicAccess = clamp(0.25 + 0.70 * giAccess, 0.20, 0.95);
    const renalAccess = clamp(
      0.85 - Math.max(0.0, (logp - 1.5) * 0.10) - Math.max(0.0, (mw - 350.0) / 500.0) * 0.35,
      0.20,
      0.95
    );

    const lipoRisk = clamp((logp - 1.5) / 3.5, 0.0, 1.0);
    const lowTpsaRisk = clamp((90.0 - tpsa) / 70.0, 0.0, 1.0);
    const hepRisk = clamp(0.15 + 0.55 * lipoRisk * lowTpsaRisk, 0.10, 0.90);

    const logpPpb = clamp((logp - 0.5) / 4.5, 0.0, 1.0);
    let fup = clamp(0.85 - 0.72 * logpPpb - 0.05 * Math.max(0.0, mw - 350.0) / 300.0, 0.01, 0.95);
    if (acidicGroups > 0 && logp > 0.5) {
      fup = clamp(fup / (1.0 + 3.5 * clamp(logp, 0.0, 5.0)), 0.005, 0.95);
    }
    const vdssLKg =
      acidicGroups > 0
        ? clamp(0.14 + 0.06 * clamp(logp, 0.0, 4.0), 0.10, 0.65)
        : clamp(0.25 * 10.0 ** (clamp(logp, -1.0, 4.5) * 0.25), 0.10, 15.0);
    const firstPassExtraction = 0.30 * clamp((logp - 1.5) / 4.0, 0.0, 1.0);
    const oralF = clamp(giAccess * (1.0 - firstPassExtraction), 0.10, 0.95);

    return {
      canonical_smiles: cmpd.canonical_smiles,
      backend: "rdkit_fallback",
      data_status: "rdkit_heuristic_fallback",
      access_factors: {
        bbb_permeability: roundN(bbb, 4),
        gi_access: roundN(giAccess, 4),
        hepatic_access: roundN(hepaticAccess, 4),
        systemic_access: roundN(systemicAccess, 4),
        renal_access: roundN(renalAccess, 4),
      },
      cyp_inhibition_probs: {
        CYP3A4: null,
        CYP2D6: null,
        CYP2C9: null,
        CYP1A2: null,
        CYP2C19: null,
      },
      hepatotoxicity_risk: roundN(hepRisk, 4),
      pk_properties: {
        fraction_unbound_plasma: roundN(fup, 4),
        vdss_l_per_kg: roundN(vdssLKg, 4),
        oral_bioavailability: roundN(oralF, 4),
        intestinal_absorption: roundN(giAccess, 4),
      },
      toxicity_endpoints: {},
    };
  }

  estimateIviveExposure(cmpd, admet, { dose_mg = null, route = "oral", physiological_state = "healthy_basal" } = {}) {
    const iv = this.bundle.constants.ivive;
    const routeNorm = normalizeRoute(route);
    const state = this.bundle.physiological_states[physiological_state] || this.bundle.physiological_states.healthy_basal;

    const mw = Number(cmpd.descriptors.mw ?? 300.0);
    const pk = admet.pk_properties || {};
    const rawFa = Number(pk.intestinal_absorption ?? admet.access_factors.gi_access ?? 0.8);
    const rawF = Number(pk.oral_bioavailability ?? admet.access_factors.systemic_access ?? 0.6);
    const rawFup = Number(pk.fraction_unbound_plasma ?? 0.25);
    const rawVdssLKg = Number(pk.vdss_l_per_kg ?? 0.8);

    const fa = routeNorm === "iv" ? 1.0 : clamp(rawFa, 0.10, 0.98);
    const fBio = routeNorm === "iv" ? 1.0 : clamp(rawF, 0.05, 0.98);
    const fup = clamp(rawFup, 0.005, 0.98);
    const vdssL = clamp(rawVdssLKg, 0.07, 30.0) * iv.standard_body_weight_kg;

    if (dose_mg === null || dose_mg === undefined) {
      return {
        canonical_smiles: cmpd.canonical_smiles,
        route: routeNorm,
        dose_mg: null,
        mw: roundN(mw, 2),
        fraction_absorbed_fa: roundN(fa, 4),
        oral_bioavailability_f: roundN(fBio, 4),
        fraction_unbound_plasma: roundN(fup, 4),
        vdss_l: roundN(vdssL, 2),
        systemic_cmax_total_uM: null,
        systemic_cmax_unbound_uM: null,
        hepatic_portal_inlet_uM: null,
        organ_scales: { systemic: 1.0, hepatic: 1.0, gi: 1.0, bbb: 1.0, renal: 1.0 },
        dili_dose_burden_multiplier: 1.0,
        notes: "No daily dose supplied; neutral unit exposure scaling (1.0x) applied.",
      };
    }

    const doseVal = Number(dose_mg);
    if (!(doseVal > 0.0)) {
      throw new Error(`dose_mg must be positive, got '${dose_mg}'.`);
    }

    let systemicClearanceAccum = 1.0;
    let renalAccum = 1.0;
    let fEffective = fBio;
    if (state.state_id === "hepatic_impairment") {
      if (routeNorm === "oral") fEffective = Math.min(0.98, fBio + 0.35 * (1.0 - fBio));
      systemicClearanceAccum = 1.35;
    } else if (state.state_id === "renal_impairment") {
      systemicClearanceAccum = 1.20;
      renalAccum = 1.35;
    } else if (state.state_id === "acute_inflammation") {
      systemicClearanceAccum = 1.15;
    }

    const concToScale = (concUm, refUm, lo = 0.60, hi = 1.30, slope = 0.16) => {
      const ratio = Math.max(1e-4, concUm) / Math.max(1e-6, refUm);
      return roundN(clamp(1.0 + slope * Math.log10(ratio), lo, hi), 4);
    };

    const doseUmol = (doseVal * 1000.0) / Math.max(mw, 50.0);
    const cmaxTotalUm = (doseUmol * fEffective / vdssL) * systemicClearanceAccum;
    const cmaxUnboundUm = fup * cmaxTotalUm;

    let portalInletUnboundUm;
    let giScale;
    if (routeNorm === "oral") {
      const portalComponentUm = (fa * iv.default_ka_per_h * doseUmol) / iv.hepatic_blood_flow_l_per_h;
      portalInletUnboundUm = fup * (cmaxTotalUm + portalComponentUm);
      const gutLumenUm = (doseUmol * fa) / iv.default_gi_fluid_vol_l;
      giScale = concToScale(gutLumenUm, iv.reference_gut_lumen_um, 0.65, 1.30);
    } else {
      portalInletUnboundUm = cmaxUnboundUm;
      giScale = roundN(clamp(0.75 * concToScale(cmaxUnboundUm, iv.reference_unbound_um, 0.60, 1.30), 0.45, 1.10), 4);
    }

    const systemicScale = concToScale(cmaxUnboundUm, iv.reference_unbound_um, 0.60, 1.30);
    const hepaticScale = concToScale(portalInletUnboundUm, iv.reference_unbound_um, 0.60, 1.30);
    const bbbScale = systemicScale;
    const renalScale = roundN(clamp(systemicScale * renalAccum, 0.60, 1.35), 4);

    const effHepaticDose = routeNorm === "oral" ? doseVal : doseVal * 0.85;
    const diliMult = roundN(
      clamp(1.0 + 0.15 * Math.log10(Math.max(0.01, effHepaticDose / iv.reference_dose_mg)), 0.70, 1.35),
      4
    );

    const notes =
      `${routeNorm.toUpperCase()} ${doseVal.toFixed(1)} mg: F=${fEffective.toFixed(2)}, ` +
      `fu,p=${fup.toFixed(3)}, Vdss=${vdssL.toFixed(1)} L -> ` +
      `Cmax,u=${cmaxUnboundUm.toFixed(3)} uM, I_in,max,u=${portalInletUnboundUm.toFixed(3)} uM (state=${state.state_id}).`;

    return {
      canonical_smiles: cmpd.canonical_smiles,
      route: routeNorm,
      dose_mg: roundN(doseVal, 4),
      mw: roundN(mw, 2),
      fraction_absorbed_fa: roundN(fa, 4),
      oral_bioavailability_f: roundN(fEffective, 4),
      fraction_unbound_plasma: roundN(fup, 4),
      vdss_l: roundN(vdssL, 2),
      systemic_cmax_total_uM: roundN(cmaxTotalUm, 4),
      systemic_cmax_unbound_uM: roundN(cmaxUnboundUm, 4),
      hepatic_portal_inlet_uM: roundN(portalInletUnboundUm, 4),
      organ_scales: {
        systemic: systemicScale,
        hepatic: hepaticScale,
        gi: giScale,
        bbb: bbbScale,
        renal: renalScale,
      },
      dili_dose_burden_multiplier: diliMult,
      notes,
    };
  }

  predictQsarInhibitor(symbol, cmpd) {
    const model = this._qsarCompiled[symbol];
    if (!model) return null;

    const descKeys = this.bundle.constants.descriptor_keys;
    const descVec = new Float32Array(descKeys.length);
    for (let i = 0; i < descKeys.length; i++) {
      descVec[i] = Math.fround(Number(cmpd.descriptors[descKeys[i]] ?? 0.0));
    }

    // Active Morgan bits extracted once for O(nnz) dot products across folds.
    const onBits = [];
    for (let w = 0; w < 64; w++) {
      let word = cmpd.fpWords[w];
      if (word === 0) continue;
      for (let b = 0; b < 32; b++) {
        if ((word & (1 << b)) !== 0) {
          onBits.push(w * 32 + b);
        }
      }
    }

    const { prob, foldProbs } = this._evalCompiledClassifierProb(model, cmpd);

    let maxSim = 0.0;
    for (let i = 0; i < model.n_train_fps; i++) {
      const sim = tanimotoU32(cmpd.fpWords, model.fpsView, 0, i * 64);
      if (sim > maxSim) maxSim = sim;
    }

    let inDescriptorBox = true;
    for (const [k, [lo, hi]] of Object.entries(model.descriptor_bounds || {})) {
      const val = Number(cmpd.descriptors[k]);
      if (val < lo || val > hi) {
        inDescriptorBox = false;
        break;
      }
    }

    const c = this.bundle.constants;
    const adTier = classifyAdConfidence(maxSim, inDescriptorBox, c.default_qsar_high_confidence_tanimoto);
    const adWeight = adConfidenceWeight(
      maxSim,
      inDescriptorBox,
      c.default_qsar_ad_tanimoto,
      c.default_qsar_high_confidence_tanimoto
    );
    const targetEce = Number(model.scaffold_cv_ece ?? 0.1);
    const unc = computeClassifierUncertainty(foldProbs, adTier, targetEce);
    return {
      probability: roundN(prob, 4),
      threshold: roundN(model.threshold ?? c.default_qsar_threshold, 4),
      model_type: model.model_type,
      scaffold_cv_roc_auc: Number(model.scaffold_cv_roc_auc ?? 0.0),
      scaffold_cv_ece: roundN(targetEce, 4),
      max_train_tanimoto: roundN(maxSim, 4),
      in_descriptor_box: inDescriptorBox,
      in_model_domain: maxSim >= c.default_qsar_ad_tanimoto && inDescriptorBox,
      ad_confidence_tier: adTier,
      ad_confidence_weight: adWeight,
      ...unc,
    };
  }

  _evalCompiledRegressor(model, cmpd) {
    const descKeys = this.bundle.constants.descriptor_keys;
    const descVec = new Float32Array(descKeys.length);
    for (let i = 0; i < descKeys.length; i++) {
      descVec[i] = Math.fround(Number(cmpd.descriptors[descKeys[i]] ?? 0.0));
    }
    const onBits = [];
    for (let w = 0; w < 64; w++) {
      const word = cmpd.fpWords[w];
      if (word === 0) continue;
      for (let b = 0; b < 32; b++) {
        if ((word & (1 << b)) !== 0) onBits.push(w * 32 + b);
      }
    }
    if (model.model_type === "ridge" || model.model_type === "tobit_l2") {
      let dot = Number(model.intercept);
      for (const bit of onBits) dot += Number(model.coef[bit]);
      for (let i = 0; i < descKeys.length; i++) {
        dot +=
          Number(model.coef[2048 + i]) *
          ((Number(cmpd.descriptors[descKeys[i]]) - model.scaler_mean[i]) / model.scaler_scale[i]);
      }
      return dot;
    }
    const featVec = new Float32Array(2048 + descKeys.length);
    for (const bit of onBits) featVec[bit] = 1.0;
    for (let i = 0; i < descKeys.length; i++) {
      featVec[2048 + i] = Math.fround((descVec[i] - model.scaler_mean[i]) / model.scaler_scale[i]);
    }
    if (model.model_type === "mlp_reg") {
      return evalMlpForward(model.mlp, featVec, false);
    }
    if (model.model_type === "grad_boost_reg") {
      return Number(model.init_score) + Number(model.learning_rate) * evalTreeForestSum(model.trees, featVec);
    }
    return evalTreeForestSum(model.trees, featVec) / model.trees.length;
  }

  _evalCompiledClassifierProb(model, cmpd) {
    const descKeys = this.bundle.constants.descriptor_keys;
    const descVec = new Float32Array(descKeys.length);
    for (let i = 0; i < descKeys.length; i++) {
      descVec[i] = Math.fround(Number(cmpd.descriptors[descKeys[i]] ?? 0.0));
    }
    const onBits = [];
    for (let w = 0; w < 64; w++) {
      const word = cmpd.fpWords[w];
      if (word === 0) continue;
      for (let b = 0; b < 32; b++) {
        if ((word & (1 << b)) !== 0) onBits.push(w * 32 + b);
      }
    }
    const featVec = new Float32Array(2048 + descKeys.length);
    for (const bit of onBits) featVec[bit] = 1.0;

    const foldProbs = [];
    for (const fold of model.compiledFolds) {
      for (let i = 0; i < descKeys.length; i++) {
        featVec[2048 + i] = Math.fround((descVec[i] - fold.scaler_mean[i]) / fold.scaler_scale[i]);
      }
      let rawScore = 0.0;
      if (model.model_type === "logistic_l2") {
        let dot = Number(fold.intercept);
        for (const bit of onBits) dot += Number(fold.coef[bit]);
        for (let i = 0; i < descKeys.length; i++) {
          dot +=
            Number(fold.coef[2048 + i]) *
            ((Number(cmpd.descriptors[descKeys[i]]) - fold.scaler_mean[i]) / fold.scaler_scale[i]);
        }
        rawScore = dot;
      } else if (model.model_type === "grad_boost") {
        rawScore = Number(fold.init_score) + Number(fold.learning_rate) * evalTreeForestSum(fold.trees, featVec);
      } else if (model.model_type === "mlp_relu") {
        rawScore = evalMlpForward(fold.mlp, featVec, true);
      } else {
        rawScore = evalTreeForestSum(fold.trees, featVec) / fold.trees.length;
      }
      foldProbs.push(1.0 / (1.0 + Math.exp(fold.a * rawScore + fold.b)));
    }
    const prob = foldProbs.reduce((s, v) => s + v, 0) / foldProbs.length;
    return { prob, foldProbs };
  }

  _computeModelAd(model, cmpd) {
    let maxSim = 0.0;
    for (let i = 0; i < model.n_train_fps; i++) {
      const sim = tanimotoU32(cmpd.fpWords, model.fpsView, 0, i * 64);
      if (sim > maxSim) maxSim = sim;
    }
    let inDescriptorBox = true;
    for (const [k, [lo, hi]] of Object.entries(model.descriptor_bounds || {})) {
      const val = Number(cmpd.descriptors[k]);
      if (val < lo || val > hi) {
        inDescriptorBox = false;
        break;
      }
    }
    const c = this.bundle.constants;
    const tier = classifyAdConfidence(maxSim, inDescriptorBox, c.default_qsar_high_confidence_tanimoto);
    return {
      maxSim: roundN(maxSim, 4),
      inDomain: maxSim >= c.default_qsar_ad_tanimoto && inDescriptorBox,
      tier,
    };
  }

  predictPic50(symbol, cmpd) {
    const model = this._pic50Compiled[symbol];
    if (!model) return null;
    const raw = this._evalCompiledRegressor(model, cmpd);
    const pic50 = clamp(raw, 2.0, 11.0);
    const ic50 = 10.0 ** (6.0 - pic50);
    const rmse = Number(model.scaffold_cv_rmse ?? 0.75);
    const q90 = Number(model.oof_residual_q90 ?? 1.645 * rmse);
    const iv = computeRegressionInterval(pic50, q90, "high_confidence");
    const pLo = clamp(iv.interval_90[0], 2.0, 11.0);
    const pHi = clamp(iv.interval_90[1], 2.0, 11.0);
    return {
      pic50: roundN(pic50, 4),
      ic50_uM: roundN(ic50, 4),
      pic50_interval_90: [roundN(pLo, 4), roundN(pHi, 4)],
      ic50_interval_90_uM: [roundN(10.0 ** (6.0 - pHi), 4), roundN(10.0 ** (6.0 - pLo), 4)],
      model_type: model.model_type,
      scaffold_cv_r2: Number(model.scaffold_cv_r2 ?? 0.0),
      scaffold_cv_rmse: rmse,
    };
  }

  predictCoreAdme(cmpd) {
    const out = {};
    if (this._layerCCompiled.solubility_aqsoldb) {
      const m = this._layerCCompiled.solubility_aqsoldb;
      const val = this._evalCompiledRegressor(m, cmpd);
      const ad = this._computeModelAd(m, cmpd);
      const q90 = Number(m.oof_residual_q90 ?? 1.645 * Number(m.scaffold_cv_metrics?.rmse ?? 1.2));
      const iv = computeRegressionInterval(val, q90, ad.tier);
      out.solubility_aqsoldb = {
        log_s: roundN(val, 4),
        unit: "log10(mol/L)",
        interval_90: iv.interval_90,
        category: val >= -2.0 ? "high" : val >= -4.0 ? "moderate" : "poor",
        model_type: m.model_type,
        scaffold_cv_r2: Number(m.scaffold_cv_metrics?.r2 ?? 0.0),
        scaffold_cv_rmse: Number(m.scaffold_cv_metrics?.rmse ?? 0.0),
        max_train_tanimoto: ad.maxSim,
        in_model_domain: ad.inDomain,
        ad_confidence_tier: ad.tier,
      };
    }
    if (this._layerCCompiled.caco2_wang) {
      const m = this._layerCCompiled.caco2_wang;
      const val = this._evalCompiledRegressor(m, cmpd);
      const ad = this._computeModelAd(m, cmpd);
      const q90 = Number(m.oof_residual_q90 ?? 1.645 * Number(m.scaffold_cv_metrics?.rmse ?? 0.55));
      const iv = computeRegressionInterval(val, q90, ad.tier);
      out.caco2_wang = {
        log_papp: roundN(val, 4),
        unit: "log10(cm/s)",
        interval_90: iv.interval_90,
        category: val >= -5.15 ? "high" : val >= -5.7 ? "moderate" : "low",
        model_type: m.model_type,
        scaffold_cv_r2: Number(m.scaffold_cv_metrics?.r2 ?? 0.0),
        scaffold_cv_rmse: Number(m.scaffold_cv_metrics?.rmse ?? 0.0),
        max_train_tanimoto: ad.maxSim,
        in_model_domain: ad.inDomain,
        ad_confidence_tier: ad.tier,
      };
    }
    if (this._layerCCompiled.ppbr_az) {
      const m = this._layerCCompiled.ppbr_az;
      const val = clamp(this._evalCompiledRegressor(m, cmpd), 0.0, 99.9);
      const ad = this._computeModelAd(m, cmpd);
      const q90 = Number(m.oof_residual_q90 ?? 1.645 * Number(m.scaffold_cv_metrics?.rmse ?? 18.0));
      const iv = computeRegressionInterval(val, q90, ad.tier);
      const lo = clamp(iv.interval_90[0], 0.0, 99.9);
      const hi = clamp(iv.interval_90[1], 0.0, 99.9);
      out.ppbr_az = {
        ppbr_percent: roundN(val, 2),
        derived_fup: roundN(Math.max(0.001, (100.0 - val) / 100.0), 4),
        unit: "%",
        interval_90: [roundN(lo, 2), roundN(hi, 2)],
        category: val >= 95.0 ? "very_high" : val >= 85.0 ? "high" : val >= 50.0 ? "moderate" : "low",
        model_type: m.model_type,
        scaffold_cv_r2: Number(m.scaffold_cv_metrics?.r2 ?? 0.0),
        scaffold_cv_rmse: Number(m.scaffold_cv_metrics?.rmse ?? 0.0),
        max_train_tanimoto: ad.maxSim,
        in_model_domain: ad.inDomain,
        ad_confidence_tier: ad.tier,
      };
    }
    if (this._layerCCompiled.clearance_hepatocyte_az) {
      const m = this._layerCCompiled.clearance_hepatocyte_az;
      const yLog = this._evalCompiledRegressor(m, cmpd);
      const clint = Math.max(0.0, 10.0 ** clamp(yLog, -0.5, 4.0) - 1.0);
      const ad = this._computeModelAd(m, cmpd);
      const q90 = Number(m.oof_residual_q90 ?? 1.645 * Number(m.scaffold_cv_metrics?.rmse ?? 0.55));
      const iv = computeRegressionInterval(yLog, q90, ad.tier);
      const loCl = Math.max(0.0, 10.0 ** clamp(iv.interval_90[0], -0.5, 4.0) - 1.0);
      const hiCl = Math.max(0.0, 10.0 ** clamp(iv.interval_90[1], -0.5, 4.0) - 1.0);
      out.clearance_hepatocyte_az = {
        clint_uL_min_1e6cells: roundN(clint, 2),
        log10_clint_plus1: roundN(yLog, 4),
        unit: "uL/min/10^6 cells",
        interval_90_clint: [roundN(loCl, 2), roundN(hiCl, 2)],
        interval_90_log: iv.interval_90,
        category: clint >= 50.0 ? "high" : clint >= 10.0 ? "moderate" : "low",
        model_type: m.model_type,
        scaffold_cv_r2: Number(m.scaffold_cv_metrics?.r2 ?? 0.0),
        scaffold_cv_rmse: Number(m.scaffold_cv_metrics?.rmse ?? 0.0),
        max_train_tanimoto: ad.maxSim,
        in_model_domain: ad.inDomain,
        ad_confidence_tier: ad.tier,
      };
    }
    return out;
  }

  computeOrganUnboundUM(exposure, accessFactors, organId) {
    if (exposure.dose_mg === null || exposure.dose_mg === undefined || exposure.systemic_cmax_unbound_uM === null) {
      return null;
    }
    const ivc = this.bundle.constants.ivive;
    if (organId === "organ-liver") {
      return Number(exposure.hepatic_portal_inlet_uM ?? exposure.systemic_cmax_unbound_uM);
    }
    if (organId === "organ-gi") {
      if (exposure.route === "oral") {
        const doseUmol = (Number(exposure.dose_mg) * 1000.0) / Math.max(Number(exposure.mw), 50.0);
        const qGut = Number(ivc.gut_enterocyte_blood_flow_l_per_h ?? 18.0);
        return (
          Number(exposure.fraction_unbound_plasma) *
          ((Number(exposure.fraction_absorbed_fa) * Number(ivc.default_ka_per_h) * doseUmol) / qGut)
        );
      }
      return Number(exposure.systemic_cmax_unbound_uM);
    }
    if (organId === "organ-brain") {
      return Number(exposure.systemic_cmax_unbound_uM) * Number(accessFactors.bbb_permeability ?? 1.0);
    }
    if (organId === "organ-kidney") {
      return Number(exposure.systemic_cmax_unbound_uM) * Number(accessFactors.renal_access ?? 1.0);
    }
    return Number(exposure.systemic_cmax_unbound_uM);
  }

  computeFractionalOccupancy(concUnboundUM, ic50UM, symbol) {
    const hergMult = Number(this.bundle.constants.ivive?.herg_safety_margin_multiplier ?? 30.0);
    const effectiveC = symbol === "hERG" ? hergMult * Number(concUnboundUM) : Number(concUnboundUM);
    if (effectiveC <= 0.0) return 0.0;
    return effectiveC / (effectiveC + Math.max(Number(ic50UM), 1e-6));
  }

  predictBroadToxicity(cmpd) {
    const result = {};
    const flags = [];

    if (this._layerBCompiled.ames) {
      const m = this._layerBCompiled.ames;
      const { prob, foldProbs } = this._evalCompiledClassifierProb(m, cmpd);
      const thr = Number(m.threshold ?? 0.55);
      const ad = this._computeModelAd(m, cmpd);
      const positive = prob >= thr && ad.inDomain;
      const ece = Number(m.scaffold_cv_metrics?.ece ?? 0.1);
      const unc = computeClassifierUncertainty(foldProbs, ad.tier, ece);
      result.ames = {
        probability: roundN(prob, 4),
        threshold: roundN(thr, 4),
        positive,
        model_type: m.model_type,
        scaffold_cv_roc_auc: Number(m.scaffold_cv_metrics?.roc_auc ?? 0.0),
        scaffold_cv_ece: roundN(ece, 4),
        max_train_tanimoto: ad.maxSim,
        in_model_domain: ad.inDomain,
        ad_confidence_tier: ad.tier,
        ...unc,
      };
      if (positive) flags.push(`Ames mutagenicity alert (p=${prob.toFixed(2)}, ${ad.tier})`);
    }

    if (this._layerBCompiled.ld50_zhu) {
      const m = this._layerBCompiled.ld50_zhu;
      const negLog = this._evalCompiledRegressor(m, cmpd);
      const mw = Math.max(Number(cmpd.descriptors.mw ?? 200.0), 16.0);
      const ld50 = (10.0 ** (-negLog)) * mw * 1000.0;
      const [ghsClass, ghsLabel] = ghsClassFromLd50(ld50);
      const ad = this._computeModelAd(m, cmpd);
      const rmse = Number(m.scaffold_cv_metrics?.rmse ?? 0.72);
      const q90 = Number(m.oof_residual_q90 ?? 1.645 * rmse);
      const iv = computeRegressionInterval(negLog, q90, ad.tier);
      const ld50Lo = (10.0 ** (-iv.interval_90[1])) * mw * 1000.0;
      const ld50Hi = (10.0 ** (-iv.interval_90[0])) * mw * 1000.0;
      const severeAcute = (ghsClass <= 2 && ad.inDomain) || (ghsClass === 3 && ad.tier === "high_confidence");
      result.ld50 = {
        neg_log10_mol_kg: roundN(negLog, 4),
        ld50_mg_kg: roundN(ld50, 1),
        ld50_interval_90_mg_kg: [roundN(ld50Lo, 1), roundN(ld50Hi, 1)],
        ghs_class: ghsClass,
        ghs_label: ghsLabel,
        acute_toxic_flag: severeAcute,
        model_type: m.model_type,
        scaffold_cv_r2: Number(m.scaffold_cv_metrics?.r2 ?? 0.0),
        scaffold_cv_spearman: Number(m.scaffold_cv_metrics?.spearman ?? 0.0),
        max_train_tanimoto: ad.maxSim,
        in_model_domain: ad.inDomain,
        ad_confidence_tier: ad.tier,
      };
      if (severeAcute) flags.push(`Acute oral toxicity GHS-${ghsClass} (LD50~${Math.round(ld50)} mg/kg, ${ad.tier})`);
    }

    if (this._layerBCompiled.clintox) {
      const m = this._layerBCompiled.clintox;
      const { prob, foldProbs } = this._evalCompiledClassifierProb(m, cmpd);
      const thr = Math.max(0.45, Number(m.threshold ?? 0.50));
      const ad = this._computeModelAd(m, cmpd);
      const positive = prob >= thr && ad.inDomain;
      const ece = Number(m.scaffold_cv_metrics?.ece ?? 0.1);
      const unc = computeClassifierUncertainty(foldProbs, ad.tier, ece);
      result.clintox = {
        probability: roundN(prob, 4),
        threshold: roundN(thr, 4),
        positive,
        model_type: m.model_type,
        scaffold_cv_roc_auc: Number(m.scaffold_cv_metrics?.roc_auc ?? 0.0),
        scaffold_cv_ece: roundN(ece, 4),
        max_train_tanimoto: ad.maxSim,
        in_model_domain: ad.inDomain,
        ad_confidence_tier: ad.tier,
        ...unc,
      };
      if (positive) flags.push(`FDA clinical toxicity alert (ClinTox p=${prob.toFixed(2)}, ${ad.tier})`);
    }

    result.has_broad_toxicity_flag = flags.length > 0;
    result.flags = flags;
    return result;
  }

  detectBioactivationAlerts(cmpd) {
    if (!cmpd.applicability_domain.in_domain) return [];
    const mol = this.rdkit.get_mol(cmpd.canonical_smiles);
    if (!mol || !mol.is_valid()) {
      if (mol) mol.delete();
      return [];
    }
    const alerts = [];
    try {
      for (const rule of this._bioactivationCompiled) {
        if (hasSubstructMatch(mol, rule.qmol)) {
          alerts.push({
            alert_id: rule.alert_id,
            name: rule.name,
            reactive_metabolite: rule.reactive_metabolite,
            primary_enzymes: [...rule.primary_enzymes],
            target_organs: { ...rule.target_organs },
            mechanism_note: rule.mechanism_note,
            literature_reference: rule.literature_reference,
            data_status: rule.data_status,
          });
        }
      }
    } finally {
      mol.delete();
    }
    return alerts;
  }

  _isPolyolOrSugar(cmpd) {
    const mol = this.rdkit.get_mol(cmpd.canonical_smiles);
    if (!mol || !mol.is_valid()) {
      if (mol) mol.delete();
      return false;
    }
    try {
      const ohCount = countSubstructMatches(mol, this._ohPatternQmol);
      return (
        ohCount >= 3 &&
        Number(cmpd.descriptors.tpsa ?? 0.0) >= 90.0 &&
        Number(cmpd.descriptors.logp ?? 0.0) < -1.0
      );
    } finally {
      mol.delete();
    }
  }

  simulatePhase1Metabolites(cmpd, { max_generations = 1, max_metabolites = 6, min_probability = 0.15 } = {}) {
    if (!cmpd.applicability_domain.in_domain) return [];
    const parentSmiles = cmpd.canonical_smiles;
    const parentHa = Number(cmpd.descriptors.heavy_atoms ?? 0);
    const minNonAlertHa = Math.max(3, Math.ceil(0.35 * parentHa));

    const bestBySmiles = new Map();
    const queue = [{ cmpd, gen: 0, probSoFar: 1.0, pathway: [] }];

    while (queue.length > 0) {
      const { cmpd: currentCmpd, gen, probSoFar, pathway } = queue.shift();
      if (gen >= max_generations) continue;

      const skipAlcoholOx = this._isPolyolOrSugar(currentCmpd);
      const nextGen = gen + 1;
      const curMol = this.rdkit.get_mol(currentCmpd.canonical_smiles);
      if (!curMol || !curMol.is_valid()) {
        if (curMol) curMol.delete();
        continue;
      }

      try {
        for (const rule of this._phase1Compiled) {
          if (rule.rule_id === "primary_alcohol_oxidation" && skipAlcoholOx) continue;
          const childProb = roundN(probSoFar * rule.empirical_probability, 4);
          if (childProb < min_probability) continue;

          const products = runSingleProductReaction(rule.rxn, curMol, this.rdkit);
          for (const rawSmi of products) {
            let metStd;
            try {
              metStd = this.standardizeSmiles(rawSmi);
            } catch {
              continue;
            }
            const metSmiles = metStd.canonical_smiles;
            if (metSmiles === parentSmiles || metSmiles === currentCmpd.canonical_smiles) continue;
            if (!metStd.applicability_domain.in_domain) continue;

            const alerts = this.detectBioactivationAlerts(metStd);
            const metHa = Number(metStd.descriptors.heavy_atoms ?? 0);
            if (metHa < minNonAlertHa && alerts.length === 0) continue;

            const newPathway = [...pathway, rule.rule_id];
            const prev = bestBySmiles.get(metSmiles);
            const tupleLessOrEqual = (a, b) => {
              if (a[0] !== b[0]) return a[0] > b[0];
              if (a[1] !== b[1]) return a[1] > b[1];
              return a[2] > b[2];
            };
            if (
              !prev ||
              tupleLessOrEqual(
                [childProb, -nextGen, -rule.rule_id.length],
                [prev.prob, -prev.gen, -prev.rule.rule_id.length]
              )
            ) {
              bestBySmiles.set(metSmiles, {
                prob: childProb,
                gen: nextGen,
                rule,
                pathway: newPathway,
                metStd,
              });
              if (nextGen < max_generations) {
                queue.push({ cmpd: metStd, gen: nextGen, probSoFar: childProb, pathway: newPathway });
              }
            }
          }
        }
      } finally {
        curMol.delete();
      }
    }

    const ranked = Array.from(bestBySmiles.values())
      .sort((a, b) => {
        if (b.prob !== a.prob) return b.prob - a.prob;
        if (a.gen !== b.gen) return a.gen - b.gen;
        const bHa = Number(b.metStd.descriptors.heavy_atoms ?? 0);
        const aHa = Number(a.metStd.descriptors.heavy_atoms ?? 0);
        if (bHa !== aHa) return bHa - aHa;
        return a.metStd.canonical_smiles.localeCompare(b.metStd.canonical_smiles);
      })
      .slice(0, max_metabolites);

    return ranked.map((item, idx) => {
      const metName = `${cmpd.name} [M${idx + 1}: ${item.rule.rule_id}]`;
      const namedStd = { ...item.metStd, name: metName };
      return {
        parent_name: cmpd.name,
        parent_smiles: parentSmiles,
        metabolite_name: metName,
        canonical_smiles: namedStd.canonical_smiles,
        rule_id: item.rule.rule_id,
        rule_name: item.rule.name,
        primary_enzymes: [...item.rule.primary_enzymes],
        generation: item.gen,
        formation_probability: item.prob,
        pathway: item.pathway,
        compound: namedStd,
        data_status: item.rule.data_status,
      };
    });
  }

  assessPhase2Conjugation(cmpd, { inhibited_enzymes = {}, capacity_scale = 1.0, dose_mg = null } = {}) {
    if (!cmpd.applicability_domain.in_domain) {
      return {
        canonical_smiles: cmpd.canonical_smiles,
        matched_rules: [],
        conjugation_types: [],
        primary_enzymes: [],
        impaired_enzymes: [],
        has_saturable_pathway: false,
        has_potentially_reactive_conjugate: false,
        raw_detoxification_capacity: 0.0,
        capped_detoxification_capacity: 0.0,
        retention_factor: 1.0,
      };
    }

    const skipAliphaticOh = this._isPolyolOrSugar(cmpd);
    const mol = this.rdkit.get_mol(cmpd.canonical_smiles);
    if (!mol || !mol.is_valid()) {
      if (mol) mol.delete();
      throw new Error(`Invalid standardized SMILES in Phase II: ${cmpd.canonical_smiles}`);
    }

    const matched = [];
    const enzymesSeen = [];
    const impairedSeen = [];
    let survival = 1.0;
    const hasDose = dose_mg !== null && dose_mg !== undefined && Number(dose_mg) > 0.0;
    const unsat = hasDose
      ? 1.0 / (1.0 + Number(dose_mg) / this.bundle.constants.phase2_saturation_km_mg)
      : null;

    try {
      for (const rule of this._phase2Compiled) {
        if (rule.rule_id === "aliphatic_alcohol_o_glucuronidation" && skipAliphaticOh) continue;
        if (!hasSubstructMatch(mol, rule.qmol)) continue;

        matched.push(rule);
        for (const enz of rule.primary_enzymes) {
          if (!enzymesSeen.includes(enz)) enzymesSeen.push(enz);
        }

        const inhVals = rule.primary_enzymes
          .filter((enz) => Object.prototype.hasOwnProperty.call(inhibited_enzymes, enz))
          .map((enz) => Number(inhibited_enzymes[enz]));

        let eff = rule.detoxification_factor;
        if (inhVals.length > 0) {
          const maxInh = clamp(Math.max(...inhVals), 0.0, 1.0);
          eff = rule.detoxification_factor * (1.0 - maxInh);
          for (const enz of rule.primary_enzymes) {
            if (Object.prototype.hasOwnProperty.call(inhibited_enzymes, enz) && !impairedSeen.includes(enz)) {
              impairedSeen.push(enz);
            }
          }
        }
        if (unsat !== null) {
          const doseMult = rule.is_saturable ? 1.60 * unsat : 1.40 * (0.45 + 0.55 * unsat);
          eff = clamp(eff * doseMult, 0.0, 1.0);
        }
        survival *= 1.0 - clamp(eff, 0.0, 1.0);
      }
    } finally {
      mol.delete();
    }

    const rawCapacity = clamp(1.0 - survival, 0.0, 1.0);
    const scale = clamp(Number(capacity_scale), 0.0, 1.0);
    const effectiveMaxAttenuation =
      unsat !== null
        ? 0.65 * unsat + 0.25 * (1.0 - unsat)
        : this.bundle.constants.max_phase2_attenuation;
    const cappedCapacity = Math.min(effectiveMaxAttenuation, rawCapacity) * scale;
    const retention = clamp(1.0 - cappedCapacity, 0.0, 1.0);

    const conjTypes = [];
    for (const r of matched) {
      if (!conjTypes.includes(r.conjugation_type)) conjTypes.push(r.conjugation_type);
    }

    return {
      canonical_smiles: cmpd.canonical_smiles,
      matched_rules: matched.map((r) => r.rule_id),
      conjugation_types: conjTypes,
      primary_enzymes: enzymesSeen,
      impaired_enzymes: impairedSeen,
      has_saturable_pathway: matched.some((r) => r.is_saturable),
      has_potentially_reactive_conjugate: matched.some((r) => r.is_potentially_reactive_conjugate),
      raw_detoxification_capacity: roundN(rawCapacity, 4),
      capped_detoxification_capacity: roundN(cappedCapacity, 4),
      retention_factor: roundN(retention, 4),
    };
  }

  _effectiveEnzymeOrgans(symbol, baseOrgans, state) {
    const clinicalMults = this.bundle.constants.target_clinical_hazard_weights?.[symbol];
    const floors = state.organ_weight_floors?.[symbol];
    if (!clinicalMults && !floors) return { ...baseOrgans };
    const merged = {};
    const allOids = new Set([
      ...Object.keys(baseOrgans || {}),
      ...(floors ? Object.keys(floors) : []),
    ]);
    for (const organId of allOids) {
      let baseVal = Number(baseOrgans?.[organId] ?? 0.0);
      if (clinicalMults && Object.prototype.hasOwnProperty.call(clinicalMults, organId)) {
        baseVal *= Number(clinicalMults[organId]);
      }
      baseVal = Math.max(0.0, Math.min(1.0, baseVal));
      const floorVal = floors ? Number(floors[organId] ?? 0.0) : 0.0;
      merged[organId] = roundN(Math.max(0.0, Math.min(1.0, Math.max(baseVal, floorVal))), 4);
    }
    return merged;
  }

  _effectiveAdmeFactor(admet, admeGate, useAdmeGates, state) {
    if (!useAdmeGates) return 1.0;
    const base = Number(admet.access_factors[admeGate]);
    const mult = Number(state.adme_gate_multipliers?.[admeGate] ?? 1.0);
    return Math.min(1.0, base * mult);
  }

  _actionWeight(role, action) {
    const c = this.bundle.constants;
    if (role === "biotransformation") {
      if (action === "substrate") return c.substrate_baseline_weight;
      if (action === "inducer") return c.inducer_baseline_weight;
      if (action === "inhibitor") return c.biotransformation_inhibitor_baseline_weight;
    }
    return 1.0;
  }

  _scaleForOrgan(exposure, organId) {
    if (exposure.dose_mg === null || exposure.dose_mg === undefined) return 1.0;
    const comp = ORGAN_EXPOSURE_COMPARTMENT[organId] || "systemic";
    return Number(exposure.organ_scales[comp] ?? exposure.organ_scales.systemic);
  }

  _scoreCompoundOnEnzyme({ cmpd, idx, enz, admet, effectiveUseQsar, similarityThreshold, qsarThreshold = null, outQsarAd = null }) {
    const symbol = enz.symbol;
    const refLigands = enz.reference_ligands || [];
    const matches = [];
    for (const lig of refLigands) {
      const sim = roundN(tanimotoU32(cmpd.fpWords, lig.fpU32), 4);
      if (sim >= similarityThreshold) {
        matches.push({
          action: String(lig.action),
          similarity: sim,
          ligand_name: String(lig.name || lig.canonical_smiles),
          ligand_smiles: String(lig.canonical_smiles || lig.smiles),
          data_status: String(lig.data_status || "mock_seed"),
        });
      }
    }
    matches.sort((a, b) => (b.similarity !== a.similarity ? b.similarity - a.similarity : a.ligand_name.localeCompare(b.ligand_name)));

    const bestByAction = {};
    const qsarModel = this._qsarCompiled[symbol];
    const qsarActive = effectiveUseQsar && Boolean(qsarModel);

    if (qsarActive) {
      let bestProbeInhSim = 0.0;
      for (const match of matches) {
        if (match.action === "inhibitor") {
          if (match.data_status === "fda_probe_curated" && match.similarity > bestProbeInhSim) {
            bestProbeInhSim = match.similarity;
          }
          continue;
        }
        if (!bestByAction[match.action]) {
          bestByAction[match.action] = {
            compound_idx: idx,
            compound_name: cmpd.name,
            canonical_smiles: cmpd.canonical_smiles,
            action: match.action,
            affinity_score: match.similarity,
            matched_ligand: match.ligand_name,
            matched_ligand_smiles: match.ligand_smiles,
            source_method: "ecfp4_tanimoto",
            data_status: match.data_status,
            ad_confidence_tier: "reference_similarity",
            ad_confidence_weight: 1.0,
          };
        }
      }

      const qsarPred = this.predictQsarInhibitor(symbol, cmpd);
      if (outQsarAd !== null) outQsarAd[symbol] = qsarPred;
      const activeThreshold =
        qsarThreshold === null || qsarThreshold === undefined
          ? Number(qsarPred.threshold ?? this.bundle.constants.default_qsar_threshold)
          : qsarThreshold;
      const nearExactProbe = bestProbeInhSim >= 0.85;
      const qsarHit = qsarPred.in_model_domain && qsarPred.probability >= activeThreshold;
      if (qsarHit || nearExactProbe) {
        const affinity = nearExactProbe ? Math.max(qsarPred.probability, bestProbeInhSim) : qsarPred.probability;
        bestByAction.inhibitor = {
          compound_idx: idx,
          compound_name: cmpd.name,
          canonical_smiles: cmpd.canonical_smiles,
          action: "inhibitor",
          affinity_score: affinity,
          decision_threshold: roundN(activeThreshold, 4),
          max_train_tanimoto: qsarPred.max_train_tanimoto,
          ad_confidence_tier: nearExactProbe ? "high_confidence" : qsarPred.ad_confidence_tier,
          ad_confidence_weight: nearExactProbe ? 1.0 : qsarPred.ad_confidence_weight,
          matched_ligand: `QSAR:${qsarPred.model_type} (CV-AUC=${qsarPred.scaffold_cv_roc_auc.toFixed(2)}, maxSim=${qsarPred.max_train_tanimoto.toFixed(2)}, thr=${activeThreshold.toFixed(2)})`,
          matched_ligand_smiles: "",
          source_method: nearExactProbe ? "qsar_classifier+fda_probe" : "qsar_classifier",
          data_status: "chembl_qsar_model",
        };
      }
    } else {
      for (const match of matches) {
        if (!bestByAction[match.action]) {
          bestByAction[match.action] = {
            compound_idx: idx,
            compound_name: cmpd.name,
            canonical_smiles: cmpd.canonical_smiles,
            action: match.action,
            affinity_score: match.similarity,
            matched_ligand: match.ligand_name,
            matched_ligand_smiles: match.ligand_smiles,
            source_method: "ecfp4_tanimoto",
            data_status: match.data_status,
            ad_confidence_tier: "reference_similarity",
            ad_confidence_weight: 1.0,
          };
        }
      }
    }

    if (symbol === "AChE") {
      const mol = this.rdkit.get_mol(cmpd.canonical_smiles);
      try {
        if (mol && mol.is_valid() && hasSubstructMatch(mol, this._opOxonQmol)) {
          const existingInh = bestByAction.inhibitor;
          if (!existingInh || Number(existingInh.affinity_score ?? 0) < 0.85) {
            bestByAction.inhibitor = {
              compound_idx: idx,
              compound_name: cmpd.name,
              canonical_smiles: cmpd.canonical_smiles,
              action: "inhibitor",
              affinity_score: 0.85,
              matched_ligand: "OP-oxon Ser203 phosphorylator (P=O aryl triester)",
              matched_ligand_smiles: "",
              source_method: "covalent_warhead_smarts",
              data_status: "mechanistic_covalent_rule",
              ad_confidence_tier: "high_confidence",
              ad_confidence_weight: 1.0,
            };
          }
        }
      } finally {
        if (mol) mol.delete();
      }
    }

    return bestByAction;
  }

  evaluate(
    inputs,
    {
      strict = false,
      use_adme_gates = true,
      use_qsar = true,
      simulate_metabolites = true,
      simulate_phase2 = true,
      physiological_state = "healthy_basal",
      default_dose_mg = null,
      default_route = "oral",
      similarity_threshold = null,
      qsar_threshold = null,
      max_metabolites_per_compound = 6,
    } = {}
  ) {
    const c = this.bundle.constants;
    const simThreshold = similarity_threshold ?? c.default_similarity_threshold;
    const activeState = this.bundle.physiological_states[physiological_state];
    if (!activeState) {
      throw new Error(`Unsupported physiological_state '${physiological_state}'.`);
    }
    const defaultRouteNorm = normalizeRoute(default_route);
    if (default_dose_mg !== null && default_dose_mg !== undefined && Number(default_dose_mg) <= 0.0) {
      throw new Error(`default_dose_mg must be positive, got '${default_dose_mg}'.`);
    }

    const validCompounds = [];
    const invalidEntries = [];
    const validDosingSpecs = [];

    inputs.forEach((rawItem, rawIdx) => {
      let itemDose = default_dose_mg === null || default_dose_mg === undefined ? null : Number(default_dose_mg);
      let itemRoute = defaultRouteNorm;
      let rawName = null;
      let rawSmiles = "";

      if (typeof rawItem === "string") {
        rawSmiles = rawItem;
      } else if (Array.isArray(rawItem)) {
        rawName = rawItem[0];
        rawSmiles = rawItem[1];
      } else if (rawItem && typeof rawItem === "object") {
        rawName = rawItem.name ?? null;
        rawSmiles = rawItem.smiles ?? "";
        if (rawItem.dose_mg !== null && rawItem.dose_mg !== undefined && rawItem.dose_mg !== "") {
          itemDose = Number(rawItem.dose_mg);
        }
        if (rawItem.route !== null && rawItem.route !== undefined && rawItem.route !== "") {
          itemRoute = normalizeRoute(rawItem.route);
        }
      }

      const fallbackName = `Compound ${rawIdx + 1}`;
      const chosenName = rawName !== null && String(rawName).trim() ? String(rawName).trim() : fallbackName;
      try {
        const cmpd = this.standardizeSmiles(rawSmiles, chosenName);
        validCompounds.push(cmpd);
        validDosingSpecs.push([itemDose, itemRoute]);
      } catch (err) {
        const inv = { name: chosenName, input_smiles: String(rawSmiles), error: err.message };
        if (strict) throw err;
        invalidEntries.push(inv);
      }
    });

    const inDomainCompounds = [];
    const inDomainDosing = [];
    const outOfDomainEntries = [];
    const applicabilityDomainWarnings = [];

    validCompounds.forEach((cmpd, idx) => {
      if (cmpd.applicability_domain.in_domain) {
        inDomainCompounds.push(cmpd);
        inDomainDosing.push(validDosingSpecs[idx]);
      } else {
        const reasons = cmpd.applicability_domain.reasons || [];
        outOfDomainEntries.push(this._compoundPublicDict(cmpd));
        applicabilityDomainWarnings.push(
          `${cmpd.name} (${cmpd.canonical_smiles}) excluded from scoring: ${reasons.join("; ")}`
        );
      }
    });

    const admetByIdx = {};
    const exposureByIdx = {};
    const bioactivationByIdx = {};
    const qsarAdByIdx = {};
    const stereochemistryWarnings = [];

    inDomainCompounds.forEach((cmpd, idx) => {
      const admet = this.predictAdmetFallback(cmpd);
      admetByIdx[idx] = admet;
      exposureByIdx[idx] = this.estimateIviveExposure(cmpd, admet, {
        dose_mg: inDomainDosing[idx][0],
        route: inDomainDosing[idx][1],
        physiological_state: activeState.state_id,
      });
      bioactivationByIdx[idx] = this.detectBioactivationAlerts(cmpd);
      qsarAdByIdx[idx] = {};
      if (cmpd.stereochemistry.has_unassigned_stereocenters) {
        stereochemistryWarnings.push(
          `${cmpd.name} (${cmpd.canonical_smiles}) contains ${cmpd.stereochemistry.unassigned_centers} unassigned chiral center(s) out of ${cmpd.stereochemistry.chiral_centers_total}; consider explicit R/S stereoisomers.`
        );
      }
    });

    const organsMeta = this.bundle.subgraph.organs;
    const organContributions = {};
    for (const organId of Object.keys(organsMeta)) {
      organContributions[organId] = [];
    }

    const compoundHits = [];
    const mixtureInteractions = [];
    const parentHitsByIdx = {};
    const parentAffinityLookup = new Map();
    for (let i = 0; i < inDomainCompounds.length; i++) {
      parentHitsByIdx[i] = {};
    }

    for (const enz of this._enzymes) {
      const symbol = enz.symbol;
      const role = enz.role;
      const uniprotId = enz.uniprot_id;
      const enzOrgans = this._effectiveEnzymeOrgans(symbol, enz.organs, activeState);
      const clearanceMult =
        role === "biotransformation"
          ? Number(activeState.clearance_vulnerability_multipliers?.[symbol] ?? 1.0)
          : 1.0;

      const perEnzymeHits = {};
      inDomainCompounds.forEach((cmpd, idx) => {
        const bestByAction = this._scoreCompoundOnEnzyme({
          cmpd,
          idx,
          enz,
          admet: admetByIdx[idx],
          effectiveUseQsar: use_qsar,
          similarityThreshold: simThreshold,
          qsarThreshold: qsar_threshold,
          outQsarAd: qsarAdByIdx[idx],
        });

        if (Object.keys(bestByAction).length > 0) {
          perEnzymeHits[idx] = bestByAction;
          parentHitsByIdx[idx][symbol] = bestByAction;
        }

        const admet = admetByIdx[idx];
        const parentExp = exposureByIdx[idx];
        for (const [action, hit] of Object.entries(bestByAction)) {
          parentAffinityLookup.set(`${idx}|${symbol}|${action}`, Number(hit.affinity_score));
          const pic50Pred =
            use_qsar && action === "inhibitor" && String(hit.source_method || "").includes("qsar_classifier")
              ? this.predictPic50(symbol, cmpd)
              : null;

          const hitRecord = {
            compound: cmpd.name,
            canonical_smiles: cmpd.canonical_smiles,
            enzyme: symbol,
            uniprot_id: uniprotId,
            role,
            action,
            affinity_score: roundN(hit.affinity_score, 4),
            matched_ligand: hit.matched_ligand,
            source_method: hit.source_method,
            data_status: hit.data_status,
            ad_confidence_tier: hit.ad_confidence_tier || "reference_similarity",
            ad_confidence_weight: hit.ad_confidence_weight ?? 1.0,
          };
          if (pic50Pred) {
            hitRecord.predicted_pic50 = pic50Pred.pic50;
            hitRecord.predicted_ic50_uM = pic50Pred.ic50_uM;
          }
          compoundHits.push(hitRecord);

          let actionWeight = this._actionWeight(role, action);
          if (role === "biotransformation" && action === "substrate") {
            actionWeight *= clearanceMult;
          }
          const adConfWeight = Number(hit.ad_confidence_weight ?? 1.0);
          const cox1Cap = Number(c.monotherapy_cox1_caution_cap ?? 0.55);
          let maxThetaHit = null;
          for (const [organId, tissueWeight] of Object.entries(enzOrgans)) {
            const admeGate = organsMeta[organId].adme_gate;
            const admeFactor = this._effectiveAdmeFactor(admet, admeGate, use_adme_gates, activeState);
            const organMult = Number(activeState.organ_risk_multipliers?.[`${symbol}:${organId}`] ?? 1.0);
            const iviveScale = this._scaleForOrgan(parentExp, organId);
            const organCU =
              pic50Pred && parentExp.dose_mg !== null
                ? this.computeOrganUnboundUM(parentExp, admet.access_factors, organId)
                : null;
            let thetaVal = null;
            let score;
            if (pic50Pred && organCU !== null) {
              thetaVal = this.computeFractionalOccupancy(organCU, pic50Pred.ic50_uM, symbol);
              maxThetaHit = maxThetaHit === null ? thetaVal : Math.max(maxThetaHit, thetaVal);
              score = thetaVal * actionWeight * Number(tissueWeight) * organMult * adConfWeight;
              if (symbol === "COX-1") score = Math.min(cox1Cap, score);
            } else {
              score =
                hit.affinity_score *
                actionWeight *
                Number(tissueWeight) *
                admeFactor *
                organMult *
                iviveScale *
                adConfWeight;
              if (symbol === "COX-1" && parentExp.dose_mg !== null) score = Math.min(cox1Cap, score);
            }

            const contribObj = {
              rule: "single_compound_enzyme_perturbation",
              compounds: [cmpd.name],
              canonical_smiles: [cmpd.canonical_smiles],
              enzyme: symbol,
              uniprot_id: uniprotId,
              enzyme_role: role,
              mechanism: action,
              matched_ligand: hit.matched_ligand,
              affinity_score: roundN(hit.affinity_score, 4),
              action_weight: roundN(actionWeight, 4),
              tissue_weight: roundN(tissueWeight, 4),
              adme_gate: admeGate,
              adme_factor: roundN(admeFactor, 4),
              ivive_scale: roundN(iviveScale, 4),
              ad_confidence_tier: hit.ad_confidence_tier || "reference_similarity",
              ad_confidence_weight: roundN(adConfWeight, 4),
              contribution: roundN(Math.min(1.0, score), 4),
              source_method: hit.source_method,
              data_status: hit.data_status,
            };
            if (pic50Pred) {
              contribObj.predicted_pic50 = pic50Pred.pic50;
              contribObj.predicted_ic50_uM = pic50Pred.ic50_uM;
            }
            if (organCU !== null && thetaVal !== null) {
              contribObj.organ_unbound_uM = roundN(organCU, 4);
              contribObj.fractional_occupancy = roundN(thetaVal, 4);
            }
            organContributions[organId].push(contribObj);
          }
          if (maxThetaHit !== null) {
            hit.max_fractional_occupancy = roundN(maxThetaHit, 4);
          }
        }
      });

      if (inDomainCompounds.length >= 2 && Object.keys(perEnzymeHits).length >= 2) {
        this._applyMixtureRules({
          enz,
          enzOrgans,
          perEnzymeHits,
          inDomainCompounds,
          admetByIdx,
          bioactivationByIdx,
          organsMeta,
          organContributions,
          mixtureInteractions,
          useAdmeGates: use_adme_gates,
          activeState,
          exposureByIdx,
        });
      }
    }

    const inhibitedPhase2For = (targetIdx) => {
      const inhibited = {};
      const inhibitorSources = {};
      for (let otherIdx = 0; otherIdx < inDomainCompounds.length; otherIdx++) {
        if (otherIdx === targetIdx) continue;
        const ugtInh = parentHitsByIdx[otherIdx]?.UGT1A1?.inhibitor;
        if (ugtInh) {
          const ugtAdw = Number(ugtInh.ad_confidence_weight ?? 1.0);
          if (ugtAdw < c.min_mixture_ad_confidence_weight) continue;
          const effAff = Number(ugtInh.affinity_score) * ugtAdw;
          if (effAff > (inhibited.UGT1A1 ?? -1.0)) {
            inhibited.UGT1A1 = effAff;
            inhibitorSources.UGT1A1 = [otherIdx, effAff];
          }
        }
      }
      return { inhibited, inhibitorSources };
    };

    const phase2ByIdx = {};
    inDomainCompounds.forEach((cmpd, idx) => {
      const { inhibited: inhibitedMap, inhibitorSources: inhSources } = inhibitedPhase2For(idx);
      const p2 = simulate_phase2
        ? this.assessPhase2Conjugation(cmpd, {
            inhibited_enzymes: inhibitedMap,
            capacity_scale: activeState.phase2_capacity_scale,
            dose_mg: exposureByIdx[idx].dose_mg,
          })
        : {
            canonical_smiles: cmpd.canonical_smiles,
            matched_rules: [],
            conjugation_types: [],
            primary_enzymes: [],
            impaired_enzymes: [],
            has_saturable_pathway: false,
            has_potentially_reactive_conjugate: false,
            raw_detoxification_capacity: 0.0,
            capped_detoxification_capacity: 0.0,
            retention_factor: 1.0,
          };
      phase2ByIdx[idx] = p2;

      const admet = admetByIdx[idx];
      const parentExp = exposureByIdx[idx];
      for (const alert of bioactivationByIdx[idx]) {
        for (const [organId, severity] of Object.entries(alert.target_organs)) {
          if (!organsMeta[organId]) continue;
          const admeGate = organsMeta[organId].adme_gate;
          const admeFactor = this._effectiveAdmeFactor(admet, admeGate, use_adme_gates, activeState);
          const iviveScale = this._scaleForOrgan(parentExp, organId);
          const diliMult = organId === "organ-liver" ? parentExp.dili_dose_burden_multiplier : 1.0;
          const contrib = Math.min(
            1.0,
            Number(severity) * p2.retention_factor * admeFactor * iviveScale * diliMult
          );
          organContributions[organId].push({
            rule: "reactive_metabolite_bioactivation",
            compounds: [cmpd.name],
            canonical_smiles: [cmpd.canonical_smiles],
            enzyme: alert.primary_enzymes.join(", ") || "DIRECT_ELECTROPHILE",
            uniprot_id: "N/A",
            enzyme_role: "bioactivation",
            mechanism: alert.reactive_metabolite,
            matched_ligand: alert.alert_id,
            affinity_score: roundN(severity, 4),
            action_weight: roundN(p2.retention_factor, 4),
            phase2_retention_factor: roundN(p2.retention_factor, 4),
            tissue_weight: 1.0,
            adme_gate: admeGate,
            adme_factor: roundN(admeFactor, 4),
            ivive_scale: roundN(iviveScale * diliMult, 4),
            contribution: roundN(contrib, 4),
            source_method: "smarts_bioactivation",
            data_status: alert.data_status,
          });
        }
      }

      if (simulate_phase2 && p2.impaired_enzymes.length > 0 && bioactivationByIdx[idx].length > 0) {
        for (const enzSym of p2.impaired_enzymes) {
          const [inhIdx, inhAff] = inhSources[enzSym];
          const inhCmpd = inDomainCompounds[inhIdx];
          const alertIds = bioactivationByIdx[idx].map((a) => a.alert_id);
          const hepaticAdme = use_adme_gates
            ? Math.sqrt(
                this._effectiveAdmeFactor(admetByIdx[inhIdx], "hepatic_access", use_adme_gates, activeState) *
                  this._effectiveAdmeFactor(admet, "hepatic_access", use_adme_gates, activeState)
              )
            : 1.0;
          const pairHepaticIvive = Math.sqrt(
            this._scaleForOrgan(exposureByIdx[inhIdx], "organ-liver") *
              this._scaleForOrgan(parentExp, "organ-liver")
          );
          const impairScore = Math.min(1.0, inhAff * c.phase2_impairment_weight * hepaticAdme * pairHepaticIvive);

          mixtureInteractions.push({
            type: "phase2_conjugation_impairment",
            rule: "mixture_phase2_conjugation_impairment",
            enzyme: enzSym,
            uniprot_id: enzSym === "UGT1A1" ? "P22309" : "N/A",
            inhibitor_compound: inhCmpd.name,
            inhibitor_smiles: inhCmpd.canonical_smiles,
            inhibitor_similarity: roundN(inhAff, 4),
            substrate_compound: cmpd.name,
            substrate_smiles: cmpd.canonical_smiles,
            bioactivation_alert_ids: alertIds,
            affected_organs: ["organ-liver"],
            severity_index: roundN(impairScore, 4),
            rationale: `${inhCmpd.name} inhibits ${enzSym}, impairing Phase II conjugation of ${cmpd.name} (${alertIds.join(", ")}) and increasing reactive-intermediate retention.`,
            data_status: "literature_phase2_smarts",
          });
          organContributions["organ-liver"].push({
            rule: "mixture_phase2_conjugation_impairment",
            compounds: [inhCmpd.name, cmpd.name],
            canonical_smiles: [inhCmpd.canonical_smiles, cmpd.canonical_smiles],
            enzyme: enzSym,
            uniprot_id: enzSym === "UGT1A1" ? "P22309" : "N/A",
            enzyme_role: "phase2_conjugation",
            mechanism: "phase2_detoxification_impairment",
            matched_ligand: `${enzSym} + ${alertIds.join(", ")}`,
            affinity_score: roundN(inhAff, 4),
            action_weight: c.phase2_impairment_weight,
            tissue_weight: 1.0,
            adme_gate: "hepatic_access",
            adme_factor: roundN(hepaticAdme, 4),
            ivive_scale: roundN(pairHepaticIvive, 4),
            contribution: roundN(impairScore, 4),
            source_method: "phase2_impairment_rule",
            data_status: "literature_phase2_smarts",
          });
        }
      }
    });

    const metabolitesOutput = [];
    const metaboliteHits = [];
    let metaboliteBioactivationCount = 0;
    let metaboliteActivationHitCount = 0;
    const simulatedRecordsByParent = {};
    for (let i = 0; i < inDomainCompounds.length; i++) {
      simulatedRecordsByParent[i] = [];
    }

    if (simulate_metabolites) {
      inDomainCompounds.forEach((parentCmpd, parentIdx) => {
        const parentAlertIds = new Set(bioactivationByIdx[parentIdx].map((a) => a.alert_id));
        const parentPrecursorEnzymes = new Set();
        for (const alert of bioactivationByIdx[parentIdx]) {
          for (const enz of alert.primary_enzymes || []) {
            parentPrecursorEnzymes.add(enz);
          }
        }
        const { inhibited: inhibitedForParent, inhibitorSources: inhSourcesForParent } = inhibitedPhase2For(parentIdx);
        const simulated = this.simulatePhase1Metabolites(parentCmpd, {
          max_generations: 1,
          max_metabolites: max_metabolites_per_compound,
        });

        simulated.forEach((met, metIdx) => {
          const metAdmet = this.predictAdmetFallback(met.compound);
          const metAlerts = this.detectBioactivationAlerts(met.compound);
          const newAlerts = metAlerts.filter((a) => !parentAlertIds.has(a.alert_id));
          metaboliteBioactivationCount += newAlerts.length;

          const metPhase2 = simulate_phase2
            ? this.assessPhase2Conjugation(met.compound, {
                inhibited_enzymes: inhibitedForParent,
                capacity_scale: activeState.phase2_capacity_scale,
                dose_mg: exposureByIdx[parentIdx].dose_mg,
              })
            : {
                canonical_smiles: met.canonical_smiles,
                matched_rules: [],
                conjugation_types: [],
                primary_enzymes: [],
                impaired_enzymes: [],
                has_saturable_pathway: false,
                has_potentially_reactive_conjugate: false,
                raw_detoxification_capacity: 0.0,
                capped_detoxification_capacity: 0.0,
                retention_factor: 1.0,
              };

          const parentExp = exposureByIdx[parentIdx];
          const isCoveredByParentPrecursor = (met.primary_enzymes || []).some((enz) =>
            parentPrecursorEnzymes.has(enz)
          );
          if (!isCoveredByParentPrecursor) {
            for (const alert of newAlerts) {
              for (const [organId, severity] of Object.entries(alert.target_organs)) {
                if (!organsMeta[organId]) continue;
                const admeGate = organsMeta[organId].adme_gate;
                const admeFactor = this._effectiveAdmeFactor(metAdmet, admeGate, use_adme_gates, activeState);
                const iviveScale = this._scaleForOrgan(parentExp, organId);
                const diliMult = organId === "organ-liver" ? parentExp.dili_dose_burden_multiplier : 1.0;
                const effWeight = roundN(
                  met.formation_probability * c.metabolite_bioactivation_weight * metPhase2.retention_factor,
                  4
                );
                const contrib = Math.min(
                  1.0,
                  Number(severity) * effWeight * admeFactor * iviveScale * diliMult
                );
                organContributions[organId].push({
                  rule: "phase1_metabolite_bioactivation",
                  compounds: [`${met.parent_name} -> ${met.rule_id}`],
                  canonical_smiles: [met.canonical_smiles],
                  enzyme: met.primary_enzymes.join(", ") || "PHASE1_METABOLISM",
                  uniprot_id: "N/A",
                  enzyme_role: "bioactivation",
                  mechanism: alert.reactive_metabolite,
                  matched_ligand: alert.alert_id,
                  affinity_score: roundN(severity, 4),
                  action_weight: effWeight,
                  phase2_retention_factor: roundN(metPhase2.retention_factor, 4),
                  tissue_weight: 1.0,
                  adme_gate: admeGate,
                  adme_factor: roundN(admeFactor, 4),
                  ivive_scale: roundN(iviveScale * diliMult, 4),
                  contribution: roundN(contrib, 4),
                  source_method: "phase1_metabolite_smarts",
                  data_status: met.data_status,
                });
              }
            }
          }

          const novelActivations = [];
          const novelOrGainedHits = new Map();
          for (const enz of this._enzymes) {
            const symbol = enz.symbol;
            const role = enz.role;
            const uniprotId = enz.uniprot_id;
            const enzOrgans = this._effectiveEnzymeOrgans(symbol, enz.organs, activeState);
            const clearanceMult =
              role === "biotransformation"
                ? Number(activeState.clearance_vulnerability_multipliers?.[symbol] ?? 1.0)
                : 1.0;

            const metByAction = this._scoreCompoundOnEnzyme({
              cmpd: met.compound,
              idx: metIdx,
              enz,
              admet: metAdmet,
              effectiveUseQsar: use_qsar,
              similarityThreshold: simThreshold,
              qsarThreshold: qsar_threshold,
            });
            for (const action of Object.keys(metByAction).sort()) {
              const hit = metByAction[action];
              const parentAff = parentAffinityLookup.get(`${parentIdx}|${symbol}|${action}`);
              const isNovel = parentAff === undefined;
              const isPotencyGain = parentAff !== undefined && hit.affinity_score >= parentAff + 0.02;
              if (isNovel || isPotencyGain) {
                metaboliteActivationHitCount += 1;
                novelActivations.push(`${symbol} (${action})`);
                novelOrGainedHits.set(`${symbol}|${action}`, {
                  hit,
                  enzyme: symbol,
                  role,
                  uniprot_id: uniprotId,
                  enzOrgans,
                  isNovel,
                });
              }

              metaboliteHits.push({
                parent_compound: met.parent_name,
                metabolite_name: met.metabolite_name,
                canonical_smiles: met.canonical_smiles,
                rule_id: met.rule_id,
                formation_probability: met.formation_probability,
                enzyme: symbol,
                uniprot_id: uniprotId,
                role,
                action,
                affinity_score: roundN(hit.affinity_score, 4),
                matched_ligand: hit.matched_ligand,
                source_method: hit.source_method,
                data_status: hit.data_status,
                is_novel_activation: isNovel,
              });

              if (isNovel || isPotencyGain) {
                let baseActionWeight = this._actionWeight(role, action);
                if (role === "biotransformation" && action === "substrate") baseActionWeight *= clearanceMult;
                const effMetWeight = baseActionWeight * met.formation_probability * c.metabolite_enzyme_weight;
                const adConfWeight = Number(hit.ad_confidence_weight ?? 1.0);
                const metPic50Pred =
                  use_qsar &&
                  action === "inhibitor" &&
                  String(hit.source_method || "").includes("qsar_classifier") &&
                  parentExp.dose_mg !== null
                    ? this.predictPic50(symbol, met.compound)
                    : null;
                let maxMetTheta = null;
                for (const [organId, tissueWeight] of Object.entries(enzOrgans)) {
                  const admeGate = organsMeta[organId].adme_gate;
                  const admeFactor = this._effectiveAdmeFactor(metAdmet, admeGate, use_adme_gates, activeState);
                  const organMult = Number(activeState.organ_risk_multipliers?.[`${symbol}:${organId}`] ?? 1.0);
                  const iviveScale = this._scaleForOrgan(parentExp, organId);
                  const metCU = metPic50Pred
                    ? this.computeOrganUnboundUM(parentExp, metAdmet.access_factors, organId)
                    : null;
                  let metTheta = null;
                  let score;
                  if (metPic50Pred && metCU !== null) {
                    metTheta = this.computeFractionalOccupancy(metCU, metPic50Pred.ic50_uM, symbol);
                    maxMetTheta = maxMetTheta === null ? metTheta : Math.max(maxMetTheta, metTheta);
                    score = metTheta * effMetWeight * Number(tissueWeight) * organMult * adConfWeight;
                  } else {
                    score =
                      hit.affinity_score *
                      effMetWeight *
                      Number(tissueWeight) *
                      admeFactor *
                      organMult *
                      iviveScale *
                      adConfWeight;
                  }

                  const metContrib = {
                    rule: "phase1_metabolite_enzyme_perturbation",
                    compounds: [`${met.parent_name} -> ${met.rule_id}`],
                    canonical_smiles: [met.canonical_smiles],
                    enzyme: symbol,
                    uniprot_id: uniprotId,
                    enzyme_role: role,
                    mechanism: `metabolite_${action}`,
                    matched_ligand: hit.matched_ligand,
                    affinity_score: roundN(hit.affinity_score, 4),
                    action_weight: roundN(effMetWeight, 4),
                    tissue_weight: roundN(tissueWeight, 4),
                    adme_gate: admeGate,
                    adme_factor: roundN(admeFactor, 4),
                    ivive_scale: roundN(iviveScale, 4),
                    ad_confidence_tier: hit.ad_confidence_tier || "reference_similarity",
                    ad_confidence_weight: roundN(adConfWeight, 4),
                    contribution: roundN(Math.min(1.0, score), 4),
                    source_method: `phase1_metabolite+${hit.source_method}`,
                    data_status: hit.data_status,
                  };
                  if (metPic50Pred && metCU !== null && metTheta !== null) {
                    metContrib.predicted_pic50 = metPic50Pred.pic50;
                    metContrib.predicted_ic50_uM = metPic50Pred.ic50_uM;
                    metContrib.organ_unbound_uM = roundN(metCU, 4);
                    metContrib.fractional_occupancy = roundN(metTheta, 4);
                  }
                  organContributions[organId].push(metContrib);
                }
                if (maxMetTheta !== null) {
                  hit.max_fractional_occupancy = roundN(maxMetTheta, 4);
                }
              }
            }
          }

          simulatedRecordsByParent[parentIdx].push({
            met,
            metAdmet,
            metPhase2,
            newAlerts,
            novelOrGainedHits,
            inhibitedSources: inhSourcesForParent,
          });

          metabolitesOutput.push({
            parent_name: met.parent_name,
            parent_smiles: met.parent_smiles,
            metabolite_name: met.metabolite_name,
            canonical_smiles: met.canonical_smiles,
            rule_id: met.rule_id,
            rule_name: met.rule_name,
            primary_enzymes: [...met.primary_enzymes],
            generation: met.generation,
            formation_probability: roundN(met.formation_probability, 4),
            pathway: [...met.pathway],
            descriptors: { ...met.compound.descriptors },
            bioactivation_alerts: metAlerts,
            new_bioactivation_alert_ids: newAlerts.map((a) => a.alert_id),
            novel_enzyme_activations: novelActivations,
            phase2_conjugation: metPhase2,
            data_status: met.data_status,
          });
        });
      });

      if (inDomainCompounds.length >= 2) {
        this._applyMetaboliteMixtureRules({
          inDomainCompounds,
          admetByIdx,
          parentHitsByIdx,
          simulatedRecordsByParent,
          organsMeta,
          organContributions,
          mixtureInteractions,
          useAdmeGates: use_adme_gates,
          simulatePhase2: simulate_phase2,
          activeState,
          exposureByIdx,
        });
      }
    }

    const organsOutput = {};
    for (const [organId, meta] of Object.entries(organsMeta)) {
      const contribs = organContributions[organId].slice().sort((a, b) => {
        if (b.contribution !== a.contribution) return b.contribution - a.contribution;
        if (a.enzyme !== b.enzyme) return a.enzyme.localeCompare(b.enzyme);
        if (a.rule !== b.rule) return a.rule.localeCompare(b.rule);
        return a.canonical_smiles.join(",").localeCompare(b.canonical_smiles.join(","));
      });
      const organScore = combineRisksWithFloor(
        contribs.map((x) => x.contribution),
        Number(c.noise_floor_contribution ?? 0.10)
      );
      organsOutput[organId] = {
        organ_id: organId,
        label: meta.label,
        physiological_system: meta.physiological_system,
        adme_gate: meta.adme_gate,
        score: organScore,
        alert_level: classifyAlert(organScore, c.alert_thresholds),
        contribution_count: contribs.length,
        contributions: contribs,
      };
    }

    mixtureInteractions.sort((a, b) => {
      if (a.type !== b.type) return a.type.localeCompare(b.type);
      if (a.enzyme !== b.enzyme) return a.enzyme.localeCompare(b.enzyme);
      const oa = (a.affected_organs || []).join(",");
      const ob = (b.affected_organs || []).join(",");
      if (oa !== ob) return oa.localeCompare(ob);
      const sa = String(a.inhibitor_smiles ?? a.inducer_smiles ?? "");
      const sb = String(b.inhibitor_smiles ?? b.inducer_smiles ?? "");
      if (sa !== sb) return sa.localeCompare(sb);
      const ta = String(a.substrate_smiles ?? a.metabolite_smiles ?? "");
      const tb = String(b.substrate_smiles ?? b.metabolite_smiles ?? "");
      if (ta !== tb) return ta.localeCompare(tb);
      return (a.canonical_smiles || []).join(",").localeCompare((b.canonical_smiles || []).join(","));
    });

    compoundHits.sort((a, b) => {
      if (b.affinity_score !== a.affinity_score) return b.affinity_score - a.affinity_score;
      if (a.enzyme !== b.enzyme) return a.enzyme.localeCompare(b.enzyme);
      if (a.canonical_smiles !== b.canonical_smiles) return a.canonical_smiles.localeCompare(b.canonical_smiles);
      return a.action.localeCompare(b.action);
    });

    metaboliteHits.sort((a, b) => {
      const sb = b.affinity_score * b.formation_probability;
      const sa = a.affinity_score * a.formation_probability;
      if (sb !== sa) return sb - sa;
      if (a.enzyme !== b.enzyme) return a.enzyme.localeCompare(b.enzyme);
      if (a.canonical_smiles !== b.canonical_smiles) return a.canonical_smiles.localeCompare(b.canonical_smiles);
      return a.action.localeCompare(b.action);
    });

    const highestOrganId = Object.keys(organsOutput).reduce((best, oid) => {
      if (organsOutput[oid].score > organsOutput[best].score) return oid;
      if (organsOutput[oid].score === organsOutput[best].score && oid > best) return oid;
      return best;
    }, Object.keys(organsOutput)[0]);
    const maxOrganScore = organsOutput[highestOrganId].score;

    const modelAdSummaries = {};
    const modelAdWarnings = [];
    inDomainCompounds.forEach((cmpd, idx) => {
      const adMap = qsarAdByIdx[idx];
      const adEntries = Object.entries(adMap);
      let bestTarget = null;
      let maxSimPanel = 0.0;
      let highTargets = [];
      let borderTargets = [];
      let oodTargets = [];
      let overallTier = "qsar_disabled";

      if (adEntries.length > 0) {
        adEntries.sort((a, b) => {
          const d = Number(a[1].max_train_tanimoto ?? 0) - Number(b[1].max_train_tanimoto ?? 0);
          if (d !== 0) return d;
          return a[0].localeCompare(b[0]);
        });
        const best = adEntries[adEntries.length - 1];
        bestTarget = best[0];
        maxSimPanel = Number(best[1].max_train_tanimoto);
        highTargets = adEntries.filter(([, v]) => v.ad_confidence_tier === "high_confidence").map(([t]) => t).sort();
        borderTargets = adEntries.filter(([, v]) => v.ad_confidence_tier === "borderline_extrapolation").map(([t]) => t).sort();
        oodTargets = adEntries.filter(([, v]) => v.ad_confidence_tier === "out_of_domain").map(([t]) => t).sort();
        overallTier = classifyAdConfidence(
          maxSimPanel,
          adEntries.some(([, v]) => Boolean(v.in_descriptor_box ?? true)),
          c.default_qsar_high_confidence_tanimoto
        );
        if (overallTier !== "high_confidence") {
          modelAdWarnings.push(
            `${cmpd.name} has novelty/extrapolation tier '${overallTier}' across the ChEMBL QSAR panel (nearest training Tanimoto=${maxSimPanel.toFixed(2)} on ${bestTarget}, < ${c.default_qsar_high_confidence_tanimoto.toFixed(2)}); interpret ML target scores cautiously and rely on structural alerts.`
          );
        }
      }

      modelAdSummaries[idx] = {
        overall_tier: overallTier,
        max_tanimoto_across_panel: roundN(maxSimPanel, 4),
        nearest_target: bestTarget,
        high_confidence_targets: highTargets,
        borderline_targets: borderTargets,
        out_of_domain_targets: oodTargets,
      };
    });

    const broadToxByIdx = {};
    const coreAdmeByIdx = {};
    inDomainCompounds.forEach((cmpd, idx) => {
      broadToxByIdx[idx] = this.predictBroadToxicity(cmpd);
      coreAdmeByIdx[idx] = this.predictCoreAdme(cmpd);
    });

    const compoundsOutput = inDomainCompounds.map((cmpd, idx) => ({
      ...this._compoundPublicDict(cmpd),
      stereochemistry: cmpd.stereochemistry,
      admet: admetByIdx[idx],
      ivive_exposure: exposureByIdx[idx],
      bioactivation_alerts: bioactivationByIdx[idx],
      medicinal_chemistry_alerts: [],
      model_ad_summary: modelAdSummaries[idx],
      phase2_conjugation: phase2ByIdx[idx],
      broad_toxicity: broadToxByIdx[idx],
      adme_properties: coreAdmeByIdx[idx],
    }));

    const conflictCount = mixtureInteractions.filter((m) =>
      ["biotransformation_conflict", "metabolite_biotransformation_conflict"].includes(m.type)
    ).length;
    const sharedCount = mixtureInteractions.filter((m) =>
      ["shared_pathway_accumulation", "metabolite_shared_pathway_accumulation"].includes(m.type)
    ).length;
    const inductionCount = mixtureInteractions.filter((m) =>
      [
        "metabolic_induction_clearance",
        "bioactivation_induction_synergy",
        "metabolite_bioactivation_induction_synergy",
      ].includes(m.type)
    ).length;
    const metaboliteMixtureCount = mixtureInteractions.filter((m) =>
      [
        "metabolite_bioactivation_induction_synergy",
        "metabolite_biotransformation_conflict",
        "metabolite_shared_pathway_accumulation",
        "phase2_conjugation_impairment",
      ].includes(m.type)
    ).length;
    const phase2PathwayCount = Object.values(phase2ByIdx).reduce(
      (sum, p2) => sum + p2.matched_rules.length,
      0
    );
    const bioactivationCount = Object.values(bioactivationByIdx).reduce(
      (sum, arr) => sum + arr.length,
      0
    );
    const broadToxAlertCount = Object.values(broadToxByIdx).filter((bt) => bt.has_broad_toxicity_flag).length;
    const amesPosCount = Object.values(broadToxByIdx).filter((bt) => bt.ames?.positive).length;
    const ghsToxicCount = Object.values(broadToxByIdx).filter((bt) => bt.ld50?.acute_toxic_flag).length;
    const clintoxPosCount = Object.values(broadToxByIdx).filter((bt) => bt.clintox?.positive).length;
    const epistemicStatus =
      maxOrganScore >= 0.50 || broadToxAlertCount > 0
        ? "high_concern_alert"
        : maxOrganScore >= 0.25 || bioactivationCount + metaboliteBioactivationCount > 0
        ? "moderate_panel_signal"
        : "no_panel_signal_unverified";

    return {
      engine_version: this.bundle.engine_version,
      data_status: this.bundle.subgraph._metadata.data_status,
      admet_backend: "rdkit_fallback",
      use_adme_gates,
      use_qsar,
      simulate_metabolites,
      simulate_phase2,
      physiological_state: activeState,
      dosing_applied: Object.values(exposureByIdx).some((exp) => exp.dose_mg !== null),
      default_route: defaultRouteNorm,
      qsar_models_loaded: Object.keys(this._qsarCompiled).length,
      pic50_models_loaded: Object.keys(this._pic50Compiled).length,
      layer_b_endpoints_loaded: Object.keys(this._layerBCompiled).length,
      layer_c_endpoints_loaded: Object.keys(this._layerCCompiled).length,
      similarity_threshold: simThreshold,
      compound_count: validCompounds.length,
      in_domain_count: inDomainCompounds.length,
      is_mixture: inDomainCompounds.length >= 2,
      compounds: compoundsOutput,
      metabolites: metabolitesOutput,
      out_of_domain_compounds: outOfDomainEntries,
      applicability_domain_warnings: applicabilityDomainWarnings,
      model_ad_warnings: modelAdWarnings,
      stereochemistry_warnings: stereochemistryWarnings,
      invalid_inputs: invalidEntries,
      compound_hits: compoundHits,
      metabolite_hits: metaboliteHits,
      mixture_interactions: mixtureInteractions,
      organs: organsOutput,
      summary: {
        physiological_state_id: activeState.state_id,
        panel_target_count: this._enzymes.length,
        highest_risk_organ: highestOrganId,
        highest_risk_organ_label: organsOutput[highestOrganId].label,
        max_organ_score: maxOrganScore,
        overall_alert_level: classifyAlert(maxOrganScore, c.alert_thresholds),
        epistemic_status: epistemicStatus,
        broad_toxicity_alert_count: broadToxAlertCount,
        ames_positive_count: amesPosCount,
        ghs_acute_toxic_count: ghsToxicCount,
        clintox_positive_count: clintoxPosCount,
        conflict_count: conflictCount,
        shared_pathway_count: sharedCount,
        induction_interaction_count: inductionCount,
        metabolite_mixture_interaction_count: metaboliteMixtureCount,
        phase2_conjugation_pathway_count: phase2PathwayCount,
        out_of_domain_count: outOfDomainEntries.length,
        unassigned_stereocenter_count: compoundsOutput.filter((x) => x.stereochemistry.has_unassigned_stereocenters).length,
        bioactivation_alert_count: bioactivationCount,
        medicinal_chemistry_alert_count: 0,
        borderline_or_ood_model_count: Object.values(modelAdSummaries).filter((s) =>
          ["borderline_extrapolation", "out_of_domain"].includes(s.overall_tier)
        ).length,
        simulated_metabolite_count: metabolitesOutput.length,
        metabolite_bioactivation_count: metaboliteBioactivationCount,
        metabolite_activation_hit_count: metaboliteActivationHitCount,
      },
    };
  }

  _compoundPublicDict(cmpd) {
    return {
      name: cmpd.name,
      input_smiles: cmpd.input_smiles,
      canonical_smiles: cmpd.canonical_smiles,
      descriptors: { ...cmpd.descriptors },
      lipinski_violations: cmpd.lipinski_violations,
      applicability_domain: { ...cmpd.applicability_domain },
    };
  }

  _applyMixtureRules({
    enz,
    enzOrgans,
    perEnzymeHits,
    inDomainCompounds,
    admetByIdx,
    bioactivationByIdx,
    organsMeta,
    organContributions,
    mixtureInteractions,
    useAdmeGates,
    activeState,
    exposureByIdx,
  }) {
    const c = this.bundle.constants;
    const symbol = enz.symbol;
    const role = enz.role;
    const uniprotId = enz.uniprot_id;
    const affectedOrgans = Object.keys(enzOrgans).sort();
    const clearanceMult =
      role === "biotransformation"
        ? Number(activeState.clearance_vulnerability_multipliers?.[symbol] ?? 1.0)
        : 1.0;

    if (role === "biotransformation") {
      const inhibitorIdxs = Object.entries(perEnzymeHits)
        .filter(([, acts]) => Boolean(acts.inhibitor))
        .map(([k]) => Number(k));
      const substrateIdxs = Object.entries(perEnzymeHits)
        .filter(([, acts]) => Boolean(acts.substrate))
        .map(([k]) => Number(k));
      const inducerIdxs = Object.entries(perEnzymeHits)
        .filter(([, acts]) => Boolean(acts.inducer))
        .map(([k]) => Number(k));

      for (const inhIdx of inhibitorIdxs) {
        for (const subIdx of substrateIdxs) {
          if (inhIdx === subIdx) continue;
          const inhHit = perEnzymeHits[inhIdx].inhibitor;
          const subHit = perEnzymeHits[subIdx].substrate;
          const inhAdw = Number(inhHit.ad_confidence_weight ?? 1.0);
          const subAdw = Number(subHit.ad_confidence_weight ?? 1.0);
          if (inhAdw < c.min_mixture_ad_confidence_weight || subAdw < c.min_mixture_ad_confidence_weight) continue;
          const pairAdw = Math.sqrt(inhAdw * subAdw);
          const inhCmpd = inDomainCompounds[inhIdx];
          const subCmpd = inDomainCompounds[subIdx];
          const severityBase = inhHit.affinity_score * subHit.affinity_score * clearanceMult * pairAdw;

          mixtureInteractions.push({
            type: "biotransformation_conflict",
            rule: "mixture_biotransformation_conflict",
            enzyme: symbol,
            uniprot_id: uniprotId,
            inhibitor_compound: inhCmpd.name,
            inhibitor_smiles: inhCmpd.canonical_smiles,
            inhibitor_similarity: roundN(inhHit.affinity_score, 4),
            substrate_compound: subCmpd.name,
            substrate_smiles: subCmpd.canonical_smiles,
            substrate_similarity: roundN(subHit.affinity_score, 4),
            ad_confidence_weight: roundN(pairAdw, 4),
            affected_organs: affectedOrgans,
            severity_index: roundN(Math.min(1.0, severityBase * c.conflict_impact_weight), 4),
            rationale: `${inhCmpd.name} shows ${symbol} inhibition affinity while ${subCmpd.name} matches a ${symbol} substrate, elevating metabolic clearance conflict risk.`,
            data_status: enz.data_status || "mock_seed",
          });

          for (const [organId, tissueWeight] of Object.entries(enzOrgans)) {
            const admeGate = organsMeta[organId].adme_gate;
            const pairAdme = useAdmeGates
              ? Math.sqrt(
                  this._effectiveAdmeFactor(admetByIdx[inhIdx], admeGate, useAdmeGates, activeState) *
                    this._effectiveAdmeFactor(admetByIdx[subIdx], admeGate, useAdmeGates, activeState)
                )
              : 1.0;
            const organMult = Number(activeState.organ_risk_multipliers?.[`${symbol}:${organId}`] ?? 1.0);
            const pairIvive = Math.sqrt(
              this._scaleForOrgan(exposureByIdx[inhIdx], organId) *
                this._scaleForOrgan(exposureByIdx[subIdx], organId)
            );
            const boost = Math.min(
              1.0,
              severityBase * Number(tissueWeight) * pairAdme * c.conflict_impact_weight * organMult * pairIvive
            );
            organContributions[organId].push({
              rule: "mixture_biotransformation_conflict",
              compounds: [inhCmpd.name, subCmpd.name],
              canonical_smiles: [inhCmpd.canonical_smiles, subCmpd.canonical_smiles],
              enzyme: symbol,
              uniprot_id: uniprotId,
              enzyme_role: role,
              mechanism: "inhibitor_plus_substrate_conflict",
              matched_ligand: `${inhHit.matched_ligand} + ${subHit.matched_ligand}`,
              affinity_score: roundN(severityBase, 4),
              action_weight: c.conflict_impact_weight,
              tissue_weight: roundN(tissueWeight, 4),
              adme_gate: admeGate,
              adme_factor: roundN(pairAdme, 4),
              ivive_scale: roundN(pairIvive, 4),
              ad_confidence_weight: roundN(pairAdw, 4),
              contribution: roundN(boost, 4),
              source_method: "mixture_rule",
              data_status: enz.data_status || "mock_seed",
            });
          }
        }
      }

      for (const indIdx of inducerIdxs) {
        for (const subIdx of substrateIdxs) {
          if (indIdx === subIdx) continue;
          const indHit = perEnzymeHits[indIdx].inducer;
          const subHit = perEnzymeHits[subIdx].substrate;
          const indAdw = Number(indHit.ad_confidence_weight ?? 1.0);
          const subAdw = Number(subHit.ad_confidence_weight ?? 1.0);
          if (indAdw < c.min_mixture_ad_confidence_weight || subAdw < c.min_mixture_ad_confidence_weight) continue;
          const pairAdw = Math.sqrt(indAdw * subAdw);
          const indCmpd = inDomainCompounds[indIdx];
          const subCmpd = inDomainCompounds[subIdx];
          const matchingAlerts = bioactivationByIdx[subIdx].filter((a) => a.primary_enzymes.includes(symbol));
          const severityBase = indHit.affinity_score * subHit.affinity_score * pairAdw;

          let interactionType;
          let ruleName;
          let weight;
          let mechanismLabel;
          let alertIds;
          let rationale;
          if (matchingAlerts.length > 0) {
            interactionType = "bioactivation_induction_synergy";
            ruleName = "mixture_bioactivation_induction_synergy";
            weight = c.bioactivation_synergy_weight;
            mechanismLabel = "inducer_plus_bioactivated_substrate";
            alertIds = matchingAlerts.map((a) => a.alert_id);
            rationale = `${indCmpd.name} shows ${symbol} induction affinity while ${subCmpd.name} carries ${symbol}-mediated bioactivation alert(s) (${alertIds.join(", ")}), amplifying reactive metabolite generation.`;
          } else {
            interactionType = "metabolic_induction_clearance";
            ruleName = "mixture_metabolic_induction_clearance";
            weight = c.induction_clearance_weight;
            mechanismLabel = "inducer_plus_substrate_clearance_shift";
            alertIds = [];
            rationale = `${indCmpd.name} shows ${symbol} induction affinity while ${subCmpd.name} matches a ${symbol} substrate, accelerating metabolic clearance.`;
          }

          mixtureInteractions.push({
            type: interactionType,
            rule: ruleName,
            enzyme: symbol,
            uniprot_id: uniprotId,
            inducer_compound: indCmpd.name,
            inducer_smiles: indCmpd.canonical_smiles,
            inducer_similarity: roundN(indHit.affinity_score, 4),
            substrate_compound: subCmpd.name,
            substrate_smiles: subCmpd.canonical_smiles,
            substrate_similarity: roundN(subHit.affinity_score, 4),
            ad_confidence_weight: roundN(pairAdw, 4),
            bioactivation_alert_ids: alertIds,
            affected_organs: affectedOrgans,
            severity_index: roundN(Math.min(1.0, severityBase * weight), 4),
            rationale,
            data_status: enz.data_status || "mock_seed",
          });

          for (const [organId, tissueWeight] of Object.entries(enzOrgans)) {
            const admeGate = organsMeta[organId].adme_gate;
            const pairAdme = useAdmeGates
              ? Math.sqrt(
                  this._effectiveAdmeFactor(admetByIdx[indIdx], admeGate, useAdmeGates, activeState) *
                    this._effectiveAdmeFactor(admetByIdx[subIdx], admeGate, useAdmeGates, activeState)
                )
              : 1.0;
            const organMult = Number(activeState.organ_risk_multipliers?.[`${symbol}:${organId}`] ?? 1.0);
            const pairIvive = Math.sqrt(
              this._scaleForOrgan(exposureByIdx[indIdx], organId) *
                this._scaleForOrgan(exposureByIdx[subIdx], organId)
            );
            const boost = Math.min(
              1.0,
              severityBase * Number(tissueWeight) * pairAdme * weight * organMult * pairIvive
            );
            organContributions[organId].push({
              rule: ruleName,
              compounds: [indCmpd.name, subCmpd.name],
              canonical_smiles: [indCmpd.canonical_smiles, subCmpd.canonical_smiles],
              enzyme: symbol,
              uniprot_id: uniprotId,
              enzyme_role: role,
              mechanism: mechanismLabel,
              matched_ligand: `${indHit.matched_ligand} + ${subHit.matched_ligand}`,
              affinity_score: roundN(severityBase, 4),
              action_weight: weight,
              tissue_weight: roundN(tissueWeight, 4),
              adme_gate: admeGate,
              adme_factor: roundN(pairAdme, 4),
              ivive_scale: roundN(pairIvive, 4),
              ad_confidence_weight: roundN(pairAdw, 4),
              contribution: roundN(boost, 4),
              source_method: "mixture_rule",
              data_status: enz.data_status || "mock_seed",
            });
          }
        }
      }
    }

    const minOcc = Number(c.min_mixture_occupancy_threshold ?? 0.10);
    const activeEntries = [];
    for (const [idxStr, acts] of Object.entries(perEnzymeHits)) {
      const idx = Number(idxStr);
      let cand = null;
      if (acts.inhibitor) cand = acts.inhibitor;
      else if (role === "toxicity_target" && acts.substrate) cand = acts.substrate;
      if (cand && Number(cand.ad_confidence_weight ?? 1.0) >= c.min_mixture_ad_confidence_weight) {
        if (cand.max_fractional_occupancy !== undefined && cand.max_fractional_occupancy !== null && Number(cand.max_fractional_occupancy) < minOcc) {
          continue;
        }
        activeEntries.push([idx, cand]);
      }
    }

    if (activeEntries.length >= 2) {
      activeEntries.sort((a, b) =>
        inDomainCompounds[a[0]].canonical_smiles.localeCompare(inDomainCompounds[b[0]].canonical_smiles)
      );
      const meanAffinity = activeEntries.reduce((s, [, h]) => s + h.affinity_score, 0.0) / activeEntries.length;
      const adConfMean =
        activeEntries.reduce((s, [, h]) => s + Number(h.ad_confidence_weight ?? 1.0), 0.0) / activeEntries.length;
      const names = activeEntries.map(([idx]) => inDomainCompounds[idx].name);
      const smilesList = activeEntries.map(([idx]) => inDomainCompounds[idx].canonical_smiles);

      mixtureInteractions.push({
        type: "shared_pathway_accumulation",
        rule: "mixture_shared_pathway_accumulation",
        enzyme: symbol,
        uniprot_id: uniprotId,
        compounds: names,
        canonical_smiles: smilesList,
        mean_affinity: roundN(meanAffinity, 4),
        ad_confidence_weight: roundN(adConfMean, 4),
        affected_organs: affectedOrgans,
        rationale: `${activeEntries.length} mixture components converge on ${symbol} (${role}), accumulating pathway perturbation.`,
        data_status: enz.data_status || "mock_seed",
      });

      for (const [organId, tissueWeight] of Object.entries(enzOrgans)) {
        const admeGate = organsMeta[organId].adme_gate;
        const admeMean = useAdmeGates
          ? activeEntries.reduce(
              (s, [idx]) => s + this._effectiveAdmeFactor(admetByIdx[idx], admeGate, useAdmeGates, activeState),
              0.0
            ) / activeEntries.length
          : 1.0;
        const organMult = Number(activeState.organ_risk_multipliers?.[`${symbol}:${organId}`] ?? 1.0);
        const iviveMean =
          activeEntries.reduce((s, [idx]) => s + this._scaleForOrgan(exposureByIdx[idx], organId), 0.0) /
          activeEntries.length;
        const accum = Math.min(
          1.0,
          meanAffinity * Number(tissueWeight) * admeMean * c.convergent_pathway_weight * organMult * iviveMean * adConfMean
        );
        organContributions[organId].push({
          rule: "mixture_shared_pathway_accumulation",
          compounds: names,
          canonical_smiles: smilesList,
          enzyme: symbol,
          uniprot_id: uniprotId,
          enzyme_role: role,
          mechanism: "convergent_pathway_perturbation",
          matched_ligand: activeEntries.map(([, h]) => h.matched_ligand).join(", "),
          affinity_score: roundN(meanAffinity, 4),
          action_weight: c.convergent_pathway_weight,
          tissue_weight: roundN(tissueWeight, 4),
          adme_gate: admeGate,
          adme_factor: roundN(admeMean, 4),
          ivive_scale: roundN(iviveMean, 4),
          ad_confidence_weight: roundN(adConfMean, 4),
          contribution: roundN(accum, 4),
          source_method: "mixture_rule",
          data_status: enz.data_status || "mock_seed",
        });
      }
    }
  }

  _applyMetaboliteMixtureRules({
    inDomainCompounds,
    admetByIdx,
    parentHitsByIdx,
    simulatedRecordsByParent,
    organsMeta,
    organContributions,
    mixtureInteractions,
    useAdmeGates,
    simulatePhase2,
    activeState,
    exposureByIdx,
  }) {
    const c = this.bundle.constants;
    const enzymeMeta = Object.fromEntries(this._enzymes.map((e) => [e.symbol, e]));

    // Rule M1: Inducer parent + bioactivated Phase I metabolite synergy.
    for (const [indIdxStr, indEnzMap] of Object.entries(parentHitsByIdx)) {
      const indIdx = Number(indIdxStr);
      const indCmpd = inDomainCompounds[indIdx];
      for (const [symbol, acts] of Object.entries(indEnzMap)) {
        const enz = enzymeMeta[symbol];
        if (!enz || enz.role !== "biotransformation" || !acts.inducer) continue;
        const indHit = acts.inducer;
        const indAdw = Number(indHit.ad_confidence_weight ?? 1.0);
        if (indAdw < c.min_mixture_ad_confidence_weight) continue;
        const indAff = Number(indHit.affinity_score);

        for (const [subIdxStr, records] of Object.entries(simulatedRecordsByParent)) {
          const subIdx = Number(subIdxStr);
          if (subIdx === indIdx) continue;
          const subCmpd = inDomainCompounds[subIdx];
          for (const rec of records) {
            const { met, metAdmet, metPhase2, newAlerts } = rec;
            if (!newAlerts || newAlerts.length === 0) continue;
            const matchingAlerts = newAlerts.filter(
              (a) => met.primary_enzymes.includes(symbol) || a.primary_enzymes.includes(symbol)
            );
            if (matchingAlerts.length === 0) continue;

            const organMaxSev = {};
            for (const alert of matchingAlerts) {
              for (const [oid, sev] of Object.entries(alert.target_organs)) {
                if (organsMeta[oid]) organMaxSev[oid] = Math.max(organMaxSev[oid] ?? 0.0, Number(sev));
              }
            }
            const sevVals = Object.values(organMaxSev);
            if (sevVals.length === 0) continue;

            const maxSev = Math.max(...sevVals);
            const severityIdx = Math.min(
              1.0,
              indAff * indAdw * met.formation_probability * maxSev * c.bioactivation_synergy_weight * metPhase2.retention_factor
            );
            const alertIds = matchingAlerts.map((a) => a.alert_id);
            const affectedOrgans = Object.keys(organMaxSev).sort();

            mixtureInteractions.push({
              type: "metabolite_bioactivation_induction_synergy",
              rule: "mixture_metabolite_bioactivation_induction_synergy",
              enzyme: symbol,
              uniprot_id: enz.uniprot_id,
              inducer_compound: indCmpd.name,
              inducer_smiles: indCmpd.canonical_smiles,
              inducer_similarity: roundN(indAff, 4),
              ad_confidence_weight: roundN(indAdw, 4),
              substrate_compound: subCmpd.name,
              substrate_smiles: subCmpd.canonical_smiles,
              metabolite_name: met.metabolite_name,
              metabolite_smiles: met.canonical_smiles,
              formation_probability: met.formation_probability,
              bioactivation_alert_ids: alertIds,
              affected_organs: affectedOrgans,
              severity_index: roundN(severityIdx, 4),
              rationale: `${indCmpd.name} induces ${symbol}, accelerating ${subCmpd.name} conversion (${met.rule_id}) into reactive ${met.canonical_smiles} (${alertIds.join(", ")}).`,
              data_status: met.data_status,
            });

            for (const [organId, sev] of Object.entries(organMaxSev)) {
              const admeGate = organsMeta[organId].adme_gate;
              const pairAdme = useAdmeGates
                ? Math.sqrt(
                    this._effectiveAdmeFactor(admetByIdx[indIdx], admeGate, useAdmeGates, activeState) *
                      this._effectiveAdmeFactor(metAdmet, admeGate, useAdmeGates, activeState)
                  )
                : 1.0;
              const pairIvive = Math.sqrt(
                this._scaleForOrgan(exposureByIdx[indIdx], organId) *
                  this._scaleForOrgan(exposureByIdx[subIdx], organId)
              );
              const diliMult = organId === "organ-liver" ? exposureByIdx[subIdx].dili_dose_burden_multiplier : 1.0;
              const boost = Math.min(
                1.0,
                indAff *
                  indAdw *
                  met.formation_probability *
                  sev *
                  c.bioactivation_synergy_weight *
                  pairAdme *
                  metPhase2.retention_factor *
                  pairIvive *
                  diliMult
              );
              organContributions[organId].push({
                rule: "mixture_metabolite_bioactivation_induction_synergy",
                compounds: [indCmpd.name, `${subCmpd.name} -> ${met.rule_id}`],
                canonical_smiles: [indCmpd.canonical_smiles, met.canonical_smiles].sort(),
                enzyme: symbol,
                uniprot_id: enz.uniprot_id,
                enzyme_role: "bioactivation",
                mechanism: "inducer_plus_phase1_metabolite_bioactivation",
                matched_ligand: `${indHit.matched_ligand} + ${alertIds.join(", ")}`,
                affinity_score: roundN(indAff * sev, 4),
                action_weight: roundN(met.formation_probability * c.bioactivation_synergy_weight, 4),
                phase2_retention_factor: roundN(metPhase2.retention_factor, 4),
                tissue_weight: 1.0,
                adme_gate: admeGate,
                adme_factor: roundN(pairAdme, 4),
                ivive_scale: roundN(pairIvive * diliMult, 4),
                ad_confidence_weight: roundN(indAdw, 4),
                contribution: roundN(boost, 4),
                source_method: "metabolite_mixture_rule",
                data_status: met.data_status,
              });
            }
          }
        }
      }
    }

    // Rule M2: Metabolite-mediated biotransformation conflict.
    for (const [parentIdxStr, records] of Object.entries(simulatedRecordsByParent)) {
      const parentIdx = Number(parentIdxStr);
      const parentCmpd = inDomainCompounds[parentIdx];
      for (const rec of records) {
        const { met, metAdmet, novelOrGainedHits } = rec;
        for (const [key, hitInfo] of novelOrGainedHits.entries()) {
          const [symbol, metAction] = key.split("|");
          const enz = enzymeMeta[symbol];
          if (!enz || enz.role !== "biotransformation") continue;
          if (!["inhibitor", "substrate"].includes(metAction)) continue;

          const partnerAction = metAction === "inhibitor" ? "substrate" : "inhibitor";
          const metAff = Number(hitInfo.hit.affinity_score);
          const metAdw = Number(hitInfo.hit.ad_confidence_weight ?? 1.0);
          if (metAdw < c.min_mixture_ad_confidence_weight) continue;
          const enzOrgans = this._effectiveEnzymeOrgans(symbol, enz.organs, activeState);
          const affectedOrgans = Object.keys(enzOrgans).sort();
          const clearanceMult = Number(activeState.clearance_vulnerability_multipliers?.[symbol] ?? 1.0);

          for (const [otherIdxStr, otherEnzMap] of Object.entries(parentHitsByIdx)) {
            const otherIdx = Number(otherIdxStr);
            if (otherIdx === parentIdx) continue;
            const partnerHit = otherEnzMap[symbol]?.[partnerAction];
            if (!partnerHit) continue;
            const otherAdw = Number(partnerHit.ad_confidence_weight ?? 1.0);
            if (otherAdw < c.min_mixture_ad_confidence_weight) continue;
            const pairAdw = Math.sqrt(metAdw * otherAdw);
            const otherCmpd = inDomainCompounds[otherIdx];
            const otherAff = Number(partnerHit.affinity_score);
            const severityBase =
              metAff * otherAff * met.formation_probability * c.metabolite_mixture_weight * clearanceMult * pairAdw;

            const [inhName, inhSmi, inhAff, subName, subSmi, subAff] =
              metAction === "inhibitor"
                ? [met.metabolite_name, met.canonical_smiles, metAff, otherCmpd.name, otherCmpd.canonical_smiles, otherAff]
                : [otherCmpd.name, otherCmpd.canonical_smiles, otherAff, met.metabolite_name, met.canonical_smiles, metAff];

            mixtureInteractions.push({
              type: "metabolite_biotransformation_conflict",
              rule: "mixture_metabolite_biotransformation_conflict",
              enzyme: symbol,
              uniprot_id: enz.uniprot_id,
              parent_compound: parentCmpd.name,
              metabolite_name: met.metabolite_name,
              metabolite_smiles: met.canonical_smiles,
              formation_probability: met.formation_probability,
              inhibitor_compound: inhName,
              inhibitor_smiles: inhSmi,
              inhibitor_similarity: roundN(inhAff, 4),
              substrate_compound: subName,
              substrate_smiles: subSmi,
              substrate_similarity: roundN(subAff, 4),
              ad_confidence_weight: roundN(pairAdw, 4),
              affected_organs: affectedOrgans,
              severity_index: roundN(Math.min(1.0, severityBase * c.conflict_impact_weight), 4),
              rationale: `Phase I metabolite ${met.metabolite_name} (${metAction} on ${symbol}) conflicts with ${otherCmpd.name} (${partnerAction}).`,
              data_status: met.data_status,
            });

            for (const [organId, tissueWeight] of Object.entries(enzOrgans)) {
              const admeGate = organsMeta[organId].adme_gate;
              const pairAdme = useAdmeGates
                ? Math.sqrt(
                    this._effectiveAdmeFactor(metAdmet, admeGate, useAdmeGates, activeState) *
                      this._effectiveAdmeFactor(admetByIdx[otherIdx], admeGate, useAdmeGates, activeState)
                  )
                : 1.0;
              const organMult = Number(activeState.organ_risk_multipliers?.[`${symbol}:${organId}`] ?? 1.0);
              const pairIvive = Math.sqrt(
                this._scaleForOrgan(exposureByIdx[parentIdx], organId) *
                  this._scaleForOrgan(exposureByIdx[otherIdx], organId)
              );
              const boost = Math.min(
                1.0,
                severityBase * Number(tissueWeight) * pairAdme * c.conflict_impact_weight * organMult * pairIvive
              );
              organContributions[organId].push({
                rule: "mixture_metabolite_biotransformation_conflict",
                compounds: [`${parentCmpd.name} -> ${met.rule_id}`, otherCmpd.name],
                canonical_smiles: [met.canonical_smiles, otherCmpd.canonical_smiles].sort(),
                enzyme: symbol,
                uniprot_id: enz.role ? enz.uniprot_id : enz.uniprot_id,
                enzyme_role: enz.role,
                mechanism: "metabolite_inhibitor_plus_substrate_conflict",
                matched_ligand: `${hitInfo.hit.matched_ligand} + ${partnerHit.matched_ligand}`,
                affinity_score: roundN(metAff * otherAff, 4),
                action_weight: roundN(
                  met.formation_probability * c.metabolite_mixture_weight * c.conflict_impact_weight,
                  4
                ),
                tissue_weight: roundN(tissueWeight, 4),
                adme_gate: admeGate,
                adme_factor: roundN(pairAdme, 4),
                ivive_scale: roundN(pairIvive, 4),
                ad_confidence_weight: roundN(pairAdw, 4),
                contribution: roundN(boost, 4),
                source_method: "metabolite_mixture_rule",
                data_status: met.data_status,
              });
            }
          }
        }
      }
    }

    // Rule M3: Metabolite shared-pathway accumulation on toxicity targets.
    for (const [parentIdxStr, records] of Object.entries(simulatedRecordsByParent)) {
      const parentIdx = Number(parentIdxStr);
      const parentCmpd = inDomainCompounds[parentIdx];
      for (const rec of records) {
        const { met, metAdmet, novelOrGainedHits } = rec;
        for (const [key, hitInfo] of novelOrGainedHits.entries()) {
          const [symbol, metAction] = key.split("|");
          const enz = enzymeMeta[symbol];
          if (!enz || enz.role !== "toxicity_target") continue;
          if (!["inhibitor", "substrate"].includes(metAction)) continue;

          const metAff = Number(hitInfo.hit.affinity_score);
          const minOccM3 = Number(c.min_mixture_occupancy_threshold ?? 0.10);
          const metAdw = Number(hitInfo.hit.ad_confidence_weight ?? 1.0);
          if (metAdw < c.min_mixture_ad_confidence_weight) continue;
          if (hitInfo.hit.max_fractional_occupancy !== undefined && hitInfo.hit.max_fractional_occupancy !== null && Number(hitInfo.hit.max_fractional_occupancy) < minOccM3) {
            continue;
          }
          const enzOrgans = this._effectiveEnzymeOrgans(symbol, enz.organs, activeState);
          const affectedOrgans = Object.keys(enzOrgans).sort();

          for (const [otherIdxStr, otherEnzMap] of Object.entries(parentHitsByIdx)) {
            const otherIdx = Number(otherIdxStr);
            if (otherIdx === parentIdx) continue;
            const otherActs = otherEnzMap[symbol] || {};
            const otherHit = otherActs.inhibitor || otherActs.substrate;
            if (!otherHit) continue;
            const otherAdw = Number(otherHit.ad_confidence_weight ?? 1.0);
            if (otherAdw < c.min_mixture_ad_confidence_weight) continue;
            if (otherHit.max_fractional_occupancy !== undefined && otherHit.max_fractional_occupancy !== null && Number(otherHit.max_fractional_occupancy) < minOccM3) {
              continue;
            }
            const pairAdw = Math.sqrt(metAdw * otherAdw);
            const otherCmpd = inDomainCompounds[otherIdx];
            const otherAff = Number(otherHit.affinity_score);
            const meanAff = 0.5 * (metAff + otherAff);

            const pairSorted = [
              [met.canonical_smiles, `${parentCmpd.name} -> ${met.rule_id}`],
              [otherCmpd.canonical_smiles, otherCmpd.name],
            ].sort((a, b) => a[0].localeCompare(b[0]));
            const pairSmiles = pairSorted.map((x) => x[0]);
            const pairNames = pairSorted.map((x) => x[1]);

            mixtureInteractions.push({
              type: "metabolite_shared_pathway_accumulation",
              rule: "mixture_metabolite_shared_pathway_accumulation",
              enzyme: symbol,
              uniprot_id: enz.uniprot_id,
              parent_compound: parentCmpd.name,
              metabolite_name: met.metabolite_name,
              metabolite_smiles: met.canonical_smiles,
              formation_probability: met.formation_probability,
              compounds: pairNames,
              canonical_smiles: pairSmiles,
              mean_affinity: roundN(meanAff, 4),
              ad_confidence_weight: roundN(pairAdw, 4),
              affected_organs: affectedOrgans,
              rationale: `Phase I metabolite ${met.metabolite_name} converges with ${otherCmpd.name} on ${symbol} (${enz.role}).`,
              data_status: met.data_status,
            });

            for (const [organId, tissueWeight] of Object.entries(enzOrgans)) {
              const admeGate = organsMeta[organId].adme_gate;
              const admeMean = useAdmeGates
                ? 0.5 *
                  (this._effectiveAdmeFactor(metAdmet, admeGate, useAdmeGates, activeState) +
                    this._effectiveAdmeFactor(admetByIdx[otherIdx], admeGate, useAdmeGates, activeState))
                : 1.0;
              const effWeight =
                met.formation_probability * c.metabolite_mixture_weight * c.convergent_pathway_weight;
              const organMult = Number(activeState.organ_risk_multipliers?.[`${symbol}:${organId}`] ?? 1.0);
              const iviveMean =
                0.5 *
                (this._scaleForOrgan(exposureByIdx[parentIdx], organId) +
                  this._scaleForOrgan(exposureByIdx[otherIdx], organId));
              const accum = Math.min(
                1.0,
                meanAff * Number(tissueWeight) * admeMean * effWeight * organMult * iviveMean * pairAdw
              );
              organContributions[organId].push({
                rule: "mixture_metabolite_shared_pathway_accumulation",
                compounds: pairNames,
                canonical_smiles: pairSmiles,
                enzyme: symbol,
                uniprot_id: enz.uniprot_id,
                enzyme_role: enz.role,
                mechanism: "metabolite_convergent_pathway_perturbation",
                matched_ligand: `${hitInfo.hit.matched_ligand}, ${otherHit.matched_ligand}`,
                affinity_score: roundN(meanAff, 4),
                action_weight: roundN(effWeight, 4),
                tissue_weight: roundN(tissueWeight, 4),
                adme_gate: admeGate,
                adme_factor: roundN(admeMean, 4),
                ivive_scale: roundN(iviveMean, 4),
                ad_confidence_weight: roundN(pairAdw, 4),
                contribution: roundN(accum, 4),
                source_method: "metabolite_mixture_rule",
                data_status: met.data_status,
              });
            }
          }
        }
      }
    }

    // Rule M4: Phase II UGT1A1 impairment on bioactivated Phase I metabolites.
    if (simulatePhase2) {
      const seenImpairment = new Set();
      for (const [parentIdxStr, records] of Object.entries(simulatedRecordsByParent)) {
        const parentIdx = Number(parentIdxStr);
        const parentCmpd = inDomainCompounds[parentIdx];
        for (const rec of records) {
          const { met, metAdmet, metPhase2, newAlerts, inhibitedSources } = rec;
          if (!newAlerts || newAlerts.length === 0 || !metPhase2.impaired_enzymes.length) continue;

          for (const enzSym of metPhase2.impaired_enzymes) {
            const inhPair = inhibitedSources[enzSym];
            if (!inhPair) continue;
            const [inhIdx, inhAff] = inhPair;
            const dedupKey = `${inhIdx}|${parentIdx}|${met.canonical_smiles}`;
            if (seenImpairment.has(dedupKey)) continue;
            seenImpairment.add(dedupKey);

            const inhCmpd = inDomainCompounds[inhIdx];
            const alertIds = newAlerts.map((a) => a.alert_id);
            const hepaticAdme = useAdmeGates
              ? Math.sqrt(
                  this._effectiveAdmeFactor(admetByIdx[inhIdx], "hepatic_access", useAdmeGates, activeState) *
                    this._effectiveAdmeFactor(metAdmet, "hepatic_access", useAdmeGates, activeState)
                )
              : 1.0;
            const pairHepaticIvive = Math.sqrt(
              this._scaleForOrgan(exposureByIdx[inhIdx], "organ-liver") *
                this._scaleForOrgan(exposureByIdx[parentIdx], "organ-liver")
            );
            const impairScore = Math.min(
              1.0,
              inhAff * met.formation_probability * c.phase2_impairment_weight * hepaticAdme * pairHepaticIvive
            );
            mixtureInteractions.push({
              type: "phase2_conjugation_impairment",
              rule: "mixture_phase2_conjugation_impairment",
              enzyme: enzSym,
              uniprot_id: enzSym === "UGT1A1" ? "P22309" : "N/A",
              inhibitor_compound: inhCmpd.name,
              inhibitor_smiles: inhCmpd.canonical_smiles,
              inhibitor_similarity: roundN(inhAff, 4),
              substrate_compound: parentCmpd.name,
              substrate_smiles: parentCmpd.canonical_smiles,
              metabolite_name: met.metabolite_name,
              metabolite_smiles: met.canonical_smiles,
              formation_probability: met.formation_probability,
              bioactivation_alert_ids: alertIds,
              affected_organs: ["organ-liver"],
              severity_index: roundN(impairScore, 4),
              rationale: `${inhCmpd.name} inhibits ${enzSym}, impairing Phase II conjugation of Phase I metabolite ${met.metabolite_name} (${alertIds.join(", ")}).`,
              data_status: "literature_phase2_smarts",
            });
            organContributions["organ-liver"].push({
              rule: "mixture_phase2_conjugation_impairment",
              compounds: [inhCmpd.name, `${parentCmpd.name} -> ${met.rule_id}`],
              canonical_smiles: [inhCmpd.canonical_smiles, met.canonical_smiles].sort(),
              enzyme: enzSym,
              uniprot_id: enzSym === "UGT1A1" ? "P22309" : "N/A",
              enzyme_role: "phase2_conjugation",
              mechanism: "phase2_metabolite_detoxification_impairment",
              matched_ligand: `${enzSym} + ${alertIds.join(", ")}`,
              affinity_score: roundN(inhAff, 4),
              action_weight: roundN(met.formation_probability * c.phase2_impairment_weight, 4),
              tissue_weight: 1.0,
              adme_gate: "hepatic_access",
              adme_factor: roundN(hepaticAdme, 4),
              ivive_scale: roundN(pairHepaticIvive, 4),
              contribution: roundN(impairScore, 4),
              source_method: "phase2_impairment_rule",
              data_status: "literature_phase2_smarts",
            });
          }
        }
      }
    }
  }

  renderMolSvg(smiles, { width = 260, height = 190 } = {}) {
    const mol = this.rdkit.get_mol(String(smiles || "").trim());
    if (!mol || !mol.is_valid()) {
      if (mol) mol.delete();
      return null;
    }
    try {
      const details = JSON.stringify({
        width,
        height,
        backgroundColour: [1, 1, 1, 0],
        bondLineWidth: 1.6,
        addStereoAnnotation: true,
        clearBackground: false,
      });
      return mol.get_svg_with_highlights(details);
    } catch {
      return mol.get_svg(width, height);
    } finally {
      mol.delete();
    }
  }

  buildIfyPayload(inputs, evaluation, { mode = "mixture", runtime = "web_wasm", parameters = {} } = {}) {
    const normalizedInputs = inputs.map((item, idx) => {
      if (typeof item === "string") {
        return { name: `Compound ${idx + 1}`, smiles: item.trim(), dose_mg: null, route: "oral" };
      }
      return {
        name: String(item.name || `Compound ${idx + 1}`).trim(),
        smiles: String(item.smiles || "").trim(),
        dose_mg:
          item.dose_mg === null || item.dose_mg === undefined || item.dose_mg === ""
            ? null
            : roundN(Number(item.dose_mg), 4),
        route: normalizeRoute(item.route),
      };
    });
    return {
      format: this.bundle.ify_format_id,
      schema_version: this.bundle.ify_schema_version,
      engine_version: this.bundle.engine_version,
      runtime,
      mode,
      created_utc: new Date().toISOString().replace(/\.\d{3}Z$/, "+00:00"),
      manifest_sha256: this.bundle.manifest_sha256,
      parameters: {
        use_adme_gates: true,
        use_qsar: true,
        simulate_metabolites: true,
        simulate_phase2: true,
        physiological_state: "healthy_basal",
        default_route: "oral",
        ...parameters,
      },
      inputs: normalizedInputs,
      evaluation,
    };
  }

  parseIfyPayload(rawTextOrObject) {
    const data = typeof rawTextOrObject === "string" ? JSON.parse(rawTextOrObject) : rawTextOrObject;
    if (!data || typeof data !== "object") {
      throw new Error("Invalid .ify file: root must be a JSON object.");
    }
    if (data.format !== this.bundle.ify_format_id) {
      throw new Error(`Invalid .ify format identifier '${data.format}'.`);
    }
    if (!Array.isArray(data.inputs) || data.inputs.length === 0) {
      throw new Error("Invalid .ify file: 'inputs' must be a non-empty list.");
    }
    return {
      ...data,
      manifest_matches: data.manifest_sha256 === this.bundle.manifest_sha256,
    };
  }
}
