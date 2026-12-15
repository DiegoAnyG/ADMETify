import initRDKitModule from "@rdkit/rdkit";
import { AdmetifyEngine } from "../engine/admetifyEngine.js";

let engine = null;
let initPromise = null;

async function ensureInitialized(baseUrl) {
  if (engine) return engine;
  if (initPromise) return initPromise;

  initPromise = (async () => {
    const cleanBase = baseUrl.endsWith("/") ? baseUrl : `${baseUrl}/`;
    const rdkitPromise = initRDKitModule({
      locateFile: (file) => `${cleanBase}rdkit/${file}`,
    });
    const bundlePromise = fetch(`${cleanBase}data/admetify_bundle.json`).then((res) => {
      if (!res.ok) throw new Error(`Failed to fetch admetify_bundle.json (${res.status})`);
      return res.json();
    });
    const weightsPromise = fetch(`${cleanBase}data/admetify_weights.bin`).then((res) => {
      if (!res.ok) throw new Error(`Failed to fetch admetify_weights.bin (${res.status})`);
      return res.arrayBuffer();
    });

    const [rdkit, bundle, weightsBuffer] = await Promise.all([
      rdkitPromise,
      bundlePromise,
      weightsPromise,
    ]);
    engine = new AdmetifyEngine(rdkit, bundle, weightsBuffer);
    return engine;
  })();

  return initPromise;
}

self.addEventListener("message", async (event) => {
  const { id, type, payload } = event.data || {};
  try {
    if (type === "init") {
      const eng = await ensureInitialized(payload.baseUrl);
      self.postMessage({
        id,
        ok: true,
        result: {
          engine_version: eng.bundle.engine_version,
          ify_format_id: eng.bundle.ify_format_id,
          manifest_sha256: eng.bundle.manifest_sha256,
          qsar_models_loaded: Object.keys(eng.bundle.qsar_models).length,
          presets: eng.bundle.presets,
          physiological_states: eng.bundle.physiological_states,
        },
      });
      return;
    }

    if (!engine) {
      if (payload?.baseUrl) {
        await ensureInitialized(payload.baseUrl);
      } else {
        throw new Error("Worker not initialized yet.");
      }
    }

    if (type === "evaluate") {
      const evaluation = engine.evaluate(payload.inputs, payload.options || {});
      const svgs = {};
      const qsarPanels = {};
      for (const cmpd of evaluation.compounds) {
        svgs[cmpd.canonical_smiles] = engine.renderMolSvg(cmpd.canonical_smiles, {
          width: 240,
          height: 170,
        });
        const std = engine.standardizeSmiles(cmpd.canonical_smiles, cmpd.name);
        const panel = {};
        for (const sym of Object.keys(engine.bundle.qsar_models)) {
          panel[sym] = engine.predictQsarInhibitor(sym, std);
        }
        qsarPanels[cmpd.canonical_smiles] = panel;
      }
      for (const met of evaluation.metabolites) {
        if (!svgs[met.canonical_smiles]) {
          svgs[met.canonical_smiles] = engine.renderMolSvg(met.canonical_smiles, {
            width: 150,
            height: 108,
          });
        }
      }
      self.postMessage({ id, ok: true, result: { evaluation, svgs, qsarPanels } });
      return;
    }

    if (type === "buildIfy") {
      const ifyPayload = engine.buildIfyPayload(
        payload.inputs,
        payload.evaluation,
        payload.meta || {}
      );
      self.postMessage({ id, ok: true, result: ifyPayload });
      return;
    }

    if (type === "parseIfy") {
      const parsed = engine.parseIfyPayload(payload.rawText);
      self.postMessage({ id, ok: true, result: parsed });
      return;
    }

    throw new Error(`Unknown worker message type '${type}'.`);
  } catch (err) {
    self.postMessage({
      id,
      ok: false,
      error: err instanceof Error ? err.message : String(err),
    });
  }
});
