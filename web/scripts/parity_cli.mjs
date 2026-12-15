import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import initRDKitModule from "@rdkit/rdkit";
import { AdmetifyEngine } from "../src/engine/admetifyEngine.js";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const webRoot = path.resolve(__dirname, "..");
const dataDir = path.join(webRoot, "public", "data");

async function main() {
  const stdinText = fs.readFileSync(0, "utf-8");
  const requests = JSON.parse(stdinText);

  const rdkit = await initRDKitModule();
  const bundle = JSON.parse(fs.readFileSync(path.join(dataDir, "admetify_bundle.json"), "utf-8"));
  const weightBytes = fs.readFileSync(path.join(dataDir, "admetify_weights.bin"));
  const weightsBuffer = weightBytes.buffer.slice(
    weightBytes.byteOffset,
    weightBytes.byteOffset + weightBytes.byteLength
  );

  const engine = new AdmetifyEngine(rdkit, bundle, weightsBuffer);
  const results = requests.map((req) => {
    const evaluation = engine.evaluate(req.inputs, req.options || {});
    if (req.include_ify) {
      return {
        id: req.id,
        evaluation,
        ify: engine.buildIfyPayload(req.inputs, evaluation, {
          mode: evaluation.is_mixture ? "mixture" : "single",
          runtime: "web_wasm",
          parameters: req.options || {},
        }),
      };
    }
    return { id: req.id, evaluation };
  });

  process.stdout.write(JSON.stringify(results));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
