import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const webRoot = path.resolve(__dirname, "..");
const srcDir = path.join(webRoot, "node_modules", "@rdkit", "rdkit", "dist");
const destDir = path.join(webRoot, "public", "rdkit");

fs.mkdirSync(destDir, { recursive: true });
for (const filename of ["RDKit_minimal.js", "RDKit_minimal.wasm"]) {
  const srcPath = path.join(srcDir, filename);
  const destPath = path.join(destDir, filename);
  if (!fs.existsSync(srcPath)) {
    throw new Error(`Missing RDKit WASM asset at ${srcPath}`);
  }
  fs.copyFileSync(srcPath, destPath);
}
console.log("Copied RDKit_minimal.js and RDKit_minimal.wasm into public/rdkit/");
