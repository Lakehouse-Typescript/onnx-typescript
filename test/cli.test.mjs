import test from "node:test";
import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, writeFileSync, rmSync } from "node:fs";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { fileURLToPath } from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const model = "examples/classifier.onnx";
const run = (args, input) => spawnSync(process.execPath, ["dist/cli.js", ...args], { encoding: "utf8", input, cwd: root });

test("inspect and validate support terminal and JSON output", () => {
  assert.match(run(["--help"]).stdout, /onnx-ts run/);
  const text = run(["inspect", model]);
  assert.equal(text.status, 0);
  assert.match(text.stdout, /features float32\[batch, 2\]/);
  assert.equal(JSON.parse(run(["inspect", model, "--json"]).stdout).graph.nodeCount, 4);
  assert.deepEqual(JSON.parse(run(["validate", model, "--json"]).stdout), { valid: true, errors: [], warnings: [] });
  assert.match(run(["validate", model]).stdout, /Valid model/);
});

test("run accepts a file or standard input, with exact int64 and intermediate output", () => {
  const result = run(["run", model, "examples/feeds.json"]);
  assert.equal(result.status, 0);
  assert.deepEqual(JSON.parse(result.stdout).label, { type: "int64", dims: [2], data: ["0", "1"] });
  const data = JSON.stringify({ features: { type: "float32", dims: [1, 2], data: [6, 2] } });
  const fetch = run(["run", model, "-", "--fetch", "scores", "--fetch", "label"], data);
  assert.equal(fetch.status, 0);
  assert.deepEqual(JSON.parse(fetch.stdout), {
    scores: { type: "float32", dims: [1, 2], data: [4, -4] }, label: { type: "int64", dims: [1], data: ["0"] },
  });
});

test("command errors set a failing exit status and identify the problem", t => {
  const dir = mkdtempSync(join(tmpdir(), "onnx-ts-"));
  t.after(() => rmSync(dir, { recursive: true, force: true }));
  const path = join(dir, "invalid.json");
  writeFileSync(path, JSON.stringify({ irVersion: "9", opsetImport: [{ version: 18 }] }));
  const invalid = run(["validate", path, "--json"]);
  assert.equal(invalid.status, 1);
  assert.equal(JSON.parse(invalid.stdout).errors[0].code, "MISSING_GRAPH");
  const missing = run(["run", model, "-"], "{}");
  assert.equal(missing.status, 1);
  assert.match(missing.stderr, /features/);
  assert.equal(run(["inspect", model, "--unexpected"]).status, 1);
});
