// Run after scripts/export-reference.py. Keep large upstream fixtures outside the package.
import { readFileSync } from "node:fs";
import { join } from "node:path";
import assert from "node:assert/strict";
import { decodeModel } from "../dist/model.js";
import { TensorProto } from "../dist/generated/onnx-ml_pb.js";
import { validateModel } from "../dist/validate.js";
import { runModel, supportedOperators } from "../dist/session.js";
import { tensorFromProto } from "../dist/tensor.js";

const root = process.argv[2];
const manifest = JSON.parse(readFileSync(join(root, "cases.json"), "utf8"));
const supported = new Set(supportedOperators);
let valid = 0, passed = 0, failed = 0;
const skipped = {};
function skip(reason) {
  skipped[reason] = (skipped[reason] ?? 0) + 1;
}
function compare(actual, expected, { rtol, atol }) {
  assert.equal(actual.type, expected.type);
  assert.deepEqual(actual.dims, expected.dims);
  for (let i = 0; i < expected.size; ++i) {
    const a = actual.data[i], b = expected.data[i];
    if (Object.is(a, b) || a === b) continue;
    if (expected.type.includes("float") && Number.isFinite(b) && Math.abs(a - b) <= atol + rtol * Math.abs(b)) continue;
    assert.fail(`at index ${i}, got ${a}, expected ${b}`);
  }
}
for (const test of manifest) {
  const load = name => readFileSync(join(root, test.name, name));
  try {
    const model = decodeModel(load("model.onnx"));
    const report = validateModel(model);
    if (!report.valid) throw new Error(JSON.stringify(report.errors.slice(0, 2)));
    valid++;
    const graph = model.graph;
    if (!test.vectors.length) { skip("non-tensor"); continue; }
    if (graph.node.some(n => n.domain || !supported.has(n.opType))) { skip("operator"); continue; }
    const loadTensor = file => tensorFromProto(TensorProto.decode(load(file)));
    for (const [xs, ys] of test.vectors) {
      let feeds, targets;
      try {
        feeds = Object.fromEntries(xs.map((file, i) => [graph.input[i].name, loadTensor(file)]));
        targets = ys.map(loadTensor);
      } catch (e) {
        if (!e.message.includes("Unsupported ONNX tensor data type")) throw e;
        skip("type");
        continue;
      }
      if (graph.node.some(n =>
        (n.opType === "BatchNormalization" && n.attribute.some(a => a.name === "training_mode" && a.i))
        || (n.opType === "Dropout" && feeds[n.input[2]]?.data[0])
      )) { skip("training"); continue; }
      const results = runModel(model, feeds);
      assert.equal(Object.keys(results).length, targets.length);
      for (const [i, target] of targets.entries()) compare(results[graph.output[i].name], target, test);
      passed++;
    }
  } catch (err) {
    console.error(test.name, err.message.slice(0, 350));
    failed++;
  }
}
console.log({ models: manifest.length, valid, passed, skipped, failed });
if (failed || !passed || valid !== manifest.length) process.exitCode = 1;
