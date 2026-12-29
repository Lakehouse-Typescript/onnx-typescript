// Optional local check. These fixtures exercise full network graphs using synthetic weights.
import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { decodeModel, inspectModel, runModel, Tensor, TensorProto, tensorFromProto } from "onnx-typescript";

const root = process.argv[2];
const models = readdirSync(root).filter(file => file.endsWith(".onnx"));
assert.ok(models.length, "Expected ONNX light model fixtures");
for (const name of models) {
  const model = decodeModel(readFileSync(join(root, name)));
  const { graph } = inspectModel(model);
  const feeds = Object.fromEntries(graph.inputs.filter(x => !x.hasDefault).map(({ name, type, shape }) => {
    const count = shape.reduce((size, dim) => size * dim, 1);
    return [name, new Tensor(type, new Float32Array(count), shape)];
  }));
  const result = runModel(model, feeds);
  for (const [i, output] of graph.outputs.entries()) {
    const path = join(root, name.replace(/\.onnx$/, `_output_${i}.pb`));
    const expected = tensorFromProto(TensorProto.decode(readFileSync(path)));
    const actual = result[output.name];
    assert.equal(actual.type, expected.type);
    assert.deepEqual(actual.dims, expected.dims);
    let maxError = 0;
    for (let j = 0; j < expected.size; ++j) {
      const error = Math.abs(actual.data[j] - expected.data[j]);
      assert.ok(error <= 1e-7 + 1e-3 * Math.abs(expected.data[j]), `${name} output ${i} at index ${j}`);
      maxError = Math.max(maxError, error);
    }
    console.log(name, graph.nodeCount, "nodes, maximum absolute error", maxError);
  }
}
