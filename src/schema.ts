import { schemas, typeSets } from "./generated/schemas.js";
import { TensorProto_DataType, type GraphProto, type NodeProto, type TensorProto } from "./generated/onnx-ml_pb.js";
import { inferShape, type Shape } from "./schema-shapes.js";

export type Fail = (code: string, path: string, message: string) => void;
export type Info = { type?: string; shape?: Shape; integers?: bigint[] };
type Slot = [kind: 0 | 1 | 2 | 3, variable: string, types: number];
export type Schema = [
  since: number,
  minInputs: number, maxInputs: number, inputs: Slot[],
  minOutputs: number, maxOutputs: number, outputs: Slot[],
  attributes: Record<string, number>, deprecated: boolean,
];

export const dataTypes = new Map<number, string>(
  Object.entries(TensorProto_DataType).map(([name, id]) => [id, name.toLowerCase()]),
);

export function tensorType(id?: number): string | undefined {
  return id && dataTypes.has(id) ? `tensor(${dataTypes.get(id)})` : undefined;
}

export function schemaAt(domain: string, op: string, version: number): Schema | undefined {
  const history = schemas[`${domain}:${op}`];
  if (history) {
    for (let i = history.length - 1; i >= 0; i--) {
      if (history[i]![0] <= version) return history[i];
    }
  }
  return undefined;
}

export function mergeInfo(known: Map<string, Info>, name: string, actual: Info, path: string, fail: Fail) {
  const declared = known.get(name);
  if (declared?.type && actual.type && declared.type !== actual.type) {
    fail("TYPE_MISMATCH", path, `Expected ${declared.type} for "${name}", found ${actual.type}.`);
  }
  let shape = declared?.shape ?? actual.shape;
  if (declared?.shape && actual.shape) {
    const a = declared.shape;
    const b = actual.shape;
    if (a.length !== b.length || a.some((x, i) => x !== undefined && b[i] !== undefined && x !== b[i])) {
      fail("SHAPE_MISMATCH", path, `Expected shape [${a}] for "${name}", found [${b}].`);
    } else {
      shape = a.map((d, i) => d ?? b[i]);
    }
  }
  known.set(name, { type: declared?.type ?? actual.type, shape, integers: declared?.integers ?? actual.integers });
}

/** Read small constant shape vectors without materializing general model weights. */
export function integerVector(t: TensorProto): bigint[] | undefined {
  if (t.dataType !== 7 || t.dims.length !== 1 || t.segment || t.dataLocation === 1) return;
  const length = Number(t.dims[0]);
  if (length > 4096 || length < 0) return;
  if (t.int64Data.length === length) return t.int64Data;
  const bytes = t.rawData;
  if (bytes?.length !== length * 8) return;
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  return Array.from({ length }, (_, i) => view.getBigInt64(i * 8, true));
}

function constantInfo(node: NodeProto, path: string, fail: Fail): Info {
  const values = node.attribute.filter(a => a.name?.startsWith("value") || a.name === "sparse_value");
  const a = values[0];
  if (!a || values.length !== 1) {
    fail("CONSTANT_VALUE", path, "Constant requires exactly one value attribute.");
    return {};
  }
  if (a.refAttrName) return {};
  if (a.t) return { type: tensorType(a.t.dataType), shape: a.t.dims, integers: integerVector(a.t) };
  if (a.sparseTensor) return { type: tensorType(a.sparseTensor.values?.dataType), shape: a.sparseTensor.dims };
  const type = { 1: 1, 2: 7, 3: 8, 6: 1, 7: 7, 8: 8 } as Record<number, number>;
  const list = a.type === 6 ? a.floats : a.type === 7 ? a.ints : a.type === 8 ? a.strings : undefined;
  return { type: tensorType(type[a.type ?? 0]), shape: list ? [BigInt(list.length)] : [], integers: a.type === 7 ? a.ints : undefined };
}

function bodyInputs(graph: GraphProto, ir: number): number {
  if (ir >= 4) return graph.input.length;
  // Earlier IR versions list constant initializers after the positional inputs.
  const constants = new Set(graph.initializer.map(t => t.name));
  return graph.input.filter(i => !constants.has(i.name)).length;
}

export function checkOperator(node: NodeProto, schema: Schema, known: Map<string, Info>, path: string, fail: Fail, ir: number) {
  const [since, minIn, maxIn, inputs, minOut, maxOut, outputs, attrs, deprecated] = schema;
  const op = node.opType!;
  if (deprecated) fail("DEPRECATED_OPERATOR", path, `${op} is deprecated since opset ${since}.`);

  const seen = new Set<string>();
  for (const [i, attr] of node.attribute.entries()) {
    const name = attr.name ?? "";
    seen.add(name);
    const at = `${path}.attribute[${i}]`;
    if (!Object.hasOwn(attrs, name)) {
      if (!name.startsWith("__")) fail("UNKNOWN_ATTRIBUTE", at, `${op} has no attribute "${name}" at schema version ${since}.`);
    } else if (attr.type !== undefined && attr.type !== Math.abs(attrs[name]!)) {
      fail("ATTRIBUTE_TYPE", at, `${op} attribute "${name}" expects type ${Math.abs(attrs[name]!)}, found ${attr.type}.`);
    }
  }
  for (const [name, type] of Object.entries(attrs)) {
    if (type < 0 && !seen.has(name)) fail("MISSING_ATTRIBUTE", path, `${op} requires attribute "${name}".`);
  }

  const bound = new Map<string, string>();
  function parameters(kind: "input" | "output", min: number, max: number, slots: Slot[]) {
    const names = node[kind];
    if (names.length < min || names.length > max) {
      const range = min === max ? min : max === 2147483647 ? `at least ${min}` : `${min} to ${max}`;
      fail("ARITY", `${path}.${kind}`, `${op} expects ${range} ${kind}(s), found ${names.length}.`);
    }
    for (const [i, name] of names.entries()) {
      const slot = slots[Math.min(i, slots.length - 1)];
      if (!slot) continue;
      const [option, variable, types] = slot;
      const at = `${path}.${kind}[${i}]`;
      if (!name) {
        if (option !== 1) fail("REQUIRED_VALUE", at, `${op} requires ${kind} ${i}.`);
        continue;
      }
      const allowed = typeSets[types]!;
      const actual = known.get(name)?.type;
      if (actual && !allowed.includes(actual)) {
        fail("UNSUPPORTED_TYPE", at, `${op} rejects ${actual} for ${kind} "${name}" at schema version ${since}.`);
        continue;
      }
      // A heterogeneous variadic slot accepts a distinct type per argument (e.g. Loop).
      const expected = option === 3 ? undefined : bound.get(variable);
      if (actual && expected && actual !== expected) {
        fail("TYPE_MISMATCH", at, `${op} expects ${expected} for "${name}", found ${actual}.`);
      } else if (actual && option !== 3) {
        bound.set(variable, actual);
      } else if (kind === "output" && !actual && (expected || allowed.length === 1)) {
        mergeInfo(known, name, { type: expected ?? allowed[0] }, at, fail);
      }
    }
  }
  parameters("input", minIn, maxIn, inputs);
  parameters("output", minOut, maxOut, outputs);

  if (node.domain && node.domain !== "ai.onnx") return;
  const output = node.output[0];
  if (!output) return;
  const attrsByName = new Map(node.attribute.map(a => [a.name, a]));
  const info: Info = {};
  if (op === "Constant") Object.assign(info, constantInfo(node, path, fail));
  if (op === "Cast" && since >= 6 && !attrsByName.get("to")?.refAttrName) {
    info.type = tensorType(Number(attrsByName.get("to")?.i));
    if (!info.type) fail("DATA_TYPE", path, "Cast requires a valid target element type.");
  }
  if (op === "ConstantOfShape") info.type = tensorType(attrsByName.get("value")?.t?.dataType ?? 1);
  if (op === "If") {
    for (const branch of ["then_branch", "else_branch"]) {
      const graph = attrsByName.get(branch)?.g;
      if (graph && (bodyInputs(graph, ir) || graph.output.length !== node.output.length)) {
        fail("BRANCH_SIGNATURE", path, `If ${branch} must take zero inputs and return ${node.output.length} output(s).`);
      }
    }
  }
  if (op === "Loop") {
    const body = attrsByName.get("body")?.g;
    if (body && (bodyInputs(body, ir) !== node.input.length || body.output.length !== node.output.length + 1 || node.output.length < node.input.length - 2)) {
      fail("LOOP_SIGNATURE", path, "Loop body must accept the loop inputs and return a condition followed by the loop outputs.");
    }
  }
  if (op === "Scan") {
    const body = attrsByName.get("body")?.g;
    const n = node.input.length - (since === 8 ? 1 : 0);
    const count = attrsByName.get("num_scan_inputs");
    if (body && (bodyInputs(body, ir) !== n || body.output.length !== node.output.length)) {
      fail("SCAN_SIGNATURE", path, `Scan body must take ${n} inputs and return ${node.output.length} outputs.`);
    }
    if (count && !count.refAttrName) {
      const scanned = Number(count.i ?? 0n);
      const outputs = node.output.length - (n - scanned);
      if (scanned < 1 || scanned > n || outputs < 0) {
        fail("SCAN_SIGNATURE", path, "Scan needs at least one scan input and an output for each state variable.");
      }
      for (const attr of node.attribute) {
        if (!attr.name || attr.refAttrName || !attr.name.match(/^(directions|scan_(input|output)_(axes|directions))$/)) continue;
        const size = attr.name.startsWith("scan_output") ? outputs : scanned;
        if (attr.ints.length !== size || (attr.name.endsWith("directions") && attr.ints.some(v => v !== 0n && v !== 1n))) {
          fail("SCAN_SIGNATURE", path, `Invalid ${attr.name} for ${size} scanned tensors.`);
        }
      }
    }
  }
  if (op === "BatchNormalization" && ![1, since >= 14 ? 3 : 5].includes(node.output.length)) {
    fail("ARITY", path, `BatchNormalization expects one or ${since >= 14 ? 3 : 5} outputs.`);
  }
  info.shape ??= inferShape(
    node, since, node.input.map(n => known.get(n)?.shape),
    message => fail("SHAPE_MISMATCH", path, message), known.get(node.input[1])?.integers,
  );
  mergeInfo(known, output, info, `${path}.output[0]`, fail);
}
