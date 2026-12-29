import type {
  AttributeProto, FunctionProto, GraphProto, ModelProto, NodeProto, OperatorSetIdProto,
  SparseTensorProto, TensorProto, ValueInfoProto,
} from "./generated/onnx-ml_pb.js";
import { asModel, resolveTensor, type ExternalData, type ModelSource } from "./model.js";
import { Tensor, dataType, tensorFromProto } from "./tensor.js";
import { checkModel } from "./validate.js";
import { executeOperator, supportedOperators as baseOperators } from "./ops.js";
import { Context, generate, outputSize } from "./ops/common.js";
import { scan, stack, append } from "./scan.js";

export type Feeds = Readonly<Record<string, Tensor>>;
export type Outputs = Record<string, Tensor>;
export interface SessionOptions {
  /** Complete external data files, keyed by the location in TensorProto. */
  externalData?: ExternalData;
  /** Maximum number of iterations per Loop or Scan invocation. Defaults to 10,000. */
  maxLoopIterations?: number;
}

export const supportedOperators: readonly string[] = Object.freeze(
  [...new Set([...baseOperators, "Constant", "If", "Loop", "Scan"])].sort(),
);

export class ExecutionError extends Error {
  override readonly name = "ExecutionError";
  constructor(readonly node: NodeProto, readonly index: number, cause: unknown) {
    const location = node.name ? `node "${node.name}"` : `node[${index}]`;
    const op = (node.domain ? node.domain + "::" : "") + node.opType;
    super(`${location} (${op}): ${cause instanceof Error ? cause.message : String(cause)}`, { cause });
  }
}

type Values = Map<string, Tensor>;
type Opsets = Map<string, number>;
type Symbols = Map<string, number>;
const decoder = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });

function versions(imports: OperatorSetIdProto[]): Opsets {
  return new Map(imports.map(o => [o.domain === "ai.onnx" ? "" : o.domain ?? "", Number(o.version)]));
}

function matches(value: ValueInfoProto, actual: Tensor, symbols: Symbols) {
  const type = value.type?.value;
  if (!type) return;
  if (type.case !== "tensorType") throw new TypeError(`"${value.name}" requires ${type.case}, expected a dense tensor.`);
  const expected = dataType(type.value.elemType!);
  if (actual.type !== expected) throw new TypeError(`"${value.name}" expects ${expected}, got ${actual.type}.`);
  const shape = type.value.shape?.dim;
  if (!shape) return;
  if (shape.length !== actual.dims.length) throw new RangeError(`"${value.name}" expects rank ${shape.length}, got ${actual.dims.length}.`);
  shape.forEach(({ value: d }, i) => {
    if (!d) return;
    const size = actual.dims[i];
    const required = d.case === "dimValue" ? Number(d.value) : symbols.get(d.value);
    if (required !== undefined && size !== required) {
      const label = d.case === "dimParam" ? ` (${d.value})` : "";
      throw new RangeError(`"${value.name}" dimension ${i}${label} expects ${required}, got ${size}.`);
    }
    if (d.case === "dimParam") symbols.set(d.value, size);
  });
}

function required(values: Values, name: string): Tensor {
  const tensor = values.get(name);
  if (!tensor) throw new Error(`Missing value "${name}".`);
  return tensor;
}

function functionId(op: string, domain = "", overload = ""): string {
  return JSON.stringify([domain, op, overload]);
}

function isLogSumExp(nodes: NodeProto[], i: number): boolean {
  const exp = nodes[i - 2], sum = nodes[i - 1];
  return sum?.opType === "ReduceSum" && !sum.domain && exp?.opType === "Exp" && !exp.domain
    && nodes[i].input[0] === sum.output[0] && sum.input[0] === exp.output[0];
}

// Values used by a nested graph must stay live until its parent node runs.
// Release other intermediate buffers at their last consumer.
function releaseSchedule(nodes: NodeProto[]): string[][] {
  const lastUse = new Map<string, number>();
  const schedule = nodes.map((): string[] => []);
  function visit(node: NodeProto, index: number) {
    for (const name of node.input) if (name) lastUse.set(name, index);
    for (const a of node.attribute) {
      for (const child of a.g?.node ?? []) visit(child, index);
      for (const g of a.graphs) for (const child of g.node) visit(child, index);
    }
  }
  nodes.forEach((node, i) => {
    visit(node, i);
    for (const output of node.output) if (output) lastUse.set(output, i);
    if (node.opType === "Log" && isLogSumExp(nodes, i)) {
      lastUse.set(nodes[i - 2].input[0], i);
      if (nodes[i - 1].input[1]) lastUse.set(nodes[i - 1].input[1], i);
    }
  });
  for (const [name, index] of lastUse) schedule[index].push(name);
  return schedule;
}

function condition(tensor: Tensor): boolean {
  if (tensor.type !== "bool" || tensor.size !== 1) throw new Error("Expected a single boolean condition.");
  return Boolean(tensor.data[0]);
}

function applyAttributes(node: NodeProto, parameters: Map<string, AttributeProto>): NodeProto {
  if (!node.attribute.some(a => a.refAttrName)) return node;
  const attribute: AttributeProto[] = [];
  for (const attr of node.attribute) {
    const supplied = attr.refAttrName ? parameters.get(attr.refAttrName) : attr;
    if (supplied) attribute.push({ ...supplied, name: attr.name });
  }
  return { ...node, attribute };
}

/** A validated CPU session. Initializers are decoded once and shared across runs. */
export class Session {
  readonly inputNames: readonly string[];
  readonly outputNames: readonly string[];
  private readonly graph: GraphProto;
  private readonly opsets: Opsets;
  private readonly functions = new Map<string, FunctionProto>();
  private readonly weights = new WeakMap<TensorProto, Tensor>();
  private readonly schedules = new WeakMap<NodeProto[], string[][]>();
  private readonly files: ExternalData;
  private readonly maxIterations: number;

  constructor(source: ModelSource, options: SessionOptions = {}) {
    const model: ModelProto = asModel(source);
    checkModel(model);
    this.graph = model.graph!;
    this.opsets = versions(model.opsetImport);
    if ((model.irVersion ?? 0n) < 3n) this.opsets.set("", 1);
    this.inputNames = Object.freeze(this.graph.input.map(x => x.name!));
    this.outputNames = Object.freeze(this.graph.output.map(x => x.name!));
    this.files = options.externalData ?? {};
    this.maxIterations = options.maxLoopIterations ?? 10_000;
    if (!Number.isSafeInteger(this.maxIterations) || this.maxIterations < 0) throw new RangeError("Invalid maxLoopIterations.");
    for (const fn of model.functions) this.functions.set(functionId(fn.name!, fn.domain, fn.overload), fn);
  }

  /** Fetch all graph outputs by default, or name intermediate values to inspect them. */
  run(feeds: Feeds = {}, fetches: readonly string[] = this.outputNames): Outputs {
    const values: Values = new Map();
    for (const [name, tensor] of Object.entries(feeds)) {
      if (!this.inputNames.includes(name)) throw new Error(`Unknown input "${name}".`);
      if (!(tensor instanceof Tensor)) throw new TypeError(`Input "${name}" must be a Tensor.`);
      values.set(name, tensor);
    }
    this.evaluate(this.graph, values, this.opsets, 0, fetches);
    // A fetched Identity or direct graph output may alias a cached initializer.
    return Object.fromEntries(fetches.map(name => {
      const result = required(values, name);
      return [name, new Tensor(result.type, result.data, result.dims)];
    }));
  }

  private weight(proto: TensorProto): Tensor {
    let tensor = this.weights.get(proto);
    if (!tensor) {
      tensor = tensorFromProto(resolveTensor(proto, this.files));
      this.weights.set(proto, tensor);
    }
    return tensor;
  }

  private dense(sparse: SparseTensorProto): Tensor {
    const values = this.weight(sparse.values!);
    const indices = sparse.indices ? this.weight(sparse.indices) : new Tensor("int64", [], [0]);
    const dims = sparse.dims.map(Number);
    const size = outputSize(dims);
    const entries = new Map<number, number>();
    let last = -1;
    for (let i = 0; i < values.size; ++i) {
      let pos = 0;
      if (indices.dims.length === 1) pos = Number(indices.data[i]);
      else for (let j = 0; j < dims.length; ++j) {
        const coord = Number(indices.data[i * dims.length + j]);
        if (!(coord >= 0 && coord < dims[j])) throw new Error("Sparse index is out of bounds.");
        pos = pos * dims[j] + coord;
      }
      if (!(pos > last && pos < size)) throw new Error("Sparse indices must increase and remain in bounds.");
      last = pos;
      entries.set(pos, i);
    }
    const zero = values.type === "string" ? "" : 0;
    return generate(values.type, dims, i => entries.has(i) ? values.data[entries.get(i)!] : zero);
  }

  private constant(a: AttributeProto): Tensor {
    if (a.t) return this.weight(a.t);
    if (a.sparseTensor) return this.dense(a.sparseTensor);
    switch (a.name) {
      case "value_float": return new Tensor("float32", [a.f ?? 0], []);
      case "value_int": return new Tensor("int64", [a.i ?? 0n], []);
      case "value_string": return new Tensor("string", [decoder.decode(a.s)], []);
      case "value_floats": return new Tensor("float32", a.floats, [a.floats.length]);
      case "value_ints": return new Tensor("int64", a.ints, [a.ints.length]);
      case "value_strings": return new Tensor("string", a.strings.map(s => decoder.decode(s)), [a.strings.length]);
      default: throw new Error("Expected a Constant value.");
    }
  }

  private evaluate(graph: GraphProto, values: Values, opsets: Opsets, depth: number, fetches: readonly string[] = []): Tensor[] {
    for (const t of graph.initializer) if (!values.has(t.name!)) values.set(t.name!, this.weight(t));
    for (const t of graph.sparseInitializer) {
      const name = t.values!.name!;
      if (!values.has(name)) values.set(name, this.dense(t));
    }
    const symbols: Symbols = new Map();
    for (const input of graph.input) matches(input, required(values, input.name!), symbols);
    this.execute(graph.node, values, opsets, depth, new Set([...fetches, ...graph.output.map(o => o.name!)]));
    return graph.output.map(output => {
      const tensor = required(values, output.name!);
      matches(output, tensor, symbols);
      return tensor;
    });
  }

  private execute(nodes: NodeProto[], values: Values, opsets: Opsets, depth: number, keep: Set<string>) {
    if (depth > 64) throw new Error("Exceeded the nested graph and function call limit.");
    let schedule = this.schedules.get(nodes);
    if (!schedule) {
      schedule = releaseSchedule(nodes);
      this.schedules.set(nodes, schedule);
    }
    for (const [i, node] of nodes.entries()) {
      try {
        const inputs = node.input.map(name => name ? required(values, name) : undefined);
        const op = node.opType!;
        const domain = node.domain === "ai.onnx" ? "" : node.domain ?? "";
        const fn = this.functions.get(functionId(op, domain, node.overload));
        let outputs: Tensor[];
        if (fn) {
          const local: Values = new Map();
          fn.input.forEach((name, j) => { if (inputs[j]) local.set(name, inputs[j]); });
          const parameters = new Map([...fn.attributeProto, ...node.attribute].map(a => [a.name!, a]));
          this.execute(fn.node.map(n => applyAttributes(n, parameters)), local, versions(fn.opsetImport), depth + 1, new Set(fn.output));
          outputs = fn.output.map(name => required(local, name));
        } else if (domain) {
          throw new Error(`Unsupported operator domain "${domain}".`);
        } else if (op === "Constant") {
          outputs = [this.constant(node.attribute.find(a => a.name === "sparse_value" || a.name?.startsWith("value"))!)];
        } else if (op === "If") {
          const branch = condition(inputs[0]!) ? "then_branch" : "else_branch";
          outputs = this.evaluate(node.attribute.find(a => a.name === branch)!.g!, new Map(values), opsets, depth + 1);
        } else if (op === "Loop") {
          outputs = this.loop(node, inputs, values, opsets, depth + 1);
        } else {
          const version = opsets.get(domain)!;
          if (version < 7 && !["Not", "Identity", "Abs", "Neg"].includes(op)) throw new Error(`CPU kernels require opset 7 or later, got ${version}.`);
          if (op === "Scan") {
            outputs = scan(new Context(node, inputs, version), (body, args) => {
              const local = new Map(values);
              body.input.forEach((v, j) => local.set(v.name!, args[j]));
              return this.evaluate(body, local, opsets, depth + 1);
            }, this.maxIterations);
          } else if (op === "Log" && isLogSumExp(nodes, i)) {
            // A rounded sum can erase the entire tail of a log probability.
            const sum = nodes[i - 1];
            const arg = required(values, nodes[i - 2].input[0]);
            const axes = sum.input[1] ? required(values, sum.input[1]) : undefined;
            outputs = executeOperator({ ...sum, opType: "ReduceLogSumExp" }, [arg, axes], version);
          } else {
            outputs = executeOperator(node, inputs, version);
          }
        }
        node.output.forEach((name, j) => {
          if (!name) return;
          if (!outputs[j]) throw new Error(`Missing result for "${name}".`);
          values.set(name, outputs[j]);
        });
        for (const name of schedule[i]) if (!keep.has(name)) values.delete(name);
      } catch (cause) {
        throw new ExecutionError(node, i, cause);
      }
    }
  }

  private loop(node: NodeProto, inputs: (Tensor | undefined)[], outer: Values, opsets: Opsets, depth: number): Tensor[] {
    const body = node.attribute.find(a => a.name === "body")!.g!;
    const [count, initial, ...state] = inputs;
    if (count && (count.type !== "int64" || count.size !== 1)) throw new Error("Expected an int64 loop count.");
    const limit = count ? Number(count.data[0]) : Infinity;
    let flag = initial ?? new Tensor("bool", [true], []);
    let carried = state.map(t => {
      if (!t) throw new Error("Expected a loop-carried value.");
      return t;
    });
    if (body.input.length !== inputs.length || body.output.length !== node.output.length + 1) {
      throw new Error("Loop body signature does not match its node.");
    }
    const scans = node.output.slice(state.length).map((): Tensor[] => []);
    for (let i = 0; i < limit && condition(flag); ++i) {
      if (i >= this.maxIterations) throw new Error(`Loop exceeds ${this.maxIterations} iterations.`);
      const values = new Map(outer);
      const args = [new Tensor("int64", [BigInt(i)], []), flag, ...carried];
      body.input.forEach((v, j) => values.set(v.name!, args[j]));
      const results = this.evaluate(body, values, opsets, depth);
      flag = results[0];
      carried = results.slice(1, 1 + state.length);
      scans.forEach((buffer, j) => append(buffer, results[1 + state.length + j]));
    }
    const stacked = scans.map((buffer, j) => stack(buffer, body.output[1 + state.length + j]));
    return [...carried, ...stacked];
  }
}

export function createSession(source: ModelSource, options?: SessionOptions): Session {
  return new Session(source, options);
}

export function runModel(source: ModelSource, feeds: Feeds = {}, options?: SessionOptions): Outputs {
  return createSession(source, options).run(feeds);
}
