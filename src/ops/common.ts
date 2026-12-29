import { MAX_OUTPUT_ELEMENTS } from "../limits.js";
import type { AttributeProto, NodeProto } from "../generated/onnx-ml_pb.js";
import { Tensor, elementCount, type DataType } from "../tensor.js";

export type Dims = readonly number[];
export type Scalar = number | bigint | string;
export type Kernel = (ctx: Context) => Tensor | Tensor[];

export class Context {
  readonly node: NodeProto;
  readonly inputs: (Tensor | undefined)[];
  readonly opset: number;
  readonly op: string;

  constructor(node: NodeProto, inputs: (Tensor | undefined)[], opset: number) {
    this.node = node;
    this.inputs = inputs;
    this.opset = opset;
    this.op = node.opType ?? "";
  }

  attr(name: string): AttributeProto | undefined {
    return this.node.attribute.find(a => a.name === name);
  }

  int(name: string, fallback?: number): number {
    const value = this.attr(name)?.i ?? fallback;
    if (value == null) throw new Error(`${this.op} requires attribute ${name}`);
    return Number(value);
  }

  float(name: string, fallback: number): number {
    return this.attr(name)?.f ?? fallback;
  }

  list(name: string): number[] | undefined {
    return this.attr(name)?.ints.map(Number);
  }

  input(i = 0): Tensor {
    const x = this.inputs[i];
    if (!x) throw new Error(`${this.op} requires input ${i}`);
    return x;
  }

  matching(start = 0): Tensor[] {
    const first = this.input(start);
    const result = [first];
    // Optional inputs may be encoded as a trailing empty name.
    let end = this.inputs.length;
    while (end > start && !this.inputs[end - 1]) end--;
    for (let i = start + 1; i < end; i++) {
      const next = this.input(i);
      if (next.type !== first.type) throw new Error(`${this.op} expects matching input types`);
      result.push(next);
    }
    return result;
  }
}

export function axisIndex(axis: number, rank: number, allowEnd = false): number {
  if (!Number.isInteger(axis) || axis < -rank || axis >= rank + Number(allowEnd)) {
    throw new Error(`Axis ${axis} is out of range for rank ${rank}`);
  }
  return axis < 0 ? axis + rank : axis;
}

export function axesOf(axes: Dims, rank: number): number[] {
  const normalized = axes.map(a => axisIndex(a, rank));
  if (new Set(normalized).size !== normalized.length) throw new Error("Duplicate axes");
  return normalized;
}

export function vector(tensor: Tensor, allowInt32 = false): number[] {
  if (tensor.dims.length !== 1 || (tensor.type !== "int64" && !(allowInt32 && tensor.type === "int32"))) {
    throw new Error(`Expected a one-dimensional ${allowInt32 ? "int32 or " : ""}int64 tensor`);
  }
  return Array.from(tensor.data as ArrayLike<Scalar>, Number);
}

export function isBig(type: DataType): boolean {
  return type === "int64" || type === "uint64";
}

const numericArrays = {
  int8: Int8Array, uint8: Uint8Array, int16: Int16Array, uint16: Uint16Array,
  int32: Int32Array, uint32: Uint32Array, bool: Uint8Array, float16: Float64Array,
  bfloat16: Float64Array, float32: Float32Array, float64: Float64Array,
};

// Let typed arrays apply integer truncation and wrapping before Tensor checks the values.
export function generate(type: DataType, dims: Dims, at: (i: number) => Scalar): Tensor {
  const n = outputSize(dims);
  if (type === "string") {
    const out = new Array<string>(n);
    for (let i = 0; i < n; i++) out[i] = String(at(i));
    return new Tensor(type, out, dims);
  }
  if (type === "int64" || type === "uint64") {
    const out = type === "int64" ? new BigInt64Array(n) : new BigUint64Array(n);
    for (let i = 0; i < n; i++) {
      const v = at(i);
      out[i] = typeof v === "bigint" ? v : BigInt(Math.trunc(Number(v)));
    }
    return new Tensor(type, out, dims);
  }
  const out = new numericArrays[type](n);
  for (let i = 0; i < n; i++) out[i] = Number(at(i));
  return new Tensor(type, out, dims);
}

export function strides(dims: Dims): number[] {
  const result = new Array<number>(dims.length);
  let stride = 1;
  for (let i = dims.length - 1; i >= 0; i--) {
    result[i] = stride;
    stride *= dims[i]!;
  }
  return result;
}

// Map a flat output index to a source using one source stride per output axis.
export function offset(index: number, dims: Dims, sourceStrides: Dims): number {
  let result = 0;
  for (let a = dims.length - 1; a >= 0; a--) {
    result += (index % dims[a]!) * sourceStrides[a]!;
    index = Math.floor(index / dims[a]!);
  }
  return result;
}

export function broadcast(shapes: readonly Dims[]): number[] {
  const rank = shapes.reduce((n, d) => Math.max(n, d.length), 0);
  const result = new Array<number>(rank).fill(1);
  for (const shape of shapes) {
    shape.forEach((n, i) => {
      const a = rank - shape.length + i;
      if (result[a] === 1) result[a] = n;
      else if (n !== 1 && n !== result[a]) throw new Error(`Cannot broadcast shapes ${shapes.map(d => `[${d}]`).join(", ")}`);
    });
  }
  return result;
}

export function broadcastIndex(shape: Dims, target: Dims): (i: number) => number {
  const pad = target.length - shape.length;
  if (pad < 0 || shape.some((n, i) => n !== 1 && n !== target[i + pad])) {
    throw new Error(`Cannot broadcast [${shape}] to [${target}]`);
  }
  if (pad === 0 && shape.every((n, i) => n === target[i])) return i => i;
  if (shape.every(n => n === 1)) return () => 0;
  const steps = strides(shape).map((s, i) => shape[i] === 1 ? 0 : s);
  const aligned = [...new Array<number>(pad).fill(0), ...steps];
  return i => offset(i, target, aligned);
}

export function outputSize(dims: Dims): number {
  const size = elementCount(dims);
  if (size > MAX_OUTPUT_ELEMENTS) throw new Error(`Output exceeds the limit of ${MAX_OUTPUT_ELEMENTS} elements`);
  return size;
}
