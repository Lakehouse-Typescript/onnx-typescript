import type { GraphProto, ValueInfoProto } from "./generated/onnx-ml_pb.js";
import { type Context, axisIndex, generate, outputSize } from "./ops/common.js";
import { Tensor, dataType, elementCount } from "./tensor.js";

type Body = (graph: GraphProto, args: Tensor[]) => Tensor[];

function take(t: Tensor, axis: number, pos: number): Tensor {
  const dims = t.dims.filter((_, i) => i !== axis);
  const inner = elementCount(t.dims.slice(axis + 1));
  return generate(t.type, dims, i => t.data[(Math.floor(i / inner) * t.dims[axis] + pos) * inner + i % inner]);
}

export function stack(scan: Tensor[], info: ValueInfoProto, axis = 0, reverse = false): Tensor {
  if (!scan.length) {
    const t = info.type?.value;
    if (t?.case !== "tensorType" || !t.value.shape) throw new Error("Empty scan requires a declared tensor shape.");
    const shape = t.value.shape.dim.map(d => {
      if (d.value?.case !== "dimValue") throw new Error("Empty scan requires concrete dimensions.");
      return Number(d.value.value);
    });
    shape.splice(axisIndex(axis, shape.length + 1), 0, 0);
    return new Tensor(dataType(t.value.elemType!), [], shape);
  }
  const first = scan[0];
  axis = axisIndex(axis, first.dims.length + 1);
  const inner = elementCount(first.dims.slice(axis));
  const dims = [...first.dims];
  dims.splice(axis, 0, scan.length);
  return generate(first.type, dims, i => {
    const j = Math.floor(i / inner) % scan.length;
    const offset = Math.floor(i / (scan.length * inner)) * inner + i % inner;
    return scan[reverse ? scan.length - j - 1 : j].data[offset];
  });
}

export function append(scan: Tensor[], t: Tensor) {
  const first = scan[0];
  if (first && (first.type !== t.type || first.dims.join() !== t.dims.join())) {
    throw new Error("Scan shape or type changed between iterations.");
  }
  outputSize([scan.length + 1, ...t.dims]);
  scan.push(t);
}

/** Scan 9+ traverses independent input axes with a fixed number of state tensors. */
export function scan(ctx: Context, run: Body, maxIterations: number): Tensor[] {
  if (ctx.opset === 8) return batchedScan(ctx, run, maxIterations);
  const body = ctx.attr("body")!.g!;
  const n = ctx.int("num_scan_inputs");
  const states = ctx.inputs.length - n;
  const outputs = ctx.node.output.length - states;
  if (n <= 0 || states < 0 || outputs < 0 || body.input.length !== ctx.inputs.length || body.output.length !== ctx.node.output.length) {
    throw new Error("Scan body signature does not match its node.");
  }
  const list = (name: string, size: number): number[] => {
    const entries = ctx.list(name) ?? new Array<number>(size).fill(0);
    if (entries.length !== size || (name.endsWith("directions") && entries.some(d => d !== 0 && d !== 1))) {
      throw new Error(`Invalid ${name} for Scan.`);
    }
    return entries;
  };
  const inputs = ctx.inputs.map((_, i) => ctx.input(i));
  const sequences = inputs.slice(states);
  const axes = list("scan_input_axes", n).map((axis, j) => axisIndex(axis, sequences[j].dims.length));
  const length = sequences[0].dims[axes[0]];
  if (sequences.some((x, j) => x.dims[axes[j]] !== length)) throw new Error("Scan inputs have different sequence lengths.");
  if (length > maxIterations) throw new Error(`Scan exceeds ${maxIterations} iterations.`);
  const directions = list("scan_input_directions", n);
  const outAxes = list("scan_output_axes", outputs);
  const outDirections = list("scan_output_directions", outputs);
  const buffers = Array.from({ length: outputs }, (): Tensor[] => []);
  let state = inputs.slice(0, states);
  for (let i = 0; i < length; ++i) {
    const slices = sequences.map((x, j) => take(x, axes[j], directions[j] ? length - 1 - i : i));
    const result = run(body, [...state, ...slices]);
    state = result.slice(0, states);
    buffers.forEach((buffer, j) => append(buffer, result[states + j]));
  }
  return [...state, ...buffers.map((b, j) => stack(b, body.output[states + j], outAxes[j], Boolean(outDirections[j])))];
}

// Scan 8 uses fixed batch and sequence axes and may provide a length per batch.
function batchedScan(ctx: Context, run: Body, maxIterations: number): Tensor[] {
  const body = ctx.attr("body")!.g!;
  const lengths = ctx.inputs[0];
  const inputs = ctx.inputs.slice(1).map((_, i) => ctx.input(i + 1));
  const n = ctx.int("num_scan_inputs");
  const states = inputs.length - n;
  const sequences = inputs.slice(states);
  const [batch, width] = sequences[0].dims;
  const directions = ctx.list("directions") ?? sequences.map(() => 0);
  if (!batch || width === undefined || inputs.some(x => x.dims[0] !== batch)
      || sequences.some(x => x.dims[1] !== width) || directions.length !== n
      || directions.some(d => d !== 0 && d !== 1)) {
    throw new Error("Scan 8 requires a common nonempty batch and sequence length.");
  }
  if (lengths && (lengths.type !== "int64" || lengths.dims.length !== 1 || lengths.size !== batch)) {
    throw new Error("Scan 8 expects one int64 length per batch.");
  }
  const outputs = body.output.map((): Tensor[] => []);
  for (let b = 0; b < batch; ++b) {
    const length = lengths ? Number(lengths.data[b]) : width;
    if (length < 0 || length > width || length > maxIterations) throw new Error("Scan sequence length is out of range.");
    let state = inputs.slice(0, states).map(x => take(x, 0, b));
    const rows = sequences.map(x => take(x, 0, b));
    const scans = body.output.slice(states).map((): Tensor[] => []);
    for (let i = 0; i < length; ++i) {
      const step = rows.map((x, j) => take(x, 0, directions[j] ? length - 1 - i : i));
      const result = run(body, [...state, ...step]);
      state = result.slice(0, states);
      scans.forEach((buffer, j) => append(buffer, result[states + j]));
    }
    state.forEach((t, j) => append(outputs[j], t));
    scans.forEach((buffer, j) => {
      const t = stack(buffer, body.output[states + j]);
      const padded = length === width ? t : generate(t.type, [width, ...t.dims.slice(1)],
        i => i < t.size ? t.data[i] : t.type === "string" ? "" : 0);
      append(outputs[states + j], padded);
    });
  }
  return outputs.map((buffer, i) => stack(buffer, body.output[i]));
}
