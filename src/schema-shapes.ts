import type { NodeProto } from "./generated/onnx-ml_pb.js";

// Unknown and symbolic dimensions can take any size during static checks.
type Dim = bigint | undefined;
export type Shape = Dim[];
type Problem = (message: string) => void;

function broadcast(a: Shape, b: Shape, bad: Problem): Shape {
  const rank = Math.max(a.length, b.length);
  const result: Shape = [];
  for (let i = rank; i > 0; i--) {
    const x = i > a.length ? 1n : a[a.length - i];
    const y = i > b.length ? 1n : b[b.length - i];
    if (x === 1n) result.push(y);
    else if (y === 1n || x === y) result.push(x);
    else if (x === undefined || y === undefined) result.push(x ?? y);
    else {
      bad(`Shapes [${a}] and [${b}] cannot broadcast together.`);
      result.push(undefined);
    }
  }
  return result;
}

function product(shape: Shape): Dim {
  let size = 1n;
  for (const dim of shape) {
    if (dim === undefined) return undefined;
    size *= dim;
    if (size > 0x7fff_ffff_ffff_ffffn) return undefined;
  }
  return size;
}

function reshape(input: Shape, target: bigint[], allowZero: boolean, bad: Problem): Shape | undefined {
  const inferred = target.indexOf(-1n);
  if (target.some(d => d < -1n) || target.lastIndexOf(-1n) !== inferred || (allowZero && inferred >= 0 && target.includes(0n))) {
    bad(`Invalid Reshape target [${target}].`);
    return;
  }
  const shape = target.map((d, i) => {
    if (d === -1n) return 1n;
    if (d !== 0n || allowZero) return d;
    if (i >= input.length) bad(`Reshape cannot copy axis ${i} from a rank-${input.length} input.`);
    return input[i];
  });
  const size = product(input);
  const requested = product(shape);
  if (inferred >= 0) {
    if (requested === 0n || (size !== undefined && requested !== undefined && size % requested !== 0n)) {
      bad(`Cannot infer dimension ${inferred} when reshaping [${input}] to [${target}].`);
      return;
    }
    shape[inferred] = size !== undefined && requested !== undefined ? size / requested : undefined;
  } else if (size !== undefined && requested !== undefined && size !== requested) {
    bad(`Reshape changes the number of elements from ${size} to ${requested}.`);
  }
  return shape;
}

const sameShape = new Set([
  "Abs", "Acos", "Acosh", "Asin", "Asinh", "Atan", "Atanh", "BatchNormalization", "Cast", "CastLike",
  "Ceil", "Celu", "Clip", "Cos", "Cosh", "Dropout", "Elu", "Erf", "Exp", "Floor", "Gelu", "HardSigmoid",
  "HardSwish", "Identity", "LeakyRelu", "LRN", "Shrink", "Log", "LogSoftmax", "Neg", "Not", "Reciprocal", "Relu", "Round",
  "Selu", "Sigmoid", "Sign", "Sin", "Sinh", "Softmax", "Softplus", "Softsign", "Sqrt", "Tan", "Tanh",
]);

const elementWise = new Set([
  "Add", "And", "Div", "Equal", "Greater", "GreaterOrEqual", "Less", "LessOrEqual", "Max", "Mean",
  "Min", "Mod", "Mul", "Or", "Pow", "Sub", "Sum", "Where", "Xor",
]);

export function inferShape(
  node: NodeProto, since: number, shapes: (Shape | undefined)[], bad: Problem, shapeValues?: bigint[],
): Shape | undefined {
  const op = node.opType!;
  const [a, b] = shapes;
  if (!a) return;
  if (sameShape.has(op)) return a;
  if (elementWise.has(op) && since >= 7 && shapes.every(s => s !== undefined)) {
    return shapes.reduce((x, y) => broadcast(x, y, bad));
  }
  if (node.attribute.some(attr => attr.refAttrName)) return;
  const attrs = new Map(node.attribute.map(attr => [attr.name, attr]));
  if (op === "Reshape") {
    if (b && b.length !== 1) bad("Reshape requires a one-dimensional shape tensor.");
    const target = since < 5 ? attrs.get("shape")?.ints : shapeValues;
    if (target) return reshape(a, target, Boolean(attrs.get("allowzero")?.i), bad);
  }
  if (op === "Gather" && b) {
    const raw = Number(attrs.get("axis")?.i ?? 0n);
    const axis = raw < 0 ? raw + a.length : raw;
    if (axis < 0 || axis >= a.length) {
      bad(`Gather axis ${raw} is out of bounds for rank ${a.length}.`);
      return;
    }
    return [...a.slice(0, axis), ...b, ...a.slice(axis + 1)];
  }
  if (op === "Size") return [];
  if (op === "Shape") {
    const start = Number(attrs.get("start")?.i ?? 0n);
    const end = Number(attrs.get("end")?.i ?? BigInt(a.length));
    return [BigInt(a.slice(start, end).length)];
  }
  if (op === "MatMul" || op === "Gemm") {
    if (!b) return;
    if (!a.length || !b.length || (op === "Gemm" && ((since < 29 && a.length !== 2) || b.length !== 2))) {
      bad(`${op} cannot multiply shapes [${a}] and [${b}].`);
      return;
    }
    const left = op === "Gemm" && attrs.get("transA")?.i && a.length > 1
      ? [...a.slice(0, -2), a.at(-1), a.at(-2)] : a;
    const right = op === "Gemm" && attrs.get("transB")?.i ? b.slice().reverse() : b;
    const x = left.at(-1);
    const y = right.length === 1 ? right[0] : right.at(-2);
    if (x !== undefined && y !== undefined && x !== y) bad(`${op} inner dimensions differ (${x} and ${y}).`);
    const result = broadcast(left.slice(0, -2), right.slice(0, -2), bad);
    if (left.length > 1) result.push(left.at(-2));
    if (right.length > 1) result.push(right.at(-1));
    if (op === "Gemm" && shapes[2]) {
      const bias = shapes[2];
      if (bias.length > result.length || bias.some((dim, i) => {
        const target = result[i + result.length - bias.length];
        return dim !== undefined && target !== undefined && dim !== 1n && dim !== target;
      })) bad(`Gemm cannot broadcast bias [${bias}] to [${result}].`);
    }
    return result;
  }
  if (op === "Transpose") {
    const perm = attrs.get("perm")?.ints.map(Number);
    if (!perm) return a.slice().reverse();
    if (perm.length !== a.length || new Set(perm).size !== a.length || perm.some(d => d < 0 || d >= a.length)) {
      bad(`Transpose requires a permutation of ${a.length} axes.`);
      return;
    }
    return perm.map(d => a[d]);
  }
  if (op === "Flatten" || op === "Concat") {
    const raw = Number(attrs.get("axis")?.i ?? 1n);
    const axis = raw < 0 ? raw + a.length : raw;
    if (axis < 0 || axis > a.length || (op === "Concat" && axis === a.length)) {
      bad(`${op} axis ${raw} is out of bounds for rank ${a.length}.`);
      return;
    }
    if (op === "Flatten") return [product(a.slice(0, axis)), product(a.slice(axis))];
    const result = a.slice();
    for (const shape of shapes.slice(1)) {
      if (!shape) return;
      if (shape.length !== a.length) {
        bad("Concat requires inputs of equal rank.");
        return;
      }
      shape.forEach((dim, index) => {
        const prior = result[index];
        if (index === axis) result[index] = dim === undefined || prior === undefined ? undefined : prior + dim;
        else if (prior === undefined) result[index] = dim;
        else if (dim !== undefined && dim !== prior) bad(`Concat has inconsistent dimensions along axis ${index}.`);
      });
    }
    return result;
  }
  return undefined;
}
