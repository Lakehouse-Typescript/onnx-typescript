import { TensorProto, TensorProto_DataType as Type } from "./generated/onnx-ml_pb.js";

const ids = {
  float32: Type.FLOAT, float64: Type.DOUBLE, float16: Type.FLOAT16, bfloat16: Type.BFLOAT16,
  int8: Type.INT8, uint8: Type.UINT8, int16: Type.INT16, uint16: Type.UINT16,
  int32: Type.INT32, uint32: Type.UINT32, int64: Type.INT64, uint64: Type.UINT64,
  bool: Type.BOOL, string: Type.STRING,
};
export type DataType = keyof typeof ids;
const types = new Map<number, DataType>(Object.entries(ids).map(([type, id]) => [id, type as DataType]));

export function dataType(id: number): DataType {
  const type = types.get(id);
  if (!type) throw new TypeError(`Unsupported ONNX tensor data type ${id}`);
  return type;
}

export function dataTypeId(type: DataType): number {
  if (!Object.hasOwn(ids, type)) throw new TypeError(`Unsupported tensor data type ${type}`);
  return ids[type];
}

export function elementCount(dims: readonly number[]): number {
  for (const dim of dims) {
    if (!Number.isSafeInteger(dim) || dim < 0) throw new RangeError(`Invalid tensor dimension ${dim}`);
  }
  if (dims.includes(0)) return 0;
  const size = dims.reduce((count, dim) => count * dim, 1);
  if (!Number.isSafeInteger(size)) throw new RangeError("Tensor element count exceeds the safe integer range");
  return size;
}

const arrays = {
  float32: Float32Array, float64: Float64Array, float16: Float32Array, bfloat16: Float32Array,
  int8: Int8Array, uint8: Uint8Array, int16: Int16Array, uint16: Uint16Array,
  int32: Int32Array, uint32: Uint32Array, int64: BigInt64Array, uint64: BigUint64Array,
  bool: Uint8Array,
};
export type TensorData = Float32Array | Float64Array | Int8Array | Uint8Array | Int16Array | Uint16Array
  | Int32Array | Uint32Array | BigInt64Array | BigUint64Array | string[];
type Values = ArrayLike<number | bigint | string | boolean>;
type HalfType = "float16" | "bfloat16";

// Round directly from binary64. An intermediate float32 can turn a near tie into an exact tie.
const scratch = new DataView(new ArrayBuffer(8));
function halfBits(x: number, type: HalfType): number {
  const fraction = type === "float16" ? 10 : 7;
  const bias = type === "float16" ? 15 : 127;
  const sign = x < 0 || Object.is(x, -0) ? 0x8000 : 0;
  if (Number.isNaN(x)) return type === "float16" ? 0x7e00 : 0x7fc0;
  scratch.setFloat64(0, Math.abs(x));
  const exponent = Math.max((scratch.getUint32(0) >>> 20) - 1023, 1 - bias);
  if (exponent > bias) return sign | ((2 * bias + 1) << fraction);
  const significand = Math.abs(x) * 2 ** (fraction - exponent);
  const whole = Math.floor(significand);
  const remainder = significand - whole;
  const increment = remainder > 0.5 || (remainder === 0.5 && (whole & 1) !== 0);
  return sign | (((exponent + bias - 1) << fraction) + whole + Number(increment));
}

function halfValue(bits: number, type: HalfType): number {
  const fraction = type === "float16" ? 10 : 7;
  const bias = type === "float16" ? 15 : 127;
  const sign = bits & 0x8000 ? -1 : 1;
  const exponent = (bits & 0x7fff) >>> fraction;
  const mantissa = bits & ((1 << fraction) - 1);
  if (exponent === 2 * bias + 1) return mantissa === 0 ? sign * Infinity : NaN;
  if (exponent === 0) return sign * mantissa * 2 ** (1 - bias - fraction);
  return sign * ((1 << fraction) + mantissa) * 2 ** (exponent - bias - fraction);
}

export function roundHalf(value: number, type: HalfType): number {
  return halfValue(halfBits(value, type), type);
}

export function encodeHalf(type: HalfType, data: ArrayLike<number>): Uint16Array {
  const words = new Uint16Array(data.length);
  for (let i = 0; i < data.length; i++) words[i] = halfBits(data[i], type);
  return words;
}

export function decodeHalf(type: HalfType, words: ArrayLike<number>): Float32Array {
  const values = new Float32Array(words.length);
  for (let i = 0; i < words.length; i++) {
    const bits = words[i];
    if (!Number.isInteger(bits) || bits < 0 || bits > 0xffff) throw new RangeError(`Invalid ${type} bits ${bits}`);
    values[i] = halfValue(bits, type);
  }
  return values;
}

function checkedString(value: unknown, index: number): string {
  if (typeof value !== "string" || /[\ud800-\udfff]/u.test(value)) {
    throw new TypeError(`Expected a Unicode string at tensor element ${index}`);
  }
  return value;
}

function copyData(type: DataType, values: Values): TensorData {
  if (type === "string") return Array.from(values, checkedString);
  if (type === "int64" || type === "uint64") {
    const ArrayType = arrays[type];
    if (values instanceof ArrayType) return new ArrayType(values);
    const result = new ArrayType(values.length);
    for (let i = 0; i < values.length; i++) {
      const value = values[i];
      if (typeof value !== "bigint" && (typeof value !== "number" || !Number.isSafeInteger(value))) {
        throw new TypeError(`Expected bigint or a safe integer at ${type} element ${i}`);
      }
      const exact = BigInt(value);
      result[i] = exact;
      if (result[i] !== exact) throw new RangeError(`Value ${value} exceeds ${type} range at element ${i}`);
    }
    return result;
  }

  const ArrayType = arrays[type];
  const half = type === "float16" || type === "bfloat16";
  if (!half && type !== "bool" && values instanceof ArrayType) return new ArrayType(values);
  const result = new ArrayType(values.length);
  for (let i = 0; i < values.length; i++) {
    const value = values[i];
    if (type === "bool") {
      if (value !== 0 && value !== 1 && typeof value !== "boolean") {
        throw new TypeError(`Expected boolean or 0/1 at bool element ${i}`);
      }
      result[i] = Number(value);
    } else if (half || type === "float32" || type === "float64") {
      if (typeof value !== "number") throw new TypeError(`Expected a number at ${type} element ${i}`);
      result[i] = half ? roundHalf(value, type) : value;
    } else {
      if (typeof value !== "number" && typeof value !== "bigint") {
        throw new TypeError(`Expected an integer at ${type} element ${i}`);
      }
      result[i] = Number(value);
      if (result[i] !== Number(value)) throw new RangeError(`Invalid ${type} value ${value} at element ${i}`);
    }
  }
  return result;
}

/** A dense row-major tensor. Empty dimensions describe a scalar. */
export class Tensor {
  readonly type: DataType;
  readonly data: TensorData;
  readonly dims: readonly number[];
  readonly size: number;

  constructor(type: DataType, data: Values, dims: readonly number[]) {
    dataTypeId(type);
    this.type = type;
    this.dims = Object.freeze([...dims]);
    this.size = elementCount(this.dims);
    if (data.length !== this.size) {
      throw new RangeError(`Expected ${this.size} values for ${type}[${dims.join(", ")}], got ${data.length}`);
    }
    this.data = copyData(type, data);
  }
}

const littleEndian = new Uint8Array(new Uint16Array([1]).buffer)[0] === 1;
function swapEndian(bytes: Uint8Array, width: number): void {
  for (let i = 0; i < bytes.length; i += width) bytes.subarray(i, i + width).reverse();
}

const fields = ["floatData", "doubleData", "int32Data", "int64Data", "uint64Data", "stringData"] as const;
function storageField(type: DataType): (typeof fields)[number] {
  switch (type) {
    case "float32": return "floatData";
    case "float64": return "doubleData";
    case "int64": return "int64Data";
    case "uint32":
    case "uint64": return "uint64Data";
    case "string": return "stringData";
    default: return "int32Data";
  }
}

function readRaw(type: Exclude<DataType, "string">, raw: Uint8Array, size: number) {
  const ArrayType = type === "float16" || type === "bfloat16" ? Uint16Array : arrays[type];
  const width = ArrayType.BYTES_PER_ELEMENT;
  if (raw.byteLength / width !== size) {
    throw new RangeError(`Expected ${size * width} raw bytes for ${type}, got ${raw.byteLength}`);
  }
  // A protobuf byte field can begin at any offset in a larger file.
  if (littleEndian && raw.byteOffset % width === 0 && raw.buffer instanceof ArrayBuffer) {
    return new ArrayType(raw.buffer, raw.byteOffset, size);
  }
  const bytes = new Uint8Array(raw);
  if (!littleEndian) swapEndian(bytes, width);
  return new ArrayType(bytes.buffer, bytes.byteOffset, size);
}

const decoder = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
const encoder = new TextEncoder();

/** Decode a dense TensorProto whose storage is already in memory. */
export function tensorFromProto(proto: TensorProto): Tensor {
  const type = dataType(proto.dataType ?? 0);
  const dims = proto.dims.map(Number);
  const size = elementCount(dims);
  if (proto.segment) throw new TypeError("Segmented tensor storage is unsupported");
  if (proto.dataLocation === 1 || proto.externalData.length) {
    throw new TypeError(`Resolve external tensor data for '${proto.name ?? ""}' before decoding`);
  }
  const field = storageField(type);
  for (const key of fields) {
    if (proto[key].length && (key !== field || proto.rawData !== undefined)) {
      throw new TypeError(`Unexpected ${key} for ${type} tensor using ${proto.rawData ? "rawData" : field}`);
    }
  }
  if (proto.rawData === undefined && proto[field].length !== size) {
    throw new RangeError(`Expected ${size} values in ${field}, got ${proto[field].length}`);
  }
  if (type === "string") {
    if (proto.rawData !== undefined) throw new TypeError("String tensors require stringData");
    return new Tensor(type, proto.stringData.map(bytes => decoder.decode(bytes)), dims);
  }
  const values = proto.rawData !== undefined
    ? readRaw(type, proto.rawData, size)
    : proto[field as Exclude<typeof field, "stringData">];
  if (type === "float16" || type === "bfloat16") {
    return new Tensor(type, decodeHalf(type, values as ArrayLike<number>), dims);
  }
  return new Tensor(type, values, dims);
}

/** Encode a standalone TensorProto with portable little-endian storage. */
export function tensorToProto(tensor: Tensor, name?: string): TensorProto {
  const { type, data, dims } = tensor;
  if (data.length !== tensor.size) throw new RangeError("Tensor storage length changed after construction");
  if (type === "bool" && (data as Uint8Array).some(x => x > 1)) throw new TypeError("Expected bool storage to contain 0 or 1");
  const proto = TensorProto.create({ dataType: dataTypeId(type), dims: dims.map(BigInt) });
  if (name !== undefined) proto.name = name;
  if (Array.isArray(data)) {
    proto.stringData = data.map((value, index) => encoder.encode(checkedString(value, index)));
  } else if (data.length) {
    const stored = type === "float16" || type === "bfloat16"
      ? encodeHalf(type, data as Float32Array)
      : data;
    proto.rawData = new Uint8Array(new Uint8Array(stored.buffer, stored.byteOffset, stored.byteLength));
    if (!littleEndian) swapEndian(proto.rawData, stored.BYTES_PER_ELEMENT);
  }
  return proto;
}
