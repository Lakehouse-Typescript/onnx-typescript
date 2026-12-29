import type { SparseTensorProto, StringStringEntryProto, TensorProto, TypeProto } from "./generated/onnx-ml_pb.js";
import { dataTypes, tensorType, type Fail, type Info } from "./schema.js";

const bitWidth = [0, 32, 8, 8, 16, 16, 32, 64, 0, 8, 16, 64, 32, 64, 64, 128, 16, 8, 8, 8, 8, 4, 4, 4, 8, 2, 2, 6, 6];
const minIr = [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 4, 9, 9, 9, 9, 10, 10, 11, 12, 13, 13, 14, 14];
const maxSize = (1n << 63n) - 1n;
const decoder = new TextDecoder("utf-8", { fatal: true });
const int32Ranges: Record<number, [number, number]> = {
  2: [0, 255], 3: [-128, 127], 4: [0, 65535], 5: [-32768, 32767], 6: [-2147483648, 2147483647],
  9: [0, 1], 10: [0, 65535], 16: [0, 65535],
  17: [0, 255], 18: [0, 255], 19: [0, 255], 20: [0, 255], 24: [0, 255], 27: [0, 63], 28: [0, 63],
};

export function checkKeys(entries: StringStringEntryProto[], path: string, fail: Fail) {
  const result = new Map<string, string>();
  entries.forEach(({ key = "", value = "" }, i) => {
    if (result.has(key)) fail("DUPLICATE_KEY", `${path}[${i}]`, `Duplicate key "${key}".`);
    result.set(key, value);
  });
  return result;
}

export class TensorChecks {
  constructor(private readonly ir: number, private readonly fail: Fail) {}

  private element(id: number | undefined, path: string) {
    if (!id || !dataTypes.has(id)) {
      this.fail("DATA_TYPE", path, `Expected a defined element type, found ${id ?? "none"}.`);
      return false;
    }
    if (this.ir < minIr[id]) this.fail("TYPE_VERSION", path, `${dataTypes.get(id)} requires IR version ${minIr[id]} or later.`);
    return true;
  }

  type(type: TypeProto | undefined, path: string, requireShape = false, depth = 0): Info {
    const entry = type?.value;
    if (depth > 100) {
      this.fail("NESTING", path, "Type nesting exceeds 100 levels.");
      return {};
    }
    if (!entry) {
      this.fail("MISSING_TYPE", path, "Expected a type declaration.");
      return {};
    }
    if (entry.case === "tensorType" || entry.case === "sparseTensorType") {
      const { elemType, shape } = entry.value;
      this.element(elemType, path);
      if (requireShape && !shape) this.fail("MISSING_SHAPE", path, "A graph tensor input or output needs a shape, including [] for a scalar.");
      const dims = shape?.dim.map(({ value }, i) => {
        if (value?.case === "dimValue") {
          if (value.value < 0n) this.fail("DIMENSION", `${path}.dim[${i}]`, "Dimensions must be nonnegative.");
          return value.value;
        }
        return undefined;
      });
      const signature = entry.case === "tensorType" ? tensorType(elemType) : `sparse_tensor(${dataTypes.get(elemType ?? 0)})`;
      return { type: signature, shape: dims };
    }
    if (entry.case === "opaqueType") {
      if (!entry.value.name) this.fail("MISSING_NAME", path, "Opaque types require a name.");
      return { type: `opaque(${entry.value.domain ?? ""},${entry.value.name ?? ""})` };
    }
    if (entry.case === "mapType") {
      const { keyType, valueType } = entry.value;
      if (!keyType || ![2, 3, 4, 5, 6, 7, 8, 12, 13].includes(keyType)) {
        this.fail("MAP_KEY", path, "Map keys must be integer or string values.");
      }
      const child = this.type(valueType, `${path}.valueType`, false, depth + 1);
      return { type: `map(${dataTypes.get(keyType ?? 0)},${child.type})` };
    }
    const child = this.type(entry.value.elemType, `${path}.elemType`, false, depth + 1);
    return { type: `${entry.case === "sequenceType" ? "seq" : "optional"}(${child.type})` };
  }

  private size(dims: bigint[], path: string) {
    if (dims.some(d => d < 0n)) {
      this.fail("DIMENSION", path, "Tensor dimensions must be nonnegative.");
      return undefined;
    }
    if (dims.includes(0n)) return 0n;
    let size = 1n;
    for (const d of dims) {
      size *= d;
      if (size > maxSize) {
        this.fail("TENSOR_SIZE", path, "Tensor element count exceeds the signed 64-bit range.");
        return undefined;
      }
    }
    return size;
  }

  tensor(t: TensorProto, path: string) {
    checkKeys(t.metadataProps, `${path}.metadataProps`, this.fail);
    const id = t.dataType ?? 0;
    let count = this.size(t.dims, path);
    if (!this.element(id, `${path}.dataType`) || count === undefined) return;
    if (t.segment) {
      const { begin, end } = t.segment;
      if (begin === undefined || end === undefined || begin < 0n || end < begin || end > count) {
        this.fail("TENSOR_SEGMENT", path, `Expected a segment between 0 and ${count}.`);
        return;
      }
      count = end - begin;
    }
    const fields = ["floatData", "doubleData", "int32Data", "int64Data", "uint64Data", "stringData", "rawData"] as const;
    const present = fields.filter(field => t[field]?.length);
    const width = bitWidth[id];
    const bytes = (count * BigInt(width) + 7n) / 8n;
    if (t.dataLocation === 1) {
      if (present.length || id === 8) this.fail("EXTERNAL_DATA", path, "External storage requires a fixed-width tensor with its payload in a separate file.");
      const data = checkKeys(t.externalData, `${path}.externalData`, this.fail);
      const location = data.get("location");
      if (!location || /^(?:[A-Za-z]+:|[/\\])|\x00/.test(location) || location.split(/[/\\]/).includes("..")) {
        this.fail("EXTERNAL_DATA", path, "External data needs a relative location inside the model directory.");
      }
      for (const key of ["offset", "length"]) {
        const raw = data.get(key);
        if (raw === undefined) continue;
        if (!/^\d{1,19}$/.test(raw) || BigInt(raw) > maxSize) this.fail("EXTERNAL_DATA", path, `Invalid external data ${key}.`);
        else if (key === "length" && BigInt(raw) !== bytes) this.fail("TENSOR_SIZE", path, `Expected ${bytes} bytes of external data.`);
      }
      return;
    }
    if (t.externalData.length || (t.dataLocation ?? 0) !== 0) this.fail("EXTERNAL_DATA", path, "Set dataLocation to EXTERNAL for external data.");
    if (t.rawData !== undefined && present.some(f => f !== "rawData")) {
      this.fail("TENSOR_STORAGE", path, "Use a single storage field for tensor data.");
      return;
    }
    if (present.length !== (count === 0n ? 0 : 1)) {
      this.fail("TENSOR_STORAGE", path, `Expected ${count === 0n ? "an empty payload" : "one data field"} for ${count} element(s), found ${present.length}.`);
      return;
    }
    if (count === 0n) return;
    const field = present[0];
    if (field === "rawData") {
      const raw = t.rawData!;
      if (id === 8) this.fail("TENSOR_STORAGE", path, "String tensors require stringData.");
      else if (BigInt(raw.length) !== bytes) this.fail("TENSOR_SIZE", path, `Expected ${bytes} raw bytes, found ${raw.length}.`);
      else if (id === 9 && raw.some(value => value > 1)) this.fail("TENSOR_RANGE", path, "Boolean bytes must be 0 or 1.");
      else if (width === 6 && (count * 6n) % 8n && raw[raw.length - 1] >> Number((count * 6n) % 8n)) {
        this.fail("TENSOR_STORAGE", path, "Float6 padding bits must be zero.");
      }
      return;
    }
    const expected = id === 1 || id === 14 ? "floatData" : id === 11 || id === 15 ? "doubleData"
      : id === 7 ? "int64Data" : id === 8 ? "stringData" : id === 12 || id === 13 ? "uint64Data" : "int32Data";
    if (field !== expected) {
      this.fail("TENSOR_STORAGE", path, `Expected ${expected} for ${dataTypes.get(id)}, found ${field}.`);
      return;
    }
    const entries = BigInt(t[field].length);
    const length = id === 14 || id === 15 ? 2n * count : count;
    // Packed 2/4-bit data can occupy either byte-sized or word-sized int32 entries.
    const packed = width === 2 || width === 4;
    if (packed ? entries !== (bytes + 3n) / 4n && entries !== bytes : entries !== length) {
      this.fail("TENSOR_SIZE", path, `Unexpected ${field} length ${entries} for ${count} ${dataTypes.get(id)} element(s).`);
    }
    const range = int32Ranges[id];
    if (range && t.int32Data.some(v => !Number.isInteger(v) || v < range[0] || v > range[1])) {
      this.fail("TENSOR_RANGE", path, `Expected ${dataTypes.get(id)} storage values between ${range[0]} and ${range[1]}.`);
    }
    if (id === 12 && t.uint64Data.some(v => v > 0xffff_ffffn)) this.fail("TENSOR_RANGE", path, "Value exceeds the uint32 range.");
    if (id === 8) {
      try {
        for (const bytes of t.stringData) decoder.decode(bytes);
      } catch {
        this.fail("TENSOR_STORAGE", path, "String tensors require UTF-8 data.");
      }
    }
  }

  sparse(t: SparseTensorProto, path: string) {
    const { values, indices, dims } = t;
    if (values) this.tensor(values, `${path}.values`);
    if (indices) this.tensor(indices, `${path}.indices`);
    if (!values || values.dims.length !== 1 || !dims.length || dims.some(d => d <= 0n)) {
      this.fail("SPARSE_SHAPE", path, "Sparse tensors require a vector of values and positive dense dimensions.");
      return;
    }
    const count = values.dims[0];
    const size = this.size(dims, path);
    if (size === undefined || (!indices && count === 0n)) return;
    if (!indices || indices.dataType !== 7 || indices.dims[0] !== count ||
      (indices.dims.length !== 1 && !(indices.dims.length === 2 && indices.dims[1] === BigInt(dims.length)))) {
      this.fail("SPARSE_INDICES", path, "Expected int64 indices of shape [nnz] or [nnz, rank].");
      return;
    }
    const limits = indices.dims.length === 1 ? [size] : dims;
    const raw = indices.rawData;
    const view = raw?.length ? new DataView(raw.buffer, raw.byteOffset, raw.byteLength) : undefined;
    const entries = view ? view.byteLength / 8 : indices.int64Data.length;
    if (!Number.isInteger(entries) || BigInt(limits.length) * count !== BigInt(entries)) return;
    let previous = -1n;
    for (let i = 0; i < entries; i += limits.length) {
      let index = 0n;
      for (const [j, limit] of limits.entries()) {
        const value = view ? view.getBigInt64(8 * (i + j), true) : indices.int64Data[i + j];
        if (value < 0n || value >= limit) {
          this.fail("SPARSE_INDICES", path, "Sparse indices are outside the dense tensor shape.");
          return;
        }
        index = index * limit + value;
      }
      if (index <= previous) {
        this.fail("SPARSE_INDICES", path, "Sparse indices must be strictly increasing in row-major order.");
        return;
      }
      previous = index;
    }
  }
}
