import { defaultRegistry, parseMessageJson, parseMessageText, stringifyMessageText } from "buffers-protocol/runtime";
import { ModelProto, type TensorProto } from "./generated/onnx-ml_pb.js";

export interface DecodeOptions {
  /** Maximum size of the serialized model. Defaults to the protobuf size limit. */
  maxBytes?: number;
  /** Maximum nesting of protobuf messages. */
  recursionLimit?: number;
}

export function decodeModel(bytes: Uint8Array | ArrayBuffer, options: DecodeOptions = {}): ModelProto {
  return ModelProto.decode(bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes), {
    maxBytes: options.maxBytes ?? 0x7fff_ffff,
    recursionLimit: options.recursionLimit ?? 100,
  });
}

export function encodeModel(model: ModelProto): Uint8Array {
  return ModelProto.encode(model);
}

/** Accept a ProtoJSON object or serialized JSON, including snake_case ONNX field names. */
export function modelFromJson(value: unknown): ModelProto {
  const options = { rejectDuplicateFields: true };
  if (typeof value === "string") {
    return parseMessageJson(defaultRegistry, "onnx.ModelProto", value, options) as unknown as ModelProto;
  }
  return ModelProto.fromJson(value, options);
}

export function modelToJson(model: ModelProto) {
  return ModelProto.toJson(model);
}

export function modelFromText(text: string, options?: DecodeOptions): ModelProto {
  return parseMessageText(defaultRegistry, "onnx.ModelProto", text, options) as unknown as ModelProto;
}

export function modelToText(model: ModelProto): string {
  return stringifyMessageText(defaultRegistry, "onnx.ModelProto", model);
}

export type ModelSource = ModelProto | Uint8Array | ArrayBuffer;

export function asModel(source: ModelSource): ModelProto {
  return source instanceof Uint8Array || source instanceof ArrayBuffer ? decodeModel(source) : source;
}

export type ExternalData = Readonly<Record<string, Uint8Array>>;

/** External locations are keys in an explicit map. The library performs no file or network I/O. */
export function resolveTensor(proto: TensorProto, files: ExternalData): TensorProto {
  if (proto.dataLocation !== 1) return proto;
  const fields = new Map(proto.externalData.map(field => [field.key, field.value]));
  const location = fields.get("location");
  if (!location || !Object.hasOwn(files, location) || !(files[location] instanceof Uint8Array)) {
    throw new Error(`Provide external data for "${location}" (tensor "${proto.name ?? ""}").`);
  }
  const data = files[location];
  function readOffset(key: string, fallback: number) {
    const value = fields.get(key);
    if (value === undefined) return fallback;
    if (!/^\d+$/.test(value) || !Number.isSafeInteger(Number(value))) {
      throw new RangeError(`Invalid ${key} for external data "${location}".`);
    }
    return Number(value);
  }
  const start = readOffset("offset", 0);
  const size = readOffset("length", data.length - start);
  if (start > data.length || size > data.length - start) {
    throw new RangeError(`External tensor "${proto.name ?? ""}" exceeds the size of "${location}".`);
  }
  return { ...proto, dataLocation: 0, externalData: [], rawData: data.subarray(start, start + size) };
}
