import {
  AttributeProto_AttributeType, TensorProto_DataType,
  type AttributeProto, type GraphProto, type NodeProto, type TensorProto, type TypeProto, type ValueInfoProto,
} from "./generated/onnx-ml_pb.js";
import { asModel, type ModelSource } from "./model.js";

const names = new Map<number, string>(Object.entries(TensorProto_DataType).map(([k, n]) => [n, k.toLowerCase()]));
names.set(1, "float32");
names.set(11, "float64");
const attrNames = new Map<number, string>(Object.entries(AttributeProto_AttributeType).map(([k, n]) => [n, k.toLowerCase()]));

function typeName(id?: number) {
  return names.get(id ?? 0) ?? `type(${id})`;
}

// Keep summaries JSON-compatible without silently rounding large identifiers or dimensions.
function integer(n: bigint) {
  return Number.isSafeInteger(Number(n)) ? Number(n) : n.toString();
}

function describeType(type?: TypeProto): string {
  const v = type?.value;
  switch (v?.case) {
    case "tensorType": return typeName(v.value.elemType);
    case "sparseTensorType": return `sparse<${typeName(v.value.elemType)}>`;
    case "sequenceType": return `sequence<${describeType(v.value.elemType)}>`;
    case "optionalType": return `optional<${describeType(v.value.elemType)}>`;
    case "mapType": return `map<${typeName(v.value.keyType)}, ${describeType(v.value.valueType)}>`;
    case "opaqueType": return `opaque<${v.value.domain ?? ""}:${v.value.name ?? ""}>`;
    default: return "unknown";
  }
}

function describeValue(value: ValueInfoProto) {
  const type = value.type?.value;
  const shape = type?.case === "tensorType" || type?.case === "sparseTensorType" ? type.value.shape : undefined;
  return {
    name: value.name ?? "",
    type: describeType(value.type),
    shape: shape?.dim.map(({ value: d }) => d?.case === "dimValue" ? integer(d.value) : d?.value ?? null) ?? null,
  };
}

function describeTensor(tensor: TensorProto) {
  return {
    name: tensor.name ?? "",
    type: typeName(tensor.dataType),
    shape: tensor.dims.map(integer),
    elements: integer(tensor.dims.reduce((a, b) => a * b, 1n)),
    external: tensor.dataLocation === 1 ? tensor.externalData.find(e => e.key === "location")?.value : undefined,
  };
}

const decoder = new TextDecoder();
function describeAttribute(a: AttributeProto) {
  const type = attrNames.get(a.type ?? 0) ?? "unknown";
  const base = { name: a.name ?? "", type };
  if (a.refAttrName) return { ...base, reference: a.refAttrName };
  if (a.t) return { ...base, value: describeTensor(a.t) };
  if (a.g) return { ...base, graph: a.g.name, nodeCount: a.g.node.length };
  if (a.i !== undefined) return { ...base, value: integer(a.i) };
  if (a.f !== undefined) return { ...base, value: Number.isFinite(a.f) ? a.f : String(a.f) };
  if (a.s) return { ...base, value: decoder.decode(a.s.subarray(0, 256)), byteLength: a.s.length };
  if (a.ints.length) return { ...base, value: a.ints.slice(0, 16).map(integer), count: a.ints.length };
  if (a.floats.length) return { ...base, value: a.floats.slice(0, 16), count: a.floats.length };
  if (a.strings.length) return { ...base, value: a.strings.slice(0, 16).map(s => decoder.decode(s.subarray(0, 256))), count: a.strings.length };
  return base;
}

function describeNode(node: NodeProto, index: number) {
  return {
    index, name: node.name ?? "", domain: node.domain ?? "", opType: node.opType ?? "",
    inputs: [...node.input], outputs: [...node.output], attributes: node.attribute.map(describeAttribute),
  };
}

export function inspectGraph(graph: GraphProto) {
  const operators = new Map<string, number>();
  for (const n of graph.node) {
    const key = (n.domain ? n.domain + "::" : "") + (n.opType ?? "");
    operators.set(key, (operators.get(key) ?? 0) + 1);
  }
  const initializers = graph.initializer.map(describeTensor);
  const sparseInitializers = graph.sparseInitializer.map(s => ({
    name: s.values?.name ?? "", type: typeName(s.values?.dataType), shape: s.dims.map(integer),
    nonzero: s.values?.dims[0] === undefined ? null : integer(s.values.dims[0]),
  }));
  const defaults = new Set([...initializers, ...sparseInitializers].map(t => t.name));
  return {
    name: graph.name ?? "", description: graph.docString,
    inputs: graph.input.map(v => ({ ...describeValue(v), hasDefault: defaults.has(v.name ?? "") })),
    outputs: graph.output.map(describeValue), values: graph.valueInfo.map(describeValue),
    nodeCount: graph.node.length, operators: Object.fromEntries(operators), nodes: graph.node.map(describeNode),
    initializers, sparseInitializers,
    parameterCount: integer(graph.initializer.reduce((sum, t) => sum + t.dims.reduce((a, b) => a * b, 1n), 0n)
      + graph.sparseInitializer.reduce((sum, t) => sum + (t.values?.dims[0] ?? 0n), 0n)),
  };
}

export function inspectModel(source: ModelSource) {
  const model = asModel(source);
  if (!model.graph) throw new Error("The model has no graph.");
  return {
    irVersion: integer(model.irVersion ?? 0n), domain: model.domain ?? "",
    modelVersion: integer(model.modelVersion ?? 0n), description: model.docString,
    producer: model.producerName ?? "", producerVersion: model.producerVersion ?? "",
    opsets: model.opsetImport.map(o => ({ domain: o.domain ?? "", version: integer(o.version ?? 0n) })),
    metadata: Object.fromEntries(model.metadataProps.map(p => [p.key ?? "", p.value ?? ""])),
    functions: model.functions.map(f => ({
      name: f.name ?? "", domain: f.domain ?? "", overload: f.overload ?? "",
      inputs: [...f.input], outputs: [...f.output], nodes: f.node.map(describeNode),
    })),
    graph: inspectGraph(model.graph),
  };
}
