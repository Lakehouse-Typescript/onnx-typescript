export {
  decodeModel, encodeModel, modelFromJson, modelToJson, modelFromText, modelToText,
  type ModelSource, type DecodeOptions, type ExternalData,
} from "./model.js";
export { inspectModel, inspectGraph } from "./inspect.js";
export { validateModel, checkModel, ModelValidationError, type Diagnostic, type ValidationResult } from "./validate.js";
export {
  Tensor, tensorFromProto, tensorToProto, dataType, dataTypeId, elementCount, type DataType, type TensorData,
} from "./tensor.js";
export {
  Session, createSession, runModel, supportedOperators, ExecutionError, type SessionOptions, type Feeds, type Outputs,
} from "./session.js";
export { createRuntimeSession, type RuntimeModule, type RuntimeSession } from "./runtime.js";
export {
  ModelProto, GraphProto, NodeProto, TensorProto, SparseTensorProto, AttributeProto, FunctionProto,
  ValueInfoProto, TypeProto, TensorShapeProto, OperatorSetIdProto, TensorProto_DataType as TensorType,
  AttributeProto_AttributeType as AttributeType, Version,
  type StringStringEntryProto,
  type TrainingInfoProto,
  type TensorAnnotation,
} from "./generated/onnx-ml_pb.js";

export { createTableFeeds, type TableColumns, type TableFeedOptions, type TableInput } from "./table.js";
export type { RuntimeTensor, BackendSession } from "./runtime.js";
