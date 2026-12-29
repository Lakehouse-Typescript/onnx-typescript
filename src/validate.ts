import {
  GraphProto, ValueInfoProto, Version, type AttributeProto, type FunctionProto, type ModelProto,
  type NodeProto, type OperatorSetIdProto,
} from "./generated/onnx-ml_pb.js";
import { asModel, type ModelSource } from "./model.js";
import { domains } from "./generated/schemas.js";
import { checkOperator, integerVector, mergeInfo, schemaAt, tensorType, type Fail, type Info } from "./schema.js";
import { checkKeys, TensorChecks } from "./schema-tensors.js";

export interface Diagnostic {
  code: string;
  path: string;
  message: string;
}

export interface ValidationResult {
  valid: boolean;
  errors: Diagnostic[];
  warnings: Diagnostic[];
}

export class ModelValidationError extends Error {
  constructor(readonly errors: Diagnostic[]) {
    super(errors.map(d => `${d.path}: ${d.message}`).join("\n"));
    this.name = "ModelValidationError";
  }
}

type Opsets = Map<string, number>;
type FunctionScope = { attributes: Map<string, number | undefined>; calls: Set<string> };
type Scope = {
  defined: Set<string>;
  known: Map<string, Info>;
  opsets: Opsets;
  fn?: FunctionScope;
  depth: number;
};

function domainOf(domain = "") {
  return domain === "ai.onnx" ? "" : domain;
}

function functionKey(domain: string | undefined, name: string | undefined, overload = "") {
  return JSON.stringify([domainOf(domain), name ?? "", overload]);
}

class Validator {
  readonly errors: Diagnostic[] = [];
  readonly warnings: Diagnostic[] = [];
  readonly functions = new Map<string, FunctionProto>();
  readonly dependencies = new Map<string, Set<string>>();
  readonly sharedOpsets: Opsets = new Map();
  readonly fail: Fail = (code, path, message) => { this.errors.push({ code, path, message }); };
  readonly tensors: TensorChecks;

  constructor(readonly ir: number) {
    this.tensors = new TensorChecks(ir, this.fail);
  }

  private imports(entries: OperatorSetIdProto[], path: string) {
    const opsets: Opsets = new Map();
    if (this.ir < 3) {
      if (entries.length) this.fail("OPSET_VERSION", path, "Explicit operator imports require IR version 3 or later.");
      opsets.set("", 1);
      return opsets;
    }
    if (!entries.length) this.fail("MISSING_OPSET", path, "At least one operator set import is required.");
    entries.forEach(({ domain, version }, i) => {
      const at = `${path}[${i}]`;
      const key = domainOf(domain);
      if (opsets.has(key)) this.fail("DUPLICATE_OPSET", at, `Duplicate opset import for "${key || "ai.onnx"}".`);
      if (!version || version < 1n || version > 0x7fff_ffffn) {
        this.fail("OPSET_VERSION", at, `Expected a positive opset version for "${key || "ai.onnx"}".`);
      } else if (Object.hasOwn(domains, key) && version > BigInt(domains[key])) {
        this.fail("OPSET_VERSION", at, `Latest supported "${key || "ai.onnx"}" opset is ${domains[key]}, found ${version}.`);
      }
      opsets.set(key, Number(version));
    });
    return opsets;
  }

  private attribute(a: AttributeProto, path: string, scope: Scope) {
    if (!a.name) this.fail("MISSING_NAME", path, "Attribute requires a name.");
    const fields = [undefined, a.f, a.i, a.s, a.t, a.g, a.floats, a.ints, a.strings, a.tensors, a.graphs,
      a.sparseTensor, a.sparseTensors, a.tp, a.typeProtos];
    const present = fields.map((v, i) => (Array.isArray(v) ? v.length > 0 : v !== undefined) ? i : 0).filter(Boolean);
    const type = a.type ?? (this.ir < 2 ? present[0] : undefined);
    if (!type || type >= fields.length || present.some(i => i !== type)) {
      this.fail("ATTRIBUTE_TYPE", path, `Attribute "${a.name}" requires a matching type and payload.`);
    }
    if (a.refAttrName) {
      const attrs = scope.fn?.attributes;
      if (present.length || !attrs?.has(a.refAttrName)) {
        this.fail("ATTRIBUTE_REFERENCE", path, `Invalid reference to function attribute "${a.refAttrName}".`);
      } else if (attrs.get(a.refAttrName) !== undefined && attrs.get(a.refAttrName) !== type) {
        this.fail("ATTRIBUTE_REFERENCE", path, `Function attribute "${a.refAttrName}" has an incompatible type.`);
      }
    } else if (type && [4, 5, 11, 13].includes(type) && fields[type] === undefined) {
      this.fail("ATTRIBUTE_VALUE", path, `Attribute "${a.name}" is missing its value.`);
    }
    if (a.t) this.tensors.tensor(a.t, `${path}.t`);
    if (a.sparseTensor) this.tensors.sparse(a.sparseTensor, `${path}.sparseTensor`);
    if (a.tp) this.tensors.type(a.tp, `${path}.tp`);
    const nested = a.g && this.graph(a.g, `${path}.g`, scope);
    a.tensors.forEach((t, i) => this.tensors.tensor(t, `${path}.tensors[${i}]`));
    a.sparseTensors.forEach((t, i) => this.tensors.sparse(t, `${path}.sparseTensors[${i}]`));
    a.typeProtos.forEach((t, i) => this.tensors.type(t, `${path}.typeProtos[${i}]`));
    a.graphs.forEach((g, i) => this.graph(g, `${path}.graphs[${i}]`, scope));
    return nested;
  }

  private node(node: NodeProto, path: string, scope: Scope) {
    checkKeys(node.metadataProps, `${path}.metadataProps`, this.fail);
    if (!node.opType) this.fail("MISSING_OPERATOR", path, "Node requires an operator type.");
    if (!node.input.length && !node.output.length) this.fail("EMPTY_NODE", path, "Node has no inputs or outputs.");
    node.input.forEach((name, i) => {
      if (name && !scope.defined.has(name)) this.fail("UNDEFINED_INPUT", `${path}.input[${i}]`, `"${name}" must be defined before it is used by ${node.opType}.`);
    });
    const attrs = new Set<string>();
    const branches = new Map<string, Scope>();
    node.attribute.forEach((a, i) => {
      const at = `${path}.attribute[${i}]`;
      if (a.name && attrs.has(a.name)) this.fail("DUPLICATE_ATTRIBUTE", at, `Duplicate attribute "${a.name}".`);
      attrs.add(a.name ?? "");
      const nested = this.attribute(a, at, scope);
      if (nested && a.name) branches.set(a.name, nested);
    });

    const domain = domainOf(node.domain);
    const version = scope.opsets.get(domain);
    const key = functionKey(domain, node.opType, node.overload);
    const fn = this.functions.get(key);
    if (version === undefined) {
      this.fail("MISSING_OPSET", path, `Missing opset import for domain "${domain || "ai.onnx"}".`);
    } else if (fn) {
      scope.fn?.calls.add(key);
      if (node.input.length !== fn.input.length || node.output.length !== fn.output.length) {
        this.fail("ARITY", path, `Function "${fn.name}" requires ${fn.input.length} inputs and ${fn.output.length} outputs.`);
      }
      const defaults = new Map(fn.attributeProto.map(a => [a.name, a.type]));
      for (const a of node.attribute) {
        if (!fn.attribute.includes(a.name ?? "") && !defaults.has(a.name)) this.fail("UNKNOWN_ATTRIBUTE", path, `Function "${fn.name}" has no attribute "${a.name}".`);
        if (defaults.has(a.name) && defaults.get(a.name) !== a.type) this.fail("ATTRIBUTE_TYPE", path, `Function "${fn.name}" expects a different type for "${a.name}".`);
      }
    } else if (node.opType) {
      const schema = schemaAt(domain, node.opType, version);
      const shared = this.sharedOpsets.get(domain);
      if (scope.fn && shared !== undefined && version !== shared && schema?.[0] !== schemaAt(domain, node.opType, shared)?.[0]) {
        this.fail("OPSET_CONFLICT", path, `${node.opType} resolves to different schemas at function opset ${version} and model opset ${shared}.`);
      }
      if (schema) {
        checkOperator(node, schema, scope.known, path, this.fail, this.ir);
        if (!domain && (node.opType === "If" || node.opType === "Loop")) {
          for (const { name, g } of node.attribute) {
            if (!g || !name) continue;
            const body = branches.get(name);
            g.output.forEach((out, i) => {
              const type = body?.known.get(out.name ?? "")?.type;
              if (i === 0 && node.opType === "Loop") {
                if (type && type !== "tensor(bool)") this.fail("LOOP_SIGNATURE", path, "Loop body must return a boolean condition.");
                return;
              }
              const result = node.output[node.opType === "Loop" ? i - 1 : i];
              if (type && result) mergeInfo(scope.known, result, { type }, `${path}.${name}.output[${i}]`, this.fail);
            });
          }
        }
      } else if (Object.hasOwn(domains, domain) || domain === "ai.onnx.training") {
        this.fail("UNKNOWN_OPERATOR", path, `Unknown operator "${domain || "ai.onnx"}::${node.opType}" at opset ${version}.`);
      } else {
        this.warnings.push({ code: "CUSTOM_OPERATOR", path, message: `No local schema for "${domain}::${node.opType}" at opset ${version}.` });
      }
    }
  }

  private graph(graph: GraphProto, path: string, outer: Scope, main = false) {
    if (outer.depth >= 100) {
      this.fail("NESTING", path, "Graph nesting exceeds 100 levels.");
      return outer;
    }
    const scope: Scope = {
      ...outer, defined: new Set(outer.defined), known: new Map(), depth: outer.depth + 1,
    };
    const { defined, known } = scope;
    // Outer annotations for future results are invisible until their producers run.
    for (const [name, info] of outer.known) if (outer.defined.has(name)) known.set(name, info);
    const local = new Set<string>();
    const define = (name: string) => { local.add(name); defined.add(name); };
    if (!graph.name) this.fail("MISSING_NAME", path, "A graph requires a name.");
    checkKeys(graph.metadataProps, `${path}.metadataProps`, this.fail);
    for (const field of ["input", "output", "valueInfo"] as const) {
      const names = new Set<string>();
      graph[field].forEach((value, i) => {
        const at = `${path}.${field}[${i}]`;
        const name = value.name;
        if (!name) {
          this.fail("MISSING_NAME", at, `A graph ${field} requires a name.`);
          return;
        }
        if (names.has(name)) this.fail("DUPLICATE_VALUE", at, `Duplicate ${field} "${name}".`);
        names.add(name);
        checkKeys(value.metadataProps, `${at}.metadataProps`, this.fail);
        if (field === "input") {
          if (outer.defined.has(name)) this.fail("SHADOWED_VALUE", at, `Input "${name}" shadows a visible outer value.`);
          define(name);
        }
        const requireType = main && field !== "valueInfo";
        if (value.type || requireType) {
          const info = this.tensors.type(value.type, `${at}.type`, requireType);
          mergeInfo(known, name, info, at, this.fail);
        }
      });
    }
    const initializers = new Set<string>();
    const init = (name: string | undefined, info: Info, at: string) => {
      if (!name) {
        this.fail("MISSING_NAME", at, "An initializer requires a name.");
        return;
      }
      if (outer.defined.has(name)) this.fail("SHADOWED_VALUE", at, `Initializer "${name}" shadows a visible outer value.`);
      if (this.ir >= 4 && outer.depth > 0 && local.has(name) && !initializers.has(name)) {
        this.fail("INITIALIZER_INPUT", at, `Subgraph initializer "${name}" also appears as an input.`);
      }
      if (initializers.has(name)) this.fail("DUPLICATE_INITIALIZER", at, `Duplicate initializer "${name}".`);
      if (this.ir < 4 && !local.has(name)) this.fail("INITIALIZER_INPUT", at, `IR ${this.ir} requires "${name}" as a graph input.`);
      initializers.add(name);
      define(name);
      mergeInfo(known, name, info, at, this.fail);
    };
    graph.initializer.forEach((t, i) => {
      const at = `${path}.initializer[${i}]`;
      this.tensors.tensor(t, at);
      const integers = t.name && !local.has(t.name) ? integerVector(t) : undefined;
      init(t.name, { type: tensorType(t.dataType), shape: t.dims, integers }, at);
    });
    graph.sparseInitializer.forEach((t, i) => {
      const at = `${path}.sparseInitializer[${i}]`;
      this.tensors.sparse(t, at);
      init(t.values?.name, { type: tensorType(t.values?.dataType), shape: t.dims }, at);
    });
    const names = new Set<string>();
    graph.node.forEach((node, i) => {
      const at = `${path}.node[${i}]`;
      if (node.name && names.has(node.name)) this.fail("DUPLICATE_NODE", at, `Duplicate node name "${node.name}".`);
      if (node.name) names.add(node.name);
      this.node(node, at, scope);
      node.output.forEach((name, j) => {
        if (!name) return;
        if (defined.has(name)) this.fail("DUPLICATE_VALUE", `${at}.output[${j}]`, `"${name}" has already been defined.`);
        define(name);
      });
    });
    graph.output.forEach(({ name }, i) => {
      if (name && !local.has(name)) this.fail("UNDEFINED_OUTPUT", `${path}.output[${i}]`, `"${name}" must be defined in this graph.`);
    });
    return scope;
  }

  private localFunction(fn: FunctionProto, i: number) {
    const path = `functions[${i}]`;
    if (!fn.name || fn.domain === undefined) this.fail("FUNCTION_ID", path, "Local functions require a name and a domain.");
    if (fn.overload && this.ir < 10) this.fail("FUNCTION_ID", path, "Function overloads require IR version 10 or later.");
    const attributes = new Map<string, number | undefined>();
    const add = (name?: string, type?: number) => {
      if (!name || attributes.has(name)) this.fail("FUNCTION_ATTRIBUTE", path, "Function attributes require distinct, nonempty names.");
      if (name) attributes.set(name, type);
    };
    fn.attribute.forEach(name => add(name));
    const opsets = this.imports(fn.opsetImport, `${path}.opsetImport`);
    const scope: Scope = { defined: new Set(fn.input), known: new Map(), opsets, depth: 0 };
    fn.attributeProto.forEach((a, j) => {
      add(a.name, a.type);
      this.attribute(a, `${path}.attributeProto[${j}]`, scope);
    });
    const calls = new Set<string>();
    this.dependencies.set(functionKey(fn.domain, fn.name, fn.overload), calls);
    const value = (name: string) => ValueInfoProto.create({ name });
    // Function bodies have their own lexical scope and may be polymorphic.
    const graph = GraphProto.create({
      name: fn.name, node: fn.node, input: fn.input.map(value), output: fn.output.map(value),
      valueInfo: fn.valueInfo, metadataProps: fn.metadataProps,
    });
    this.graph(graph, path, { ...scope, defined: new Set(), fn: { attributes, calls } });
  }

  private checkRecursion() {
    const remaining = new Map<string, number>();
    const callers = new Map<string, string[]>();
    const ready: string[] = [];
    for (const [name, children] of this.dependencies) {
      remaining.set(name, children.size);
      if (!children.size) ready.push(name);
      for (const child of children) {
        if (!callers.has(child)) callers.set(child, []);
        callers.get(child)!.push(name);
      }
    }
    for (const name of ready) {
      remaining.delete(name);
      for (const caller of callers.get(name) ?? []) {
        const count = remaining.get(caller)! - 1;
        remaining.set(caller, count);
        if (!count) ready.push(caller);
      }
    }
    if (remaining.size) this.fail("FUNCTION_CYCLE", "functions", `Recursive function dependency involving ${remaining.keys().next().value}.`);
  }

  validate(model: ModelProto) {
    if (!(this.ir >= 1 && this.ir <= Version.IR_VERSION)) {
      this.fail("IR_VERSION", "irVersion", `Expected an IR version between 1 and ${Version.IR_VERSION}.`);
    }
    checkKeys(model.metadataProps, "metadataProps", this.fail);
    const opsets = this.imports(model.opsetImport, "opsetImport");
    for (const [domain, version] of opsets) this.sharedOpsets.set(domain, version);
    if (model.functions.length && this.ir < 8) this.fail("FUNCTION_VERSION", "functions", "Local functions require IR version 8 or later.");
    model.functions.forEach((fn, i) => {
      const key = functionKey(fn.domain, fn.name, fn.overload);
      if (this.functions.has(key)) this.fail("DUPLICATE_FUNCTION", `functions[${i}]`, `Duplicate implementation for "${fn.name}".`);
      this.functions.set(key, fn);
      for (const entry of fn.opsetImport) {
        const domain = domainOf(entry.domain);
        if (!this.sharedOpsets.has(domain)) this.sharedOpsets.set(domain, Number(entry.version));
      }
    });
    model.functions.forEach((fn, i) => this.localFunction(fn, i));
    this.checkRecursion();
    const root: Scope = { defined: new Set(), known: new Map(), opsets, depth: 0 };
    if (!model.graph) this.fail("MISSING_GRAPH", "graph", "A model requires a graph.");
    const main = model.graph ? this.graph(model.graph, "graph", root, true) : root;
    model.trainingInfo.forEach((training, i) => {
      const path = `trainingInfo[${i}]`;
      if (training.initialization) this.graph(training.initialization, `${path}.initialization`, root);
      if (training.algorithm) this.graph(training.algorithm, `${path}.algorithm`, main);
      checkKeys(training.initializationBinding, `${path}.initializationBinding`, this.fail);
      checkKeys(training.updateBinding, `${path}.updateBinding`, this.fail);
    });
  }
}

/** Check graph structure, tensor payloads and versioned operator signatures without running kernels. */
export function validateModel(source: ModelSource): ValidationResult {
  let model: ModelProto;
  try {
    model = asModel(source);
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    return { valid: false, errors: [{ code: "DECODE", path: "model", message }], warnings: [] };
  }
  const validator = new Validator(Number(model.irVersion));
  validator.validate(model);
  const { errors, warnings } = validator;
  return { valid: errors.length === 0, errors, warnings };
}

/** Throw a ModelValidationError when the model has any validation errors. */
export function checkModel(model: ModelSource): void {
  const { errors } = validateModel(model);
  if (errors.length) throw new ModelValidationError(errors);
}
