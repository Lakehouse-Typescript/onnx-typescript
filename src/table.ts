import { MAX_OUTPUT_ELEMENTS } from "./limits.js";
import { asModel, type ModelSource } from "./model.js";
import type { Feeds } from "./session.js";
import { dataType, elementCount, roundHalf, Tensor, type DataType } from "./tensor.js";

/** Structural subset of an Arrow table or record batch. */
export interface TableColumns {
  readonly numRows: number;
  readonly schema: { readonly fields: readonly { readonly name: string; readonly type: unknown }[] };
  getChildAt(index: number): { readonly length: number; get(index: number): unknown } | null;
}

export type TableInput = TableColumns | readonly object[];

export interface TableFeedOptions {
  /** Ordered columns for each tensor. A scalar column defaults to the graph input name. */
  columns?: Readonly<Record<string, readonly string[]>>;
  /** Allow missing floating point cells for models with an imputation step. */
  nulls?: "error" | "nan";
}

// Vector.get() returns the value, even when several rows share one physical run.
function scalarType(type: unknown): unknown {
  let seen: Set<object> | undefined;
  while (type && typeof type === "object" && "kind" in type && type.kind === "runEndEncoded") {
    const fields = "fields" in type && type.fields;
    if (!Array.isArray(fields) || fields.length !== 2 || fields[0]?.nullable !== false ||
        !["int16", "int32", "int64"].includes(fields[0].type) || seen?.has(type)) return undefined;
    (seen ??= new Set()).add(type);
    type = fields[1]?.type;
  }
  return type;
}

const scalars = new Set([
  "null", "bool", "utf8", "largeUtf8", "utf8View", "float16", "float32", "float64",
  "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64",
]);

function columnReader(input: TableInput) {
  if (Array.isArray(input)) {
    return {
      length: input.length,
      column: (name: string) => (i: number) => {
        const row: unknown = input[i];
        if (!row || typeof row !== "object" || Array.isArray(row) || !Object.hasOwn(row, name)) {
          throw new TypeError(`Missing column "${name}" at row ${i}.`);
        }
        return (row as Record<string, unknown>)[name];
      },
    };
  }
  const table = input as TableColumns;
  if (!Number.isSafeInteger(table?.numRows) || table.numRows < 0
    || !Array.isArray(table.schema?.fields) || typeof table.getChildAt !== "function") {
    throw new TypeError("Expected named records or an Arrow table or record batch.");
  }
  const indices = new Map<string, number>();
  table.schema.fields.forEach(({ name }, i) => {
    if (indices.has(name)) { throw new TypeError(`Duplicate Arrow column "${name}".`); }
    indices.set(name, i);
  });
  return {
    length: table.numRows,
    column(name: string) {
      const index = indices.get(name);
      if (index === undefined) { throw new TypeError(`Missing Arrow column "${name}".`); }
      // Decimal, time and date storage values need a user-selected scale or unit.
      const type = scalarType(table.schema.fields[index].type);
      if (typeof type !== "string" || !scalars.has(type)) { throw new TypeError(`Unsupported Arrow type for "${name}".`); }
      const data = table.getChildAt(index);
      if (!data || data.length !== table.numRows || typeof data.get !== "function") {
        throw new TypeError(`Invalid Arrow column "${name}".`);
      }
      return (i: number) => data.get(i);
    },
  };
}

function representable(value: number, type: "float16" | "bfloat16" | "float32" | "float64") {
  let rounded = value;
  if (type === "float32") { rounded = Math.fround(value); }
  if (type === "float16" || type === "bfloat16") { rounded = roundHalf(value, type); }
  return Number.isFinite(rounded) && (!Number.isInteger(value) || (Number.isSafeInteger(value) && rounded === value));
}

function cell(value: unknown, type: DataType, nan: boolean, name: string, row: number) {
  if (type === "float32" || type === "float64" || type === "float16" || type === "bfloat16") {
    if (nan && (value === null || Number.isNaN(value))) { return NaN; }
    if (typeof value === "bigint") { value = Number(value); }
    if (typeof value === "number" && representable(value, type)) { return value; }
  } else if (type === "string") {
    if (typeof value === "string") { return value; }
  } else if (type === "bool") {
    if (typeof value === "boolean" || value === 0 || value === 1) { return value; }
  } else if (typeof value === "bigint" || (typeof value === "number" && Number.isSafeInteger(value))) {
    return value;
  }
  throw new TypeError(`Invalid ${type} value in column "${name}" at row ${row}.`);
}

/** Prepare a reusable mapping for dense [rows] and [rows, columns] graph inputs. */
export function createTableFeeds(source: ModelSource, options: TableFeedOptions = {}): (input: TableInput) => Feeds {
  const graph = asModel(source).graph;
  if (!graph) { throw new TypeError("Expected a graph."); }
  const { columns = {}, nulls = "error" } = options;
  if (!columns || typeof columns !== "object" || Array.isArray(columns)) { throw new TypeError("Expected column bindings."); }
  if (nulls !== "error" && nulls !== "nan") { throw new TypeError("Invalid null handling."); }
  const weights = new Set([...graph.initializer.map(x => x.name), ...graph.sparseInitializer.map(x => x.values?.name)]);
  const names = new Set<string>();
  const bindings = graph.input.filter(x => !weights.has(x.name)).map(input => {
    const { name, type } = input;
    if (!name || names.has(name)) { throw new TypeError("Expected unique, nonempty graph input names."); }
    names.add(name);
    const tensor = type?.value?.case === "tensorType" ? type.value.value : undefined;
    const shape = tensor?.shape?.dim;
    if (!shape || (shape.length !== 1 && shape.length !== 2)) {
      throw new TypeError(`Expected a vector or matrix input for "${name}".`);
    }
    const selected = Object.hasOwn(columns, name) ? columns[name] : [name];
    if (!Array.isArray(selected) || !selected.length || Array.from(selected).some(x => typeof x !== "string" || !x.length)) {
      throw new TypeError(`Expected column names for "${name}".`);
    }
    const width = shape[1]?.value;
    if ((shape.length === 1 && selected.length !== 1)
      || (width?.case === "dimValue" && width.value !== BigInt(selected.length))) {
      throw new RangeError(`Column count does not match the width of "${name}".`);
    }
    const batch = shape[0].value;
    return {
      name, keys: [...selected], type: dataType(tensor!.elemType!), matrix: shape.length === 2,
      rows: batch?.case === "dimValue" ? batch.value : undefined,
    };
  });
  for (const name of Object.keys(columns)) {
    if (!names.has(name)) { throw new TypeError(`Unknown graph input "${name}".`); }
  }

  return input => {
    const reader = columnReader(input);
    return Object.fromEntries(bindings.map(({ name, keys, type, matrix, rows }) => {
      if (rows !== undefined && rows !== BigInt(reader.length)) {
        throw new RangeError(`Input "${name}" expects ${rows} rows, got ${reader.length}.`);
      }
      const dims = matrix ? [reader.length, keys.length] : [reader.length];
      const size = elementCount(dims);
      if (size > MAX_OUTPUT_ELEMENTS) { throw new RangeError(`Input "${name}" exceeds the tensor size limit.`); }
      const read = keys.map(reader.column);
      const data = new Array<number | bigint | boolean | string>(size);
      for (let i = 0, pos = 0; i < reader.length; i++) {
        for (let j = 0; j < keys.length; j++) { data[pos++] = cell(read[j](i), type, nulls === "nan", keys[j], i); }
      }
      return [name, new Tensor(type, data, dims)];
    }));
  };
}
