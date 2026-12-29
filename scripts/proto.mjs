import { readFile, writeFile } from "node:fs/promises";
import { compileProtoFiles, generateTypeScript, parseProto } from "buffers-protocol";

const name = "onnx-ml.proto";
const source = await readFile(new URL("../reference/" + name, import.meta.url), "utf8");
// A hexadecimal version ending in E can be mistaken for an exponent.
const normalized = source.replace(/(=\s*)(0x[0-9a-f]+)(?=;)/gi, (_, prefix, n) => prefix + Number(n));
const schema = compileProtoFiles([parseProto(normalized, name)]);
for (const file of generateTypeScript(schema, { fastBinary: false })) {
  const content = file.content.replace("const protobufFileDescriptor =", () =>
    "const protobufFileDescriptor: $$protobuf_schema.FileDescriptor =");
  await writeFile(new URL("../src/generated/" + file.name, import.meta.url), content);
}
