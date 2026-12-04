#!/usr/bin/env python3
"""qwen4_vocab_gguf.py IN.gguf OUT.gguf [GGUF_PY_DIR]: a metadata-only copy of a Qwen4 GGUF's first file for Strata v0.2.9's picture encoder
(strata-vision, llama.cpp 3cf03257), which loads the model's vocabulary and does not know the pre-tokenizer name "qwen4": every
key as it is except tokenizer.ggml.pre = "qwen35" (Qwen4 keeps the Qwen3.5 series' BPE vocabulary: the base repo's
README-tokenizer.md) and no split.* keys; no tensors."""
import sys
sys.path.insert(0, sys.argv[3] if len(sys.argv) > 3 else "third_party/llama.cpp/gguf-py")   # a llama.cpp checkout's gguf-py
from gguf import GGUFReader, GGUFWriter, GGUFValueType  # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
r = GGUFReader(src)
arch = None
for f in r.fields.values():
    if f.name == "general.architecture":
        arch = str(bytes(f.parts[f.data[0]]), "utf-8")
w = GGUFWriter(dst, arch)
n = 0
for f in r.fields.values():
    if f.name in ("general.architecture", "GGUF.version", "GGUF.tensor_count", "GGUF.kv_count") or f.name.startswith("split."):
        continue
    t = f.types[0]
    if t == GGUFValueType.STRING:
        v = str(bytes(f.parts[f.data[0]]), "utf-8")
        if f.name == "tokenizer.ggml.pre":
            v = "qwen35"
        w.add_string(f.name, v)
    elif t == GGUFValueType.ARRAY:
        et = f.types[1]
        if et == GGUFValueType.STRING:
            w.add_array(f.name, [str(bytes(f.parts[i]), "utf-8") for i in f.data])
        else:
            vals = [f.parts[i].tolist()[0] for i in f.data]
            w.add_key_value(f.name, vals, GGUFValueType.ARRAY, sub_type=et)
    else:
        w.add_key_value(f.name, f.parts[f.data[0]].tolist()[0], t)
    n += 1
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print(f"{dst}: {n} keys, no tensors")
