#!/usr/bin/env python3
"""Generate engine/src/common/gg_grids.cuh and reference/qwen27b/ggml_grids.py, the codebooks of ggml's i-quants, from
llama.cpp's ggml/src/ggml-common.h and its LICENSE (MIT, kept in both files):

    python3 tools/gen_gg_grids.py ggml-common.h LICENSE .

The checked-in files were made from tag b12650."""
import re, sys, pathlib
src = pathlib.Path(sys.argv[1]).read_text()
lic = pathlib.Path(sys.argv[2]).read_text().strip()
root = pathlib.Path(sys.argv[3])
NAMES = [("iq2xxs_grid", 64, 256), ("iq2xs_grid", 64, 512), ("iq2s_grid", 64, 1024), ("iq3xxs_grid", 32, 256),
         ("iq3s_grid", 32, 512), ("iq1s_grid_gpu", 32, 2048)]
tabs = {}
for name, bits, n in NAMES:
    m = re.search(r"GGML_TABLE_BEGIN\(uint%d_t, %s, \w+\)(.*?)GGML_TABLE_END" % (bits, name), src, re.S)
    vals = [int(v, 16) for v in re.findall(r"0x[0-9a-fA-F]+", m.group(1))]
    assert len(vals) == n, (name, len(vals))
    tabs[name] = (bits, vals)
lic_c = "\n".join(("// " + l).rstrip() for l in lic.splitlines())
out = ["// The codebooks of ggml's i-quants (IQ1_S / IQ1_M, IQ2_XXS / XS / S, IQ3_XXS / S), generated from llama.cpp's",
       "// ggml/src/ggml-common.h (tag b12650). Every table is stored as 32-bit words: a 64-bit grid entry i is words",
       "// 2i (values 0..3) and 2i + 1 (values 4..7). iq1s_grid_gpu holds 8 values (grid + 1, in 0..2) as nibbles: the low",
       "// nibbles are values 0..3, the high ones 4..7.", "//", lic_c, "#pragma once", "", "#include <cstdint>", "",
       "namespace q27 {", ""]
for name, (bits, vals) in tabs.items():
    words = []
    for v in vals:
        words += [v & 0xFFFFFFFF, v >> 32] if bits == 64 else [v]
    out.append(f"__device__ const uint32_t kGg_{name}[{len(words)}] = {{")
    for i in range(0, len(words), 8):
        out.append("    " + ", ".join(f"0x{w:08x}" for w in words[i:i + 8]) + ",")
    out.append("};")
out += ["", "}  // namespace q27", ""]
(root / "engine/src/common/gg_grids.cuh").write_text("\n".join(out))
py = ['"""The codebooks of ggml\'s i-quants, generated from llama.cpp\'s ggml/src/ggml-common.h (tag b12650): grid',
      "entries as integers (64-bit: 8 bytes, 32-bit: 4 bytes, little-endian values). iq1s_grid_gpu: 8 nibbles (grid + 1).",
      "", lic, '"""', ""]
for name, (bits, vals) in tabs.items():
    py.append(f"{name.upper()} = (")
    for i in range(0, len(vals), 8):
        py.append("    " + ", ".join(f"0x{v:0{bits // 4}x}" for v in vals[i:i + 8]) + ",")
    py.append(")")
(root / "reference/qwen27b/ggml_grids.py").write_text("\n".join(py) + "\n")
print({k: len(v[1]) for k, v in tabs.items()})
