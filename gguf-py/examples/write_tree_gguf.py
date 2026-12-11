#!/usr/bin/env python3
"""
write_tree_gguf.py — GGUF writer SKELETON for DSV4-Flash tree-codebook packages.

Phase-1 piece ①: pack the offline tree tensors (.planes 8-bit bit-planes +
.tables BF16 codebook) together with the non-routed weights into a single GGUF
that carries the new TREE2/TREE4 quant types, under the `deepseek4` architecture.

STATUS: skeleton. The exact on-disk layout of .planes/.tables and the exps
tensor shaping are defined by the offline encoder (commit ba16f3f8, on server
63) and pinned by the numeric fixture. The glue below is intentionally thin and
the layout is isolated in `pack_tree_tensor()` so it can be matched to the
fixture without touching the rest.

This extends gguf-py (the Python GGUF library that ships in llama.cpp). Run it
from inside the fork so `import gguf` resolves to the baseline's gguf-py.

    python3 write_tree_gguf.py \
        --package /data/dsv4-flash-tree-261g/ \
        --base-model /data/DeepSeek-V4-Flash-0731/ \
        --out /data/dsv4-flash-tree.gguf

NON-ROUTED weights: reuse the official deepseek4 mapping — i.e. delegate to the
stock convert_hf_to_gguf.py path for everything that is NOT ffn_{gate,up,down}_exps.
This writer only overrides the routed-expert tensors with TREE2/TREE4 blocks.
"""
import argparse, os, sys, struct

# TREE format constants (keep in lockstep with ggml/src/ggml-common.h and the
# reference dequantizer outputs/reference/tree_dequant_ref.c)
TREE_BLCK   = 131072
N_LEAF      = 256
N_INTERNAL  = 254
N_TABLE     = N_LEAF + N_INTERNAL          # 510 bf16 = 1020 bytes
PLANE_BYTES = TREE_BLCK // 8               # 16384 bytes / plane

# New ggml type ids — must match ggml/include/ggml.h (see branch scaffold).
GGML_TYPE_TREE2 = 44
GGML_TYPE_TREE4 = 45
# (TREE8 reserved = 46 if a full-precision tree tensor ever ships.)

def tree_block_bytes(k: int) -> int:
    """Bytes for one 131072-weight tree block decoded at k-bit (k in {2,4,8})."""
    return N_TABLE * 2 + k * PLANE_BYTES   # per block: tables(1020B) then k planes

def per_expert_bytes(n_in: int, n_out: int, k: int) -> int:
    """Bytes for one expert matrix, rounded UP to whole 131072-weight blocks.
    MUST match ggml (ggml_nbytes sizes TREE per-expert the same way); otherwise
    experts bleed into each other's blocks / read OOB. Real package: each
    projection is 8,388,608 = 64 blocks exactly, so no padding; keep ceil for
    robustness and the tiny/non-aligned case."""
    import math
    nblk = math.ceil((n_in * n_out) / TREE_BLCK)
    return nblk * tree_block_bytes(k)

def pack_tree_tensor(planes_path: str, tables_path: str, k: int) -> bytes:
    """Convert one expert projection from the package layout (spec v1) to the
    ggml per-block layout. THE ONE place the on-disk layout lives.
      package: .tables uint16 [nblk,510] = heap tree[2:512]; .planes uint8
               [8,nblk,16384] block-major, plane0=MSB, packbits MSB-first.
      ggml block: [ tables(510*2=1020B) | first-k planes (k*16384B) ], 64 blocks.
    Experts are already whole-block (64), so per-expert alignment is automatic;
    pad to whole blocks (per_expert_bytes) for the non-aligned / tiny case."""
    with open(tables_path, "rb") as ft:
        tables = ft.read()                    # nblk * 510 * 2 bytes
    with open(planes_path, "rb") as fp:
        planes = fp.read()                    # 8 * nblk * 16384 (all 8 planes)
    assert len(tables) % (N_TABLE * 2) == 0, "tables not a whole number of blocks"
    nb = len(tables) // (N_TABLE * 2)
    out = bytearray()
    for b in range(nb):
        out += tables[b*N_TABLE*2 : (b+1)*N_TABLE*2]
        # package planes are block-major [8,nblk,16384]: block b plane p is at
        # planes[p*nb*PLANE_BYTES + b*PLANE_BYTES]; keep the top k planes.
        for p in range(k):
            off = p*nb*PLANE_BYTES + b*PLANE_BYTES
            out += planes[off : off + PLANE_BYTES]
    return bytes(out)
    # emit per expert, then:
    #   writer.add_tensor(name, np.frombuffer(slab_u8, np.uint8),
    #       raw_shape=(n_expert, n_out, n_in), raw_dtype=GGMLQuantizationType.TREE{k})
    # (logical shape; gguf_writer now skips the per-row byte conversion for TREE)

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--package", required=True, help="dir of .planes/.tables per expert tensor")
    ap.add_argument("--base-model", required=True, help="HF dir for non-routed weights + config")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    try:
        import gguf  # noqa: F401  (resolved from the fork's gguf-py)
    except ImportError:
        print("ERROR: run from inside the llama.cpp fork so `import gguf` works "
              "(PYTHONPATH=<fork>/gguf-py).", file=sys.stderr)
        return 2

    # TODO(phase1): wire GGUFWriter:
    #   1. read base-model config -> set deepseek4 arch KVs via the official path
    #      (reuse convert_hf_to_gguf.py DeepseekV4 model class for non-routed tensors).
    #   2. for each layer L, for proj in {gate,up,down}:
    #        read package/<L>.<proj>.planes + .tables, pick k from package manifest,
    #        data = pack_tree_tensor(...); writer.add_tensor(name, data,
    #            raw_dtype=GGML_TYPE_TREE2|TREE4, raw_shape=<exps shape>).
    #   3. register TREE2/TREE4 in gguf-py/gguf/constants.py GGMLQuantizationType
    #      + quants.py (block size = type_size per k) so add_tensor accepts raw_dtype.
    print("SKELETON: layout helpers ready (pack_tree_tensor / tree_block_bytes); "
          "writer wiring is the phase-1 ① task, pending fixture + encoder manifest.")
    for k in (2, 4, 8):
        print(f"  TREE{k}: block={tree_block_bytes(k)} bytes / {TREE_BLCK} weights")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
