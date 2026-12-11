#!/usr/bin/env python3
"""
write_tree_gguf.py - pack the offline DSV4-Flash tree-codebook package
(.planes + .tables) into the routed-expert tensors of a deepseek4 GGUF.

Pipeline on server 63 (see --help): first run convert_hf_to_gguf.py to produce a
base GGUF with the deepseek4 metadata + all NON-routed tensors (embedding,
attention, router ffn_gate_inp, norms, shared experts, lm_head, MTP) at their
official dtypes; then run this to append ffn_{gate,up,down}_exps as TREE2/TREE4.

Package layout (PagedMoE spec v1), per expert per projection:
  .tables uint16(bf16) [nblk, 510]  = heap tree[2:512]
  .planes uint8        [8, nblk, 16384] block-major, plane0 = MSB, packbits MSB-first
GGUF ggml tensor (ne0 fastest):
  gate/up_exps [n_embd, n_ff_exp, n_expert]   (source matrix [n_ff_exp, n_embd])
  down_exps    [n_ff_exp, n_embd, n_expert]   (source matrix [n_embd, n_ff_exp])
The source row-major flat order equals the ggml ne0-fastest order, so NO element
permutation is needed - the "transpose" is only the ne dim labels. Per block the
ggml layout is [ tables(510*2=1020B) | first-k planes (k*16384B) ]; each expert is
ceil(n_rows*n_cols / 131072) whole blocks (real projection = 8388608 = 64 blocks).

Numeric correctness is pinned by the 63 fixture (spec 5); this file's --selftest
checks the packing + layout against the exact decode in pure Python.
"""
import argparse, sys, struct

QK_TREE    = 131072
N_LEAF     = 256
N_TABLE    = 510          # heap tree[2:512]
PLANE_BYTES= QK_TREE // 8 # 16384

GGML_TYPE_TREE2 = 44
GGML_TYPE_TREE4 = 45

def _bf16_to_f32(h):
    return struct.unpack("<f", struct.pack("<I", (h & 0xFFFF) << 16))[0]

def _f32_to_bf16(f):
    return (struct.unpack("<I", struct.pack("<f", f))[0] >> 16) & 0xFFFF

def tree_block_bytes(k):
    return N_TABLE * 2 + k * PLANE_BYTES

def per_expert_bytes(n_rows, n_cols, k):
    import math
    return math.ceil((n_rows * n_cols) / QK_TREE) * tree_block_bytes(k)

def pack_expert(planes8, tables, nblk, k):
    """planes8: bytes [8*nblk*16384] block-major C-contiguous (plane p block b at
    (p*nblk + b)*16384). tables: bytes [nblk*510*2]. Returns one expert's ggml
    slab: per block [tables(1020B) | top-k planes (k*16384B)]. Pure bytes, no numpy
    (the real GGUF path may pass ndarray.tobytes())."""
    planes8 = bytes(planes8); tables = bytes(tables)
    assert len(tables)  == nblk * N_TABLE * 2
    assert len(planes8) == 8 * nblk * PLANE_BYTES
    out = bytearray()
    for b in range(nblk):
        out += tables[b*N_TABLE*2 : (b+1)*N_TABLE*2]
        for p in range(k):
            off = (p*nblk + b) * PLANE_BYTES
            out += planes8[off : off + PLANE_BYTES]
    return bytes(out)

def decode_slab(slab, k, n):
    """Decode n logical weights from a packed slab - mirrors the C
    dequantize_tree_range / ggml_mul_mat_id_tree exactly (plane0=MSB, byte
    MSB-first, heap table index 2^k + idx - 2)."""
    bb = tree_block_bytes(k)
    out = [0.0] * n
    for g in range(n):
        b, w = divmod(g, QK_TREE)
        base = b * bb
        tbl = base
        pln = base + N_TABLE*2
        prefix = 0
        for p in range(k):
            byte = slab[pln + p*PLANE_BYTES + (w >> 3)]
            bit  = (byte >> (7 - (w & 7))) & 1
            prefix |= bit << (k - 1 - p)
        idx = (1 << k) + prefix - 2
        h = slab[tbl + idx*2] | (slab[tbl + idx*2 + 1] << 8)
        out[g] = _bf16_to_f32(h)
    return out

def _selftest():
    k, nblk = 4, 2
    n = QK_TREE + 777                      # spans 2 blocks, not block-aligned
    # known tables: depth-k node p (idx 2^k+p-2) holds value p*0.01 - 0.08
    tables = bytearray(nblk * N_TABLE * 2)
    for b in range(nblk):
        for p in range(1 << k):
            h = _f32_to_bf16(p*0.01 - 0.08)
            o = (b*N_TABLE + ((1 << k) + p - 2)) * 2
            tables[o] = h & 0xFF; tables[o+1] = (h >> 8) & 0xFF
    # each weight g gets prefix = g % 16, written MSB-first across k planes
    planes8 = bytearray(8 * nblk * PLANE_BYTES)
    want = [0.0] * n
    for g in range(n):
        b, w = divmod(g, QK_TREE)
        pfx = g % (1 << k)
        for p in range(k):
            if (pfx >> (k-1-p)) & 1:
                planes8[(p*nblk + b)*PLANE_BYTES + (w >> 3)] |= (1 << (7 - (w & 7)))
        want[g] = _bf16_to_f32(_f32_to_bf16(pfx*0.01 - 0.08))
    slab = pack_expert(planes8, tables, nblk, k)
    assert len(slab) == nblk * tree_block_bytes(k), len(slab)
    got = decode_slab(slab, k, n)
    ok = (got == want)
    print(f"selftest: k={k} nblk={nblk} n={n} slab={len(slab)}B -> {'PASS' if ok else 'FAIL'}")
    if not ok:
        bad = next(i for i in range(n) if got[i] != want[i])
        print(f"  first mismatch @ {bad}: got {got[bad]} want {want[bad]}")
    return 0 if ok else 1

def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true", help="pack+decode self-check (no deps on a package)")
    ap.add_argument("--package", help="dir with per-layer/expert .planes + .tables")
    ap.add_argument("--base-gguf", help="base GGUF from convert_hf_to_gguf.py (non-routed + metadata)")
    ap.add_argument("--bits", type=int, choices=(2, 4), default=4, help="tree bit depth to emit")
    ap.add_argument("--out", help="output GGUF path")
    args = ap.parse_args()

    if args.selftest:
        return _selftest()

    try:
        import gguf, numpy as np  # noqa: F401
    except ImportError:
        print("run from the fork so `import gguf` resolves (PYTHONPATH=<fork>/gguf-py)", file=sys.stderr)
        return 2
    if not (args.package and args.base_gguf and args.out):
        ap.error("--package, --base-gguf and --out are required unless --selftest")

    k = args.bits
    tree_type = gguf.GGMLQuantizationType.TREE2 if k == 2 else gguf.GGMLQuantizationType.TREE4
    # TODO(63 integration): read base-gguf (GGUFReader) to copy its KVs + non-routed
    # tensors into a GGUFWriter, then for each layer L and proj in {gate,up,down}:
    #   slab = b"".join(pack_expert(load_planes(L,proj,e), load_tables(L,proj,e), k)
    #                   for e in range(n_expert))
    #   data = np.frombuffer(slab, dtype=np.uint8)
    #   writer.add_tensor(f"blk.{L}.ffn_{proj}_exps.weight", data,
    #                     raw_shape=(n_expert, n_rows_out, n_cols_in),  # ne reversed in numpy
    #                     raw_dtype=tree_type)
    # The gguf_writer TREE path keeps these logical dims and the packed byte count.
    print("package wiring is the 63 integration step; --selftest validates the "
          f"packing/layout. tree{k} block={tree_block_bytes(k)}B, per 131072 weights.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
