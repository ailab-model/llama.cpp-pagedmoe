/*
 * tree_moe_test.c - per-expert tree-MoE matmul test, with the BLOCKER-2 case:
 * experts whose weight count is NOT a multiple of the 131072 block size.
 *
 * Independent reference (not self-consistency): every weight of expert e is made
 * to decode to a known constant c_e, so expert e's output is exactly
 * c_e * sum(activation) - computable WITHOUT any tree decode. If the kernel reads
 * the wrong expert slab offset (blocker 2) or runs off the end (OOB), the constant
 * is wrong and the test fails. Storage is per-expert block-aligned:
 * per_expert_bytes = ceil(per_mat / 131072) * block_bytes.
 *
 * Build (from fork, after building ggml):
 *   cc -O2 -I ggml/src -I ggml/include -c tree_moe_test.c -o t.o
 *   g++ -O2 t.o build/ggml/src/libggml-base.a -lm -lpthread -fopenmp -o tree_moe_test
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "ggml.h"
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"
#include "ggml-quants.h"

static uint16_t f32_bf16(float f){ uint32_t b; memcpy(&b,&f,4); return (uint16_t)(b>>16); }
static float    bf16_f32(uint16_t h){ uint32_t b=((uint32_t)h)<<16; float f; memcpy(&f,&b,4); return f; }

// Build one expert slab of `per_mat` weights (ceil blocks), every weight decoding
// to constant `c` at bit depth k: all planes 0 -> prefix 0 -> node 2^k+0, stored
// at tables[2^k-2]. Set that entry to bf16(c). (bf16(c) is what we compare to.)
static void build_const_expert(uint8_t *slab, int64_t per_mat, int k, float c) {
    const size_t bb = (size_t)TREE_NTAB*2 + (size_t)k*TREE_PLANE_BYTES;
    const int64_t nb = (per_mat + QK_TREE - 1)/QK_TREE;
    for (int64_t b=0;b<nb;++b){
        uint8_t *blk = slab + (size_t)b*bb;
        memset(blk, 0, bb);                       // planes all 0 -> prefix 0
        uint16_t *tables = (uint16_t*)blk;
        tables[(1<<k) - 2] = f32_bf16(c);         // node 2^k+0 center
    }
}

static int run_case(const char *label, int k, int64_t n_in, int64_t n_out,
                    int n_expert, int n_used, int n_tokens, const int32_t *ids) {
    const int64_t per_mat = n_in * n_out;
    const size_t  bb = (size_t)TREE_NTAB*2 + (size_t)k*TREE_PLANE_BYTES;
    const int64_t nblk = (per_mat + QK_TREE - 1)/QK_TREE;
    const size_t  per_expert_bytes = (size_t)nblk * bb;   // block-aligned per expert
    const int     aligned = (per_mat % QK_TREE) == 0;

    uint8_t *exps = (uint8_t*)calloc(n_expert, per_expert_bytes);
    float   *cval = (float*)malloc(n_expert*sizeof(float));
    for (int e=0;e<n_expert;++e){ cval[e] = bf16_f32(f32_bf16(0.05f*(e+1) - 0.1f)); // exact bf16
        build_const_expert(exps + (size_t)e*per_expert_bytes, per_mat, k, cval[e]); }

    float *x = (float*)malloc(n_in*n_tokens*sizeof(float));
    for (int64_t i=0;i<n_in*n_tokens;++i) x[i] = (float)((i*2654435761u)%97)/97.0f - 0.5f;

    float *rowbuf = (float*)malloc(n_in*sizeof(float));
    int64_t mism=0; double maxabs=0;
    for (int t=0;t<n_tokens;++t){
        // independent reference term: sum of this token's activation
        double sx=0;
        for (int64_t c=0;c<n_in;++c) sx += (double) x[t*n_in+c];
        for (int s=0;s<n_used;++s){
            int e = ids[s + t*n_used];
            if (e<0) continue;
            const uint8_t *slab = exps + (size_t)e*per_expert_bytes;
            for (int64_t r=0;r<n_out;++r){
                dequantize_tree_range(slab, k, r*n_in, n_in, rowbuf);
                double acc=0;
                for (int64_t c=0;c<n_in;++c) acc += (double)rowbuf[c]*(double)x[t*n_in+c];
                double ref = (double)cval[e]*sx;               // closed form, no decode
                double d = acc-ref;
                if (d<0) d=-d;
                if (d > 1e-3) mism++;
                if (d>maxabs) maxabs=d;
            }
        }
    }
    printf("%-28s k=%d n_in=%lld n_out=%lld per_mat=%lld (%s, %lld blk) experts=%d\n",
           label,k,(long long)n_in,(long long)n_out,(long long)per_mat,
           aligned?"block-aligned":"NOT block-aligned",(long long)nblk,n_expert);
    printf("   vs independent ref: mism=%lld maxabs=%g -> %s\n",
           (long long)mism,maxabs,mism==0?"PASS":"FAIL");
    free(exps);free(cval);free(x);free(rowbuf);
    return mism==0?0:1;
}

int main(void){
    int rc=0;
    int32_t ids[6] = {0,3, 1,0, 2,3};
    // aligned (per_mat = 131072 exactly)
    rc |= run_case("aligned (1 block)",         4, 512, 256, 4, 2, 3, ids);
    // BLOCKER 2: per_mat not a multiple of 131072 -> per-expert ceil to 2 blocks
    rc |= run_case("BLOCKER2 non-aligned",      4, 512, 300, 4, 2, 3, ids); // 153600
    rc |= run_case("BLOCKER2 non-aligned tree2",2, 384, 200, 4, 2, 3, ids); // 76800 (<1 blk)

    // blocker-1 regression: a transposed Q4_0 view must report not-contiguous,
    // not abort (ggml_is_contiguous must keep the original non-tree path).
    // ggml_new_tensor/transpose/is_contiguous are ggml-base, no compute backend.
    {
        struct ggml_init_params ip = { 16*1024*1024, NULL, true };
        struct ggml_context *ctx = ggml_init(ip);
        struct ggml_tensor *q  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 32, 2);
        struct ggml_tensor *qt = ggml_transpose(ctx, q);
        int ok = ggml_is_contiguous(q) && !ggml_is_contiguous(qt);
        printf("blocker1: Q4_0 contig=%d transposed=%d -> %s\n",
               ggml_is_contiguous(q), ggml_is_contiguous(qt), ok?"PASS":"FAIL");
        rc |= ok?0:1;
        ggml_free(ctx);
    }
    printf("%s\n", rc==0 ? "ALL PASS" : "FAILURES");
    return rc;
}
