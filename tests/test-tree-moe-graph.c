/*
 * test-tree-moe-graph.c - exercise the shipped ggml_mul_mat_id_tree op inside a
 * real ggml graph, and the blocker-1 contiguity regression.
 *
 * Independent reference: every weight of expert e decodes to a known constant
 * c_e, so expert e's output is exactly c_e * sum(activation) - computed WITHOUT
 * any tree decode. Covers a NON-block-aligned expert (blocker 2) via a TREE4
 * tensor whose per-expert matrix (n_in*n_out) is not a multiple of 131072;
 * ggml_nbytes sizes it per-expert-aligned.
 *
 * Blocker-1 regression: a transposed Q4_0 view must report not-contiguous, not
 * abort (ggml_is_contiguous must keep the original non-tree path).
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "ggml.h"
#include "ggml-cpu.h"
#define GGML_COMMON_DECL_C
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

static uint16_t f32_bf16(float f){ uint32_t b; memcpy(&b,&f,4); return (uint16_t)(b>>16); }
static float    bf16_f32(uint16_t h){ uint32_t b=((uint32_t)h)<<16; float f; memcpy(&f,&b,4); return f; }

// fill a TREE4 exps tensor so every weight of expert e decodes to constant c_e.
// all planes 0 -> prefix 0 -> heap node 2^4+0, stored at tables[2^4-2]=tables[14].
static void fill_const_experts(struct ggml_tensor *exps, int k, const float *c) {
    const int64_t n_in=exps->ne[0], n_out=exps->ne[1], n_expert=exps->ne[2];
    const int64_t per_mat = n_in*n_out;
    const size_t  bb = (size_t)TREE_NTAB*2 + (size_t)k*TREE_PLANE_BYTES;
    const int64_t nblk = (per_mat + QK_TREE - 1)/QK_TREE;
    const size_t  per_expert_bytes = (size_t)nblk*bb;
    uint8_t *base = (uint8_t*)exps->data;
    memset(base, 0, ggml_nbytes(exps));
    for (int64_t e=0;e<n_expert;++e)
        for (int64_t b=0;b<nblk;++b){
            uint16_t *tables = (uint16_t*)(base + (size_t)e*per_expert_bytes + (size_t)b*bb);
            tables[(1<<k) - 2] = f32_bf16(c[e]);
        }
}

static int run_case(const char *label, int k, int64_t n_in, int64_t n_out,
                    int n_expert, int n_used, int n_tokens) {
    size_t mem = (size_t)512*1024*1024;
    struct ggml_init_params ip={mem,NULL,false};
    struct ggml_context *ctx=ggml_init(ip);

    enum ggml_type tt = (k==2)?GGML_TYPE_TREE2:GGML_TYPE_TREE4;
    struct ggml_tensor *exps = ggml_new_tensor_3d(ctx, tt, n_in, n_out, n_expert);
    float *cval = (float*)malloc(n_expert*sizeof(float));
    for (int e=0;e<n_expert;++e) cval[e] = bf16_f32(f32_bf16(0.05f*(e+1)-0.1f));
    fill_const_experts(exps, k, cval);

    struct ggml_tensor *x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_in, 1, n_tokens);
    for (int64_t i=0;i<n_in*n_tokens;++i) ((float*)x->data)[i] = (float)((i*2654435761u)%97)/97.0f - 0.5f;
    struct ggml_tensor *ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);
    int32_t idv[64]; for (int i=0;i<n_used*n_tokens;++i) idv[i] = (i*3+1) % n_expert;
    memcpy(ids->data, idv, (size_t)n_used*n_tokens*sizeof(int32_t));

    struct ggml_tensor *out = ggml_mul_mat_id_tree(ctx, exps, x, ids); // [n_out,n_used,n_tokens]
    struct ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    enum ggml_status st = ggml_graph_compute_with_ctx(ctx, gf, 4);

    int64_t mism=0; double maxabs=0;
    for (int t=0;t<n_tokens;++t){
        double sx=0;
        for (int64_t c=0;c<n_in;++c) sx += (double)((float*)x->data)[t*n_in+c];
        for (int s=0;s<n_used;++s){
            int e = idv[s + t*n_used];
            for (int64_t r=0;r<n_out;++r){
                double got = (double)((float*)out->data)[r + s*n_out + t*n_out*n_used];
                double ref = (double)cval[e]*sx;
                double d = got-ref;
                if (d<0) d=-d;
                if (d > 1e-3) mism++;
                if (d>maxabs) maxabs=d;
            }
        }
    }
    const int aligned = ((n_in*n_out) % QK_TREE)==0;
    printf("%-26s k=%d n_in=%lld n_out=%lld per_mat=%lld (%s) status=%d mism=%lld maxabs=%g -> %s\n",
           label,k,(long long)n_in,(long long)n_out,(long long)(n_in*n_out),
           aligned?"aligned":"NOT aligned",(int)st,(long long)mism,maxabs,
           (st==GGML_STATUS_SUCCESS && mism==0)?"PASS":"FAIL");
    int ok = (st==GGML_STATUS_SUCCESS && mism==0);
    free(cval); ggml_free(ctx);
    return ok?0:1;
}

int main(void){
    int rc=0;
    rc |= run_case("tree4 aligned",      4, 512, 256, 4, 2, 3); // 131072
    rc |= run_case("tree4 NOT aligned",  4, 512, 300, 4, 2, 3); // 153600 -> 2 blk/expert
    rc |= run_case("tree2 NOT aligned",  2, 384, 200, 4, 2, 3); // 76800

    // blocker-1 regression: transposed Q4_0 view must not abort
    struct ggml_init_params ip={16*1024*1024,NULL,false};
    struct ggml_context *ctx=ggml_init(ip);
    struct ggml_tensor *q  = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0, 32, 2);
    struct ggml_tensor *qt = ggml_transpose(ctx, q);
    int ok = ggml_is_contiguous(q) && !ggml_is_contiguous(qt);
    printf("blocker1: Q4_0 contig=%d transposed contig=%d -> %s\n",
           ggml_is_contiguous(q), ggml_is_contiguous(qt), ok?"PASS":"FAIL");
    ggml_free(ctx);
    rc |= ok?0:1;

    printf("%s\n", rc==0?"ALL PASS":"FAILURES");
    return rc;
}
