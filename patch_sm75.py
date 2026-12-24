# -*- coding: utf-8 -*-
"""Patch spiritbuun/buun-llama-cpp dsv4-hc.cu for Turing (sm_75) compatibility.

On sm_75 GPUs (such as Tesla T4), ampere_mma_available(cc) is false, so BF16
hc_mix calls with nt > 8 (e.g., 9..32 remainder tokens in a prompt) fall through
to the scalar switch(nt) which only handles 1..8 and aborts with
'hc_mix: unsupported token count N'.

This patch loops over nt in chunks of up to 8 tokens, reusing the exact same
dsv4_hc_mix_launch<1..8> CUDA kernels with verified per-token strides
(x: hc*n_embd, mixed: n_embd, inject: hc).
"""
import sys

path = sys.argv[1]
txt = open(path, encoding="utf-8").read()

old = """#define DSV4_HC_MIX_CASE(N) case N: dsv4_hc_mix_launch<N>(stream, (const float *) x->data, (const float *) w_norm->data, \\
        (const uint4 *) w_down->data, wi, (const uint4 *) w_up->data, lo.get(), rs.get(), mixed, inject, n_embd, r, \\
        w_inject ? hc : 0, w_down->nb[1]/16, swi, w_up->nb[1]/16, eps, scale); break;
    switch (nt) {
        DSV4_HC_MIX_CASE(1)
        DSV4_HC_MIX_CASE(2)
        DSV4_HC_MIX_CASE(3)
        DSV4_HC_MIX_CASE(4)
        DSV4_HC_MIX_CASE(5)
        DSV4_HC_MIX_CASE(6)
        DSV4_HC_MIX_CASE(7)
        DSV4_HC_MIX_CASE(8)
        default: GGML_ABORT("hc_mix: unsupported token count %d", nt);
    }
#undef DSV4_HC_MIX_CASE"""

new = """#define DSV4_HC_MIX_CASE(N) case N: dsv4_hc_mix_launch<N>(stream, x_chunk, (const float *) w_norm->data, \\
        (const uint4 *) w_down->data, wi, (const uint4 *) w_up->data, lo.get(), rs.get(), mixed_chunk, inject_chunk, n_embd, r, \\
        w_inject ? hc : 0, w_down->nb[1]/16, swi, w_up->nb[1]/16, eps, scale); break;
    for (int off = 0; off < nt; off += 8) {
        const int cur = (nt - off) > 8 ? 8 : (nt - off);
        const float * x_chunk      = (const float *) x->data + (int64_t) off * hc * n_embd;
        float       * mixed_chunk  = mixed + (int64_t) off * n_embd;
        float       * inject_chunk = inject + (int64_t) off * hc;
        switch (cur) {
            DSV4_HC_MIX_CASE(1)
            DSV4_HC_MIX_CASE(2)
            DSV4_HC_MIX_CASE(3)
            DSV4_HC_MIX_CASE(4)
            DSV4_HC_MIX_CASE(5)
            DSV4_HC_MIX_CASE(6)
            DSV4_HC_MIX_CASE(7)
            DSV4_HC_MIX_CASE(8)
            default: GGML_ABORT("hc_mix: unsupported token count %d", cur);
        }
    }
#undef DSV4_HC_MIX_CASE"""

if "while (remaining > 8)" in txt or "for (int off = 0; off < nt; off += 8)" in txt:
    print("dsv4-hc.cu already handles nt > 8 (fixed upstream), skipping patch.")
    sys.exit(0)

assert old in txt, "Target block not found in dsv4-hc.cu!"
txt = txt.replace(old, new, 1)
open(path, "w", encoding="utf-8").write(txt)
print("Successfully patched dsv4-hc.cu for sm_75 nt>8 chunked launch!")
