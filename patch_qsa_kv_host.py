#!/usr/bin/env python3
"""
Patch spiritbuun/buun-llama-cpp to support LLAMA_QSA_KV_HOST=1 for Qwen4-35B-A3B:
  1. In llama-memory-hybrid.cpp: keep only mem_attn (the 10 QSA full-attention K/V layers)
     in host RAM when LLAMA_QSA_KV_HOST=1 on LLM_ARCH_QWEN4EXP, while keeping the 30
     GatedDeltaNet recurrent states (mem_recr) AND 10 QSA indexer key caches (mem_idx) on GPU.
  2. In src/models/qwen4exp.cpp:
     - When LLAMA_QSA_KV_HOST=1, enter build_qsa_gather whenever n_tps * n_sel < n_kv
       (e.g., all decode steps past 2K context) and finish indexer selection before cpy_k/cpy_v
       so store + host gather execute in a single CPU split.
     - Inside build_qsa_gather, use upstream PR #34174's zero-dequant raw-byte gather trick:
       reinterpret quantized KV rows (q8_0 / q4_0 / f16) as F32 words for pure memcpy on CPU,
       then reinterpret back to the quantized type so only ~11-21 MiB of selected rows transfer
       over PCIe to GPU FlashAttention per token across all 10 layers!
"""
import pathlib
import sys


def patch_hybrid(path: pathlib.Path) -> None:
    text = path.read_text(encoding="utf-8")
    if "LLAMA_QSA_KV_HOST" in text:
        print(f"{path}: already patched, skipping.")
        return

    # Ensure <cstdlib> is included
    if "#include <cstdlib>" not in text:
        anchor_inc = '#include "llama-context.h"\n'
        assert anchor_inc in text, f"Could not find include anchor in {path}"
        text = text.replace(anchor_inc, anchor_inc + "#include <cstdlib>\n", 1)

    helper = """static bool llama_qsa_kv_host_enabled(const llama_model & model) {
    if (model.arch != LLM_ARCH_QWEN4EXP) {
        return false;
    }
    const char * e = std::getenv("LLAMA_QSA_KV_HOST");
    return e != nullptr && std::atoi(e) != 0;
}

"""
    anchor_ctor = "llama_memory_hybrid::llama_memory_hybrid(\n"
    assert anchor_ctor in text, f"Could not find constructor in {path}"
    text = text.replace(anchor_ctor, helper + anchor_ctor, 1)

    old_mem_attn = """    mem_attn(new llama_kv_cache(
        model,
        model.hparams,
        type_k,
        type_v,
        v_trans,
        offload,"""
    new_mem_attn = """    mem_attn(new llama_kv_cache(
        model,
        model.hparams,
        type_k,
        type_v,
        v_trans,
        offload && !llama_qsa_kv_host_enabled(model),"""
    assert old_mem_attn in text, f"Could not find mem_attn offload arg in {path}"
    text = text.replace(old_mem_attn, new_mem_attn, 1)

    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"Successfully patched {path} for LLAMA_QSA_KV_HOST!")


def patch_kv_cache_pinned(path: pathlib.Path) -> None:
    text = path.read_text(encoding="utf-8")
    if "LLAMA_QSA_KV_HOST_PINNED" in text:
        print(f"{path}: already patched for pinned QSA host KV, skipping.")
        return

    old_buft = """        const char * dev_name = "CPU";

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

        if (offload) {
            auto * dev = model.dev_layer(il);
            buft = ggml_backend_dev_buffer_type(dev);

            dev_name = ggml_backend_dev_name(dev);
        }"""

    new_buft = """        const char * dev_name = "CPU";

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

        if (offload) {
            auto * dev = model.dev_layer(il);
            buft = ggml_backend_dev_buffer_type(dev);

            dev_name = ggml_backend_dev_name(dev);
        } else if (model.arch == LLM_ARCH_QWEN4EXP) {
            static const bool qsa_kv_host = [] {
                const char * e = std::getenv("LLAMA_QSA_KV_HOST");
                return e != nullptr && std::atoi(e) != 0;
            }();
            static const bool qsa_kv_host_pinned = [] {
                const char * e = std::getenv("LLAMA_QSA_KV_HOST_PINNED");
                return e == nullptr || std::atoi(e) != 0;
            }();
            if (qsa_kv_host && qsa_kv_host_pinned) {
                auto * dev = model.dev_layer(il);
                if (dev != nullptr) {
                    auto * host_buft = ggml_backend_dev_host_buffer_type(dev);
                    if (host_buft != nullptr && ggml_backend_buft_is_host(host_buft)) {
                        buft = host_buft;
                        dev_name = ggml_backend_buft_name(buft);
                    }
                }
            }
        }"""

    assert old_buft in text, f"Could not find KV buft anchor in {path}"
    text = text.replace(old_buft, new_buft, 1)
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"Successfully patched {path} for pinned CUDA_Host QSA KV!")


def patch_qwen4exp(path: pathlib.Path) -> None:
    text = path.read_text(encoding="utf-8")

    # 0. Wire build_cvec(res_hc, il) before l_last callback so --decensor and --cvec-mode project
    #    actually apply orthogonal refusal projection during Qwen4 inference (matches deepseek4.cpp).
    if "build_cvec(res_hc, il)" not in text:
        old_cvec = """        res_hc = build_hc_combine(res_hc, cur, inject, il);

        // "l_last" is the layer output name that build_cvec and imatrix look for
        cb(res_hc, "l_last", il);"""
        new_cvec = """        res_hc = build_hc_combine(res_hc, cur, inject, il);
        res_hc = build_cvec(res_hc, il);

        // "l_last" is the layer output name that build_cvec and imatrix look for
        cb(res_hc, "l_last", il);"""
        assert old_cvec in text, f"Could not find build_cvec anchor in {path}"
        text = text.replace(old_cvec, new_cvec, 1)
        print(f"Successfully patched {path} to wire build_cvec(res_hc, il) for --decensor!")

    if "LLAMA_QSA_KV_HOST" in text:
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"{path}: LLAMA_QSA_KV_HOST already patched, skipping.")
        return

    # 1. In build_attn_qsa: check LLAMA_QSA_KV_HOST, expand selection before cpy_k/cpy_v when gathering from host,
    #    and lower the gather threshold from 4*n_tps*n_sel < n_kv to n_tps*n_sel < n_kv for host KV.
    old_store = """    // Keep k_cur adjacent to cpy_k and v_cur adjacent to cpy_v so CUDA fuses FWHT -> Q8_0 SET_ROWS.
    ggml_build_forward_expand(gf, q_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache"""

    new_store = """    // Keep k_cur adjacent to cpy_k and v_cur adjacent to cpy_v so CUDA fuses FWHT -> Q8_0 SET_ROWS.
    ggml_build_forward_expand(gf, q_cur);

    const auto * mctx_cur = inp->mctx;

    static const bool qsa_kv_host = [] {
        const char * e = std::getenv("LLAMA_QSA_KV_HOST");
        return e != nullptr && std::atoi(e) != 0;
    }();
    const int64_t n_tps_pre = inp->get_kq_mask()->ne[1];
    const bool use_gather = cparams.flash_attn && (
        qsa_kv_host
            ? (n_tps_pre * n_sel < mctx_cur->get_n_kv())
            : (4 * n_tps_pre * n_sel < mctx_cur->get_n_kv()));

    // Finish GPU selection before CPU cpy_k/cpy_v so store + host gather stay in one CPU split.
    if (qsa_kv_host && use_gather && qsa_selected_idxs && qsa_selected_live) {
        ggml_build_forward_expand(gf, qsa_selected_idxs);
        ggml_build_forward_expand(gf, qsa_selected_live);
    }

    // store to KV cache"""

    assert old_store in text, f"Could not find build_attn_qsa store anchor in {path}"
    text = text.replace(old_store, new_store, 1)

    old_dispatch = """    const int64_t n_tps = mask->ne[1];
    ggml_tensor * cur = cparams.flash_attn && 4*n_tps*n_sel < mctx_cur->get_n_kv()
        ? build_qsa_gather(inp, q, kq_scale, il)
        : build_attn_mha(q, k, v, nullptr, mask, nullptr, nullptr, n_sel, kq_scale, il);"""

    new_dispatch = """    ggml_tensor * cur = use_gather
        ? build_qsa_gather(inp, q, kq_scale, il)
        : build_attn_mha(q, k, v, nullptr, mask, nullptr, nullptr, n_sel, kq_scale, il);"""

    assert old_dispatch in text, f"Could not find build_attn_qsa dispatch anchor in {path}"
    text = text.replace(old_dispatch, new_dispatch, 1)

    # 2. In build_qsa_gather: when LLAMA_QSA_KV_HOST=1 and non-turbo host KV, do raw-byte memcpy gather on CPU
    #    (same technique as upstream llama.cpp PR #34174) so quantized q8_0/q4_0 rows are sent directly to GPU FA.
    old_gather = """    // All heads belonging to a cell are adjacent, so each gather row is one complete cell.
    ggml_tensor * k_cells = ggml_view_3d(ctx0, k_all, k_all->ne[0]*k_all->ne[1], n_kv, n_stream,
            k_all->nb[2], k_all->nb[3], 0);
    ggml_tensor * v_cells = ggml_view_3d(ctx0, v_all, v_all->ne[0]*v_all->ne[1], n_kv, n_stream,
            v_all->nb[2], v_all->nb[3], 0);

    // The ubatch lays each stream's queries contiguously, matching top_k's stream dimension.
    ggml_tensor * idx_stream = ggml_reshape_2d(ctx0, top_k, width*n_tps, n_stream);
    ggml_tensor * k_sel = ggml_get_rows(ctx0, k_cells, idx_stream);
    ggml_tensor * v_sel = ggml_get_rows(ctx0, v_cells, idx_stream);

    k_sel = ggml_reshape_4d(ctx0, k_sel, k_all->ne[0], k_all->ne[1], width, n_q);
    v_sel = ggml_reshape_4d(ctx0, v_sel, v_all->ne[0], v_all->ne[1], width, n_q);"""

    new_gather = """    static const bool qsa_kv_host = [] {
        const char * e = std::getenv("LLAMA_QSA_KV_HOST");
        return e != nullptr && std::atoi(e) != 0;
    }();

    ggml_tensor * k_sel = nullptr;
    ggml_tensor * v_sel = nullptr;

    const size_t row_k = ggml_row_size(k_all->type, k_all->ne[0] * k_all->ne[1]);
    const size_t row_v = ggml_row_size(v_all->type, v_all->ne[0] * v_all->ne[1]);
    const bool raw_host_gather =
        qsa_kv_host && n_stream == 1 && !ggml_is_turbo_kv_type(k_all->type) &&
        !ggml_is_turbo_kv_type(v_all->type) &&
        sched != nullptr && backend_cpu != nullptr &&
        ggml_backend_sched_get_n_backends(sched) > 1 &&
        row_k % sizeof(float) == 0 && (size_t) k_all->nb[2] == row_k &&
        row_v % sizeof(float) == 0 && (size_t) v_all->nb[2] == row_v;

    if (raw_host_gather) {
        auto view_as = [&](ggml_tensor * t, ggml_type type, int64_t ne0, int64_t ne1) {
            ggml_tensor * r = ggml_new_tensor_2d(ctx0, type, ne0, ne1);
            GGML_ASSERT(r->nb[1] == t->nb[1]);
            r->view_src  = t->view_src ? t->view_src : t;
            r->view_offs = t->view_src ? t->view_offs : 0;
            r->op        = GGML_OP_VIEW;
            r->src[0]    = t;
            return r;
        };
        ggml_tensor * idx_1d = ggml_reshape_1d(ctx0, top_k, width * n_tps);
        auto gather_raw = [&](ggml_tensor * t_all, size_t row) {
            ggml_tensor * t2d = ggml_view_2d(ctx0, t_all, t_all->ne[0] * t_all->ne[1], n_kv, row, 0);
            ggml_tensor * g   = ggml_get_rows(ctx0, view_as(t2d, GGML_TYPE_F32, row / sizeof(float), n_kv), idx_1d);
            ggml_backend_sched_set_tensor_backend(sched, g, backend_cpu);
            g = view_as(g, t_all->type, t_all->ne[0] * t_all->ne[1], width * n_tps);
            return ggml_reshape_4d(ctx0, g, t_all->ne[0], t_all->ne[1], width, n_q);
        };
        k_sel = gather_raw(k_all, row_k);
        v_sel = gather_raw(v_all, row_v);
    } else {
        // All heads belonging to a cell are adjacent, so each gather row is one complete cell.
        ggml_tensor * k_cells = ggml_view_3d(ctx0, k_all, k_all->ne[0]*k_all->ne[1], n_kv, n_stream,
                k_all->nb[2], k_all->nb[3], 0);
        ggml_tensor * v_cells = ggml_view_3d(ctx0, v_all, v_all->ne[0]*v_all->ne[1], n_kv, n_stream,
                v_all->nb[2], v_all->nb[3], 0);

        // The ubatch lays each stream's queries contiguously, matching top_k's stream dimension.
        ggml_tensor * idx_stream = ggml_reshape_2d(ctx0, top_k, width*n_tps, n_stream);
        k_sel = ggml_get_rows(ctx0, k_cells, idx_stream);
        v_sel = ggml_get_rows(ctx0, v_cells, idx_stream);

        k_sel = ggml_reshape_4d(ctx0, k_sel, k_all->ne[0], k_all->ne[1], width, n_q);
        v_sel = ggml_reshape_4d(ctx0, v_sel, v_all->ne[0], v_all->ne[1], width, n_q);
    }"""

    assert old_gather in text, f"Could not find build_qsa_gather anchor in {path}"
    text = text.replace(old_gather, new_gather, 1)

    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"Successfully patched {path} for LLAMA_QSA_KV_HOST raw-byte gather!")


def patch_fattn_bounded_turing(path: pathlib.Path) -> None:
    text = path.read_text(encoding="utf-8")
    old = """    // Ampere only (the measured target; Ada and newer and every AMD device keep the unbounded route)
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_AMPERE || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
        return p;
    }"""
    new = """    // Turing+ through Ampere (enables GGML_CUDA_PREFILL_KV_MIB bounded D=256 FP16 prefill on Tesla T4 sm_75)
    const int cc = ggml_cuda_info().devices[device].cc;
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) || cc < GGML_CUDA_CC_TURING || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
        return p;
    }"""
    if "cc < GGML_CUDA_CC_TURING || cc >= GGML_CUDA_CC_ADA_LOVELACE" in text:
        print(f"{path}: already patched for Turing bounded prefill, skipping.")
        return
    assert old in text, f"Could not find bounded prefill cc guard in {path}"
    text = text.replace(old, new, 1)
    path.write_text(text, encoding="utf-8", newline="\n")
    print(f"Successfully patched {path} to enable bounded FP16 prefill on Turing (sm_75)!")


def main() -> None:
    if len(sys.argv) != 2:
        print("Usage: patch_qsa_kv_host.py <buun-llama-cpp-root>")
        sys.exit(1)
    root = pathlib.Path(sys.argv[1])
    patch_hybrid(root / "src" / "llama-memory-hybrid.cpp")
    patch_kv_cache_pinned(root / "src" / "llama-kv-cache.cpp")
    patch_qwen4exp(root / "src" / "models" / "qwen4exp.cpp")
    patch_fattn_bounded_turing(root / "ggml" / "src" / "ggml-cuda" / "fattn.cu")


if __name__ == "__main__":
    main()
