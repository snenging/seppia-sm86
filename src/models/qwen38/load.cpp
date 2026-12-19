#include "models/qwen38/internal.h"

#include "core/check.h"
#include "core/checkpoint.h"
#include "core/cuda_check.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "models/common/weight_helpers.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace seppia::models::qwen38 {
namespace {

std::filesystem::path resolve_model_file(const std::filesystem::path& model_path) {
    namespace fs = std::filesystem;
    if (fs::is_regular_file(model_path)) return model_path;
    if (!fs::is_directory(model_path)) {
        throw std::runtime_error("qwen38: model path does not exist: " +
                                 os::path_utf8(model_path));
    }
    fs::path found;
    for (const auto& entry : fs::directory_iterator(model_path)) {
        if (!entry.is_regular_file()) continue;
        if (parse::ascii_lower(os::path_utf8(entry.path().extension())) != ".gguf") continue;
        const std::string name = os::path_utf8(entry.path().filename());
        // Prefer the first shard of a split GGUF; otherwise take the first GGUF.
        if (name.find("-00001-of-") != std::string::npos) return entry.path();
        if (found.empty() || name < os::path_utf8(found.filename())) found = entry.path();
    }
    if (found.empty()) {
        throw std::runtime_error("qwen38: no .gguf file found in " + os::path_utf8(model_path));
    }
    return found;
}

void* alloc_bytes(Weights& w, std::size_t bytes, std::size_t align = 256) {
    if (bytes == 0) return nullptr;
    w.bufs.emplace_back(bytes);
    void* ptr = w.bufs.back().data();
    w.total_bytes += bytes;
    (void)align;
    return ptr;
}

weights::Dense load_dense_impl(checkpoint::Bundle& bundle, Weights& w, std::string_view name,
                               int rows, int cols, bool to_bf16, Stream stream) {
    SEPPIA_CHECK(rows > 0 && cols > 0, "qwen38: invalid dense dims for " + std::string(name));
    const checkpoint::TensorInfo& ti = bundle.require(name);
    const std::size_t elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);

    if (ti.storage == weights::Storage::bf16) {
        SEPPIA_CHECK(ti.bytes == elems * sizeof(uint16_t),
                     "qwen38: bf16 size mismatch for " + std::string(name));
        void* dst = alloc_bytes(w, ti.bytes);
        CUDA_CHECK(cudaMemcpyAsync(dst, ti.data, ti.bytes, cudaMemcpyHostToDevice, stream));
        return weights::Dense{.data = dst,
                              .rows = rows,
                              .cols = cols,
                              .format = weights::DenseFormat::bf16};
    }
    if (ti.storage == weights::Storage::f16 || ti.storage == weights::Storage::f32) {
        const std::vector<float> vals = bundle.read_f32(name);
        SEPPIA_CHECK(vals.size() == elems, "qwen38: float size mismatch for " + std::string(name));
        std::vector<__nv_bfloat16> bf(elems);
        for (std::size_t i = 0; i < elems; ++i) bf[i] = __float2bfloat16_rn(vals[i]);
        void* dst = alloc_bytes(w, elems * sizeof(__nv_bfloat16));
        CUDA_CHECK(cudaMemcpy(dst, bf.data(), elems * sizeof(__nv_bfloat16),
                              cudaMemcpyHostToDevice));
        return weights::Dense{.data = dst,
                              .rows = rows,
                              .cols = cols,
                              .format = weights::DenseFormat::bf16};
    }

    const std::optional<weights::DenseFormat> fmt = model::storage_to_dense(ti.storage);
    SEPPIA_CHECK(fmt.has_value(), "qwen38: unsupported dense storage for " + std::string(name));
    const std::optional<std::size_t> expect = weights::storage_bytes(ti.storage, cols, rows);
    SEPPIA_CHECK(expect.has_value() && *expect == ti.bytes,
                 "qwen38: quantized tensor size mismatch for " + std::string(name));

    if (to_bf16) {
        cuda::DeviceBuffer raw(ti.bytes);
        CUDA_CHECK(cudaMemcpyAsync(raw.data(), ti.data, ti.bytes, cudaMemcpyHostToDevice, stream));
        weights::Dense src{};
        src.data = raw.data();
        src.rows = rows;
        src.cols = cols;
        src.format = *fmt;
        void* dst = alloc_bytes(w, elems * sizeof(__nv_bfloat16));
        kernels::dense::dequant_rows(src, dst, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return weights::Dense{.data = dst,
                              .rows = rows,
                              .cols = cols,
                              .format = weights::DenseFormat::bf16};
    }

    if (*fmt == weights::DenseFormat::q8_0) {
        SEPPIA_CHECK(cols > 0 && (cols % 32) == 0,
                     "qwen38: q8_0 tensor cols not aligned for " + std::string(name));
        const std::size_t n_blk = elems / 32;
        SEPPIA_CHECK(ti.bytes == n_blk * 34, "qwen38: q8_0 tensor size mismatch for " +
                                                 std::string(name));
        cuda::DeviceBuffer raw(ti.bytes);
        CUDA_CHECK(cudaMemcpyAsync(raw.data(), ti.data, ti.bytes, cudaMemcpyHostToDevice, stream));
        std::byte* dst = static_cast<std::byte*>(alloc_bytes(w, elems + n_blk * sizeof(uint16_t)));
        kernels::dense::split_q8_0(raw.data(), n_blk, dst, dst + elems, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return weights::Dense{.data = dst,
                              .scales = dst + elems,
                              .rows = rows,
                              .cols = cols,
                              .format = weights::DenseFormat::q8_0};
    }
    void* dst = alloc_bytes(w, ti.bytes);
    CUDA_CHECK(cudaMemcpyAsync(dst, ti.data, ti.bytes, cudaMemcpyHostToDevice, stream));
    weights::Dense dense{.data = dst, .rows = rows, .cols = cols, .format = *fmt};
    if (*fmt == weights::DenseFormat::iq4_xs && (cols % 256) == 0 && rows >= 64) {
        float* row_scales = static_cast<float*>(
            alloc_bytes(w, static_cast<std::size_t>(rows) * sizeof(float)));
        dense.int8_row_scales = row_scales;
        kernels::dense::precompute_iq4_xs_row_scales(dense, row_scales, stream);
    }
    return dense;
}

weights::Dense load_dense(checkpoint::Bundle& bundle, Weights& w, std::string_view name, int rows,
                          int cols, Stream stream, bool to_bf16 = false, bool allow_s8tc = true) {
    static const bool row_major_env = std::getenv("QWEN38_ROW_MAJOR") != nullptr;
    static const bool s8tc_env = std::getenv("QWEN38_S8TC") != nullptr;
    // Default to raw row-major weights: on the IQ4_XS/IQ3_S target the s8tc tile expansion
    // (+~4 GiB) leaves no room for context/drafter, while row-major keeps ~3.6 GiB free and
    // still runs prefill at ~100 tok/s. Set QWEN38_S8TC=1 to opt back into s8tc tiles.
    const bool keep_row_major = !s8tc_env || row_major_env ||
                                name.find(".ffn_down.weight") != std::string_view::npos ||
                                name == "output.weight";
    if (to_bf16 || !allow_s8tc || row_major_env || keep_row_major)
        return load_dense_impl(bundle, w, name, rows, cols, to_bf16, stream);
    const checkpoint::TensorInfo& ti = bundle.require(name);
    if (ti.storage == weights::Storage::bf16 || ti.storage == weights::Storage::f16 ||
        ti.storage == weights::Storage::f32) {
        return load_dense_impl(bundle, w, name, rows, cols, to_bf16, stream);
    }
    const std::optional<weights::DenseFormat> fmt = model::storage_to_dense(ti.storage);
    SEPPIA_CHECK(fmt.has_value(), "qwen38: unsupported dense storage for " + std::string(name));
    if (*fmt == weights::DenseFormat::q8_0)
        return load_dense_impl(bundle, w, name, rows, cols, false, stream);
    const std::size_t s8_bytes =
        kernels::dense::s8tc_matrix_bytes(*fmt, rows, cols);
    static const bool load_trace = std::getenv("QWEN38_LOAD_TRACE") != nullptr;
    if (load_trace) {
        log::info("qwen38 load: " + std::string(name) + " fmt=" + std::string(weights::name_of(*fmt)) +
                  " " + std::to_string(rows) + "x" + std::to_string(cols) + " raw=" +
                  std::to_string(ti.bytes >> 10) + "KiB s8=" + std::to_string(s8_bytes >> 10) + "KiB");
    }
    if (s8_bytes == 0) return load_dense_impl(bundle, w, name, rows, cols, false, stream);
    const std::optional<std::size_t> expect = weights::storage_bytes(ti.storage, cols, rows);
    SEPPIA_CHECK(expect.has_value() && *expect == ti.bytes,
                 "qwen38: quantized tensor size mismatch for " + std::string(name));
    cuda::DeviceBuffer raw(ti.bytes);
    CUDA_CHECK(cudaMemcpyAsync(raw.data(), ti.data, ti.bytes, cudaMemcpyHostToDevice, stream));
    void* dst = alloc_bytes(w, s8_bytes);
    kernels::dense::repack_to_s8tc(raw.data(), *fmt, rows, cols, dst, stream);
    float* row_scales = static_cast<float*>(
        alloc_bytes(w, static_cast<std::size_t>(rows) * sizeof(float)));
    weights::Dense dense{.data = dst,
                         .rows = rows,
                         .cols = cols,
                         .format = *fmt,
                         .layout = weights::DenseLayout::s8tc_16x32,
                         .int8_row_scales = row_scales};
    kernels::dense::s8tc_precompute_int8_row_scales(dense, row_scales, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return dense;
}

const float* load_f32(checkpoint::Bundle& bundle, Weights& w, std::string_view name,
                      std::size_t expect, bool add_one_if_hf, Stream stream) {
    const checkpoint::TensorInfo& ti = bundle.require(name);
    const bool is_gguf = (bundle.container() == weights::Container::gguf);
    SEPPIA_CHECK(is_gguf || ti.storage == weights::Storage::f32 ||
                     ti.storage == weights::Storage::bf16,
                 "qwen38: unsupported scalar storage for " + std::string(name));
    std::vector<float> vals = bundle.read_f32(name);
    SEPPIA_CHECK(vals.size() == expect, "qwen38: vector size mismatch for " + std::string(name) +
                                            " (got " + std::to_string(vals.size()) + ", need " +
                                            std::to_string(expect) + ")");
    if (add_one_if_hf && !is_gguf) {
        for (float& v : vals) v += 1.0f;
    }
    void* dst = alloc_bytes(w, expect * sizeof(float));
    CUDA_CHECK(cudaMemcpyAsync(dst, vals.data(), expect * sizeof(float), cudaMemcpyHostToDevice,
                               stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return static_cast<const float*>(dst);
}

}  // namespace

std::unique_ptr<Weights> load_weights(const std::filesystem::path& model_path, const ModelConfig& cfg,
                                      Stream stream) {
    const std::filesystem::path file = resolve_model_file(model_path);
    checkpoint::Bundle bundle(file);
    SEPPIA_CHECK(bundle.container() == weights::Container::gguf,
                 "qwen38: only GGUF checkpoints are supported in this milestone");

    auto w = std::make_unique<Weights>();
    if (const gguf::File* gf = bundle.gguf(); gf != nullptr) {
        if (const auto ver = gf->kv_u64("prism.hadamard.version"); ver.has_value()) {
            SEPPIA_CHECK(*ver == 1 || *ver == 2, "qwen38: unsupported prism.hadamard.version");
            SEPPIA_CHECK(gf->kv_u64("prism.hadamard.block_size").value_or(0) == 1024,
                         "qwen38: unsupported prism.hadamard.block_size");
            const auto transform = gf->kv_string("prism.hadamard.transform");
            const auto axis = gf->kv_string("prism.hadamard.axis");
            const auto sign_mode = gf->kv_string("prism.hadamard.sign_mode");
            SEPPIA_CHECK(transform.has_value() &&
                             *transform == "normalized-sylvester-walsh-hadamard" &&
                             axis.has_value() && *axis == "input-last-dimension" &&
                             sign_mode.has_value(),
                         "qwen38: unsupported prism.hadamard metadata");
            SEPPIA_CHECK(*sign_mode == "explicit" || *sign_mode == "identity",
                         "qwen38: unsupported prism.hadamard.sign_mode");
            w->hadamard = true;
            w->had_gdn_perm = gf->kv_bool("prism.hadamard.gdn_v_grouped").value_or(false);
            if (const auto* inv = gf->kv_string_array("prism.hadamard.inverse_weight_names")) {
                for (const auto& n : *inv) {
                    if (n == "token_embd.weight") w->had_inv_embed = true;
                }
            }
            if (*sign_mode == "explicit") {
                const auto* widths = gf->kv_i32_array("prism.hadamard.sign_widths");
                const auto* values = gf->kv_i32_array("prism.hadamard.sign_values");
                SEPPIA_CHECK(widths != nullptr && values != nullptr,
                             "qwen38: missing prism.hadamard sign data");
                std::size_t off = 0;
                for (int width : *widths) {
                    SEPPIA_CHECK(width > 0 && (width % 1024) == 0 &&
                                     off + static_cast<std::size_t>(width) <= values->size(),
                                 "qwen38: invalid prism.hadamard sign width");
                    std::vector<float> host(static_cast<std::size_t>(width));
                    for (int i = 0; i < width; ++i) {
                        const int32_t v = (*values)[off + static_cast<std::size_t>(i)];
                        SEPPIA_CHECK(v == 1 || v == -1,
                                     "qwen38: prism.hadamard signs must be +/-1");
                        host[static_cast<std::size_t>(i)] = static_cast<float>(v);
                    }
                    void* dst = alloc_bytes(*w, host.size() * sizeof(float));
                    CUDA_CHECK(cudaMemcpyAsync(dst, host.data(), host.size() * sizeof(float),
                                               cudaMemcpyHostToDevice, stream));
                    if (width == 5120) w->had_signs5120 = static_cast<const float*>(dst);
                    else if (width == 6144) w->had_signs6144 = static_cast<const float*>(dst);
                    else if (width == 17408) w->had_signs17408 = static_cast<const float*>(dst);
                    off += static_cast<std::size_t>(width);
                }
                SEPPIA_CHECK(off == values->size(), "qwen38: prism.hadamard sign length mismatch");
                SEPPIA_CHECK(w->had_signs5120 && w->had_signs6144 && w->had_signs17408,
                             "qwen38: prism.hadamard missing required sign widths");
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    }
    const int hidden = cfg.hidden;
    const int layers = cfg.num_layers;
    const int q_heads = cfg.q_heads;
    const int kv_heads = cfg.kv_heads;
    const int head_dim = cfg.head_dim;
    const int rotary_dim = cfg.effective_rotary_dim();
    const int inter = cfg.inter_size;
    const int vocab = cfg.vocab_size;
    const int gdn_v_heads = cfg.gdn_v_heads;
    const int gdn_head_dim = cfg.gdn_head_dim;
    const int gdn_k_heads = cfg.gdn_k_heads;
    const int gdn_conv_k = cfg.gdn_conv_k;
    const int gdn_key_dim = gdn_k_heads * gdn_head_dim;
    const int gdn_val_dim = gdn_v_heads * gdn_head_dim;
    const int gdn_qkv_dim = 2 * gdn_key_dim + gdn_val_dim;
    const int qg_dim = 2 * q_heads * head_dim;
    const int q_dim = q_heads * head_dim;
    const int kv_dim = kv_heads * head_dim;
    (void)rotary_dim;

    w->final_norm = load_f32(bundle, *w, "output_norm.weight", static_cast<std::size_t>(hidden),
                             false, stream);
    w->embed = load_dense(bundle, *w, "token_embd.weight", vocab, hidden, stream, false, false);
    w->lm_head = load_dense(bundle, *w, "output.weight", vocab, hidden, stream);

    w->layers.resize(static_cast<std::size_t>(layers));
    for (int il = 0; il < layers; ++il) {
        LayerWeights& lw = w->layers[static_cast<std::size_t>(il)];
        const std::string p = "blk." + std::to_string(il) + ".";
        lw.attn_norm = load_f32(bundle, *w, p + "attn_norm.weight",
                                static_cast<std::size_t>(hidden), false, stream);
        lw.post_norm = load_f32(bundle, *w, p + "post_attention_norm.weight",
                                static_cast<std::size_t>(hidden), false, stream);
        lw.full = is_full_attn(il, cfg.full_attn_interval > 0 ? cfg.full_attn_interval
                                                             : k_full_interval);
        if (lw.full) {
            lw.attn.q = load_dense(bundle, *w, p + "attn_q.weight", qg_dim, hidden, stream);
            lw.attn.k = load_dense(bundle, *w, p + "attn_k.weight", kv_dim, hidden, stream);
            lw.attn.v = load_dense(bundle, *w, p + "attn_v.weight", kv_dim, hidden, stream);
            lw.attn.o = load_dense(bundle, *w, p + "attn_output.weight", hidden, q_dim, stream);
            lw.attn.q_norm = load_f32(bundle, *w, p + "attn_q_norm.weight",
                                      static_cast<std::size_t>(head_dim), false, stream);
            lw.attn.k_norm = load_f32(bundle, *w, p + "attn_k_norm.weight",
                                      static_cast<std::size_t>(head_dim), false, stream);
        } else {
            lw.gdn.qkv = load_dense(bundle, *w, p + "attn_qkv.weight", gdn_qkv_dim, hidden, stream);
            lw.gdn.z = load_dense(bundle, *w, p + "attn_gate.weight", gdn_val_dim, hidden, stream);
            // Small alpha/beta projections: dequantize to bf16 so the generic GEMV path handles
            // rows=48 regardless of source quantization.
            lw.gdn.a = load_dense(bundle, *w, p + "ssm_alpha.weight", gdn_v_heads, hidden, stream,
                                  true);
            lw.gdn.b = load_dense(bundle, *w, p + "ssm_beta.weight", gdn_v_heads, hidden, stream,
                                  true);
            lw.gdn.out = load_dense(bundle, *w, p + "ssm_out.weight", hidden, gdn_val_dim, stream);
            lw.gdn.conv_w = load_f32(
                bundle, *w, p + "ssm_conv1d.weight",
                static_cast<std::size_t>(gdn_qkv_dim) * static_cast<std::size_t>(gdn_conv_k),
                false, stream);
            lw.gdn.a_log =
                load_f32(bundle, *w, p + "ssm_a", static_cast<std::size_t>(gdn_v_heads), false,
                         stream);
            lw.gdn.dt_bias = load_f32(bundle, *w, p + "ssm_dt.bias",
                                      static_cast<std::size_t>(gdn_v_heads), false, stream);
            lw.gdn.norm_w = load_f32(bundle, *w, p + "ssm_norm.weight",
                                     static_cast<std::size_t>(gdn_head_dim), false, stream);
            lw.gdn.head_map = kernels::gdn::HeadMap::tiled;
            lw.gdn.a_is_neg_exp = true;
        }
        lw.mlp.gate = load_dense(bundle, *w, p + "ffn_gate.weight", inter, hidden, stream);
        lw.mlp.up = load_dense(bundle, *w, p + "ffn_up.weight", inter, hidden, stream);
        lw.mlp.down = load_dense(bundle, *w, p + "ffn_down.weight", hidden, inter, stream);
    }

    // Optional embedded MTP block appended after the 64 decoder layers.
    {
        const std::string mp = "blk." + std::to_string(layers) + ".";
        if (bundle.contains(mp + "nextn.eh_proj.weight")) {
            MtpWeights& m = w->mtp;
            m.present = true;
            m.enorm = load_f32(bundle, *w, mp + "nextn.enorm.weight",
                               static_cast<std::size_t>(hidden), false, stream);
            m.hnorm = load_f32(bundle, *w, mp + "nextn.hnorm.weight",
                               static_cast<std::size_t>(hidden), false, stream);
            m.shared_head_norm = load_f32(bundle, *w, mp + "nextn.shared_head_norm.weight",
                                          static_cast<std::size_t>(hidden), false, stream);
            m.eh_proj = load_dense(bundle, *w, mp + "nextn.eh_proj.weight", hidden, 2 * hidden,
                                   stream, false, false);
            m.attn_norm = load_f32(bundle, *w, mp + "attn_norm.weight",
                                   static_cast<std::size_t>(hidden), false, stream);
            m.post_norm = load_f32(bundle, *w, mp + "post_attention_norm.weight",
                                   static_cast<std::size_t>(hidden), false, stream);
            m.attn.q = load_dense(bundle, *w, mp + "attn_q.weight", qg_dim, hidden, stream,
                                  false, false);
            m.attn.k = load_dense(bundle, *w, mp + "attn_k.weight", kv_dim, hidden, stream,
                                  false, false);
            m.attn.v = load_dense(bundle, *w, mp + "attn_v.weight", kv_dim, hidden, stream,
                                  false, false);
            m.attn.o = load_dense(bundle, *w, mp + "attn_output.weight", hidden, q_dim, stream,
                                  false, false);
            m.attn.q_norm = load_f32(bundle, *w, mp + "attn_q_norm.weight",
                                     static_cast<std::size_t>(head_dim), false, stream);
            m.attn.k_norm = load_f32(bundle, *w, mp + "attn_k_norm.weight",
                                     static_cast<std::size_t>(head_dim), false, stream);
            m.mlp.gate = load_dense(bundle, *w, mp + "ffn_gate.weight", inter, hidden, stream,
                                    false, false);
            m.mlp.up = load_dense(bundle, *w, mp + "ffn_up.weight", inter, hidden, stream,
                                  false, false);
            m.mlp.down = load_dense(bundle, *w, mp + "ffn_down.weight", hidden, inter, stream,
                                    false, false);
            log::info("qwen38: native MTP weights loaded (blk." + std::to_string(layers) + ")");
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    log::info("qwen38: loaded " + std::to_string(layers) + " layers, " +
              std::to_string(w->total_bytes >> 20) + " MiB from " + os::path_utf8(file));
    return w;
}

}  // namespace seppia::models::qwen38
