#include "models/qwen38/internal.h"

#include "core/check.h"
#include "core/checkpoint.h"
#include "core/cuda_check.h"
#include "core/log.h"
#include "core/os.h"
#include "core/parse.h"
#include "core/perf.h"
#include "core/uploader.h"
#include "lora/lora.h"
#include "models/common/weight_layout.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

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

// Streams weight tensors from the GGUF file through a small pinned bounce ring instead of
// letting cudaMemcpyAsync fault the whole ~15 GiB file mapping into the process working set.
// Each flush covers one layer (or the embedding/lm_head pair): file pages touched by a buffered
// fallback are trimmed right afterwards, so host physical memory stays bounded by the bounce
// buffers rather than by the model size.
struct LoraAliasCtx {
    int num_layers = 0;
};

bool parse_lora_layer_key(std::string_view key, int num_layers, int& out_layer,
                          std::string_view& out_part) noexcept {
    std::string_view rest;
    if (key.starts_with("blk.")) rest = key.substr(4);
    else if (key.starts_with("layers.")) rest = key.substr(7);
    else return false;
    const std::size_t dot = rest.find('.');
    if (dot == std::string_view::npos || dot == 0 || dot + 1 >= rest.size()) return false;
    int il = 0;
    for (std::size_t i = 0; i < dot; ++i) {
        const char ch = rest[i];
        if (ch < '0' || ch > '9') return false;
        il = il * 10 + (ch - '0');
        if (il >= num_layers) return false;
    }
    out_layer = il;
    out_part = rest.substr(dot + 1);
    return true;
}

std::optional<lora::Alias> resolve_qwen38_lora_alias(const void* ctx,
                                                     std::string_view raw_key) {
    const auto& m = *static_cast<const LoraAliasCtx*>(ctx);
    const std::string_view key = lora::strip_weight_suffix(raw_key);
    if (key == "lm_head" || key == "output") return lora::Alias{"output.weight", 0, false};
    if (key == "embed_tokens" || key == "token_embd") {
        return lora::Alias{"token_embd.weight", 0, false};
    }
    int il = 0;
    std::string_view part;
    if (!parse_lora_layer_key(key, m.num_layers, il, part)) return std::nullopt;
    const std::string gp = "blk." + std::to_string(il) + ".";
    auto tgt = [&](std::string_view gguf) {
        return lora::Alias{gp + std::string(gguf) + ".weight", 0, false};
    };
    if (part == "attn_q" || part == "self_attn.q_proj") return tgt("attn_q");
    if (part == "attn_k" || part == "self_attn.k_proj") return tgt("attn_k");
    if (part == "attn_v" || part == "self_attn.v_proj") return tgt("attn_v");
    if (part == "attn_output" || part == "self_attn.o_proj") return tgt("attn_output");
    if (part == "attn_qkv" || part == "linear_attn.in_proj_qkv") return tgt("attn_qkv");
    if (part == "attn_gate" || part == "linear_attn.in_proj_z") return tgt("attn_gate");
    if (part == "ssm_beta" || part == "linear_attn.in_proj_b") return tgt("ssm_beta");
    if (part == "ssm_alpha" || part == "linear_attn.in_proj_a") return tgt("ssm_alpha");
    if (part == "ssm_out" || part == "linear_attn.out_proj") return tgt("ssm_out");
    if (part == "ffn_gate" || part == "mlp.gate_proj") return tgt("ffn_gate");
    if (part == "ffn_up" || part == "mlp.up_proj") return tgt("ffn_up");
    if (part == "ffn_down" || part == "mlp.down_proj") return tgt("ffn_down");
    if (part == "nextn.eh_proj" || part == "eh_proj") return tgt("nextn.eh_proj");
    return std::nullopt;
}

std::vector<lora::Linear> collect_qwen38_lora_linears(const checkpoint::Bundle& bundle,
                                                      const ModelConfig& cfg, int qg_dim,
                                                      int kv_dim, int gdn_qkv_dim,
                                                      int gdn_val_dim, int gdn_v_heads,
                                                      int layers, int full_iv, bool has_mtp) {
    std::vector<lora::Linear> out;
    auto add = [&](std::string name, int rows, int cols) {
        if (bundle.contains(name)) out.push_back(lora::Linear{std::move(name), rows, cols});
    };
    add("token_embd.weight", cfg.vocab_size, cfg.hidden);
    add("output.weight", cfg.vocab_size, cfg.hidden);
    for (int il = 0; il < layers; ++il) {
        const std::string gp = "blk." + std::to_string(il) + ".";
        if (is_full_attn(il, full_iv)) {
            add(gp + "attn_q.weight", qg_dim, cfg.hidden);
            add(gp + "attn_k.weight", kv_dim, cfg.hidden);
            add(gp + "attn_v.weight", kv_dim, cfg.hidden);
            add(gp + "attn_output.weight", cfg.hidden, cfg.q_heads * cfg.head_dim);
        } else {
            add(gp + "attn_qkv.weight", gdn_qkv_dim, cfg.hidden);
            add(gp + "attn_gate.weight", gdn_val_dim, cfg.hidden);
            add(gp + "ssm_alpha.weight", gdn_v_heads, cfg.hidden);
            add(gp + "ssm_beta.weight", gdn_v_heads, cfg.hidden);
            add(gp + "ssm_out.weight", cfg.hidden, gdn_val_dim);
        }
        add(gp + "ffn_gate.weight", cfg.inter_size, cfg.hidden);
        add(gp + "ffn_up.weight", cfg.inter_size, cfg.hidden);
        add(gp + "ffn_down.weight", cfg.hidden, cfg.inter_size);
    }
    if (has_mtp) {
        const std::string mp = "blk." + std::to_string(layers) + ".";
        add(mp + "nextn.eh_proj.weight", cfg.hidden, 2 * cfg.hidden);
        add(mp + "attn_q.weight", qg_dim, cfg.hidden);
        add(mp + "attn_k.weight", kv_dim, cfg.hidden);
        add(mp + "attn_v.weight", kv_dim, cfg.hidden);
        add(mp + "attn_output.weight", cfg.hidden, cfg.q_heads * cfg.head_dim);
        add(mp + "ffn_gate.weight", cfg.inter_size, cfg.hidden);
        add(mp + "ffn_up.weight", cfg.inter_size, cfg.hidden);
        add(mp + "ffn_down.weight", cfg.hidden, cfg.inter_size);
    }
    return out;
}

class WeightLoader {
  public:
    explicit WeightLoader(Stream stream) : stream_(stream) {}
    ~WeightLoader() noexcept { uploader_.release_gpu(); }

    WeightLoader(const WeightLoader&) = delete;
    WeightLoader& operator=(const WeightLoader&) = delete;

    Stream stream() const noexcept { return stream_; }

    void set_lora(const lora::Stack* stack) noexcept { lora_ = stack; }
    bool has_lora(std::string_view name) const noexcept {
        return lora_ != nullptr && lora::has_entries(*lora_, lora::Apply::fold, name);
    }
    std::vector<lora::Factors> read_lora_factors(std::string_view name) {
        SEPPIA_CHECK(lora_ != nullptr, "qwen38: LoRA stack is not configured");
        const std::size_t bytes = lora::factor_bytes(*lora_, lora::Apply::fold, name);
        if (bytes == 0) return {};
        cuda::DeviceBuffer& buf = scratch(bytes);
        std::vector<std::byte> stage(bytes);
        std::vector<lora::Factors> factors = lora::read_factors_host(
            *lora_, lora::Apply::fold, name, stage.data(),
            reinterpret_cast<std::uintptr_t>(buf.data()));
        copy_host(buf.data(), stage.data(), bytes);
        return factors;
    }
    void* lora_fold_scratch(std::size_t* bytes_out = nullptr) {
        constexpr std::size_t k_scratch_bytes = std::size_t{64} << 20;
        if (!lora_fold_scratch_) lora_fold_scratch_ = cuda::DeviceBuffer(k_scratch_bytes);
        if (bytes_out != nullptr) *bytes_out = k_scratch_bytes;
        return lora_fold_scratch_.data();
    }
    void note_lora_applied(std::string_view name) {
        lora_applied_.emplace(lora::strip_prefixes(name));
        ++lora_tensors_;
    }
    void add_lora_bytes(std::size_t bytes) noexcept { lora_bytes_ += bytes; }
    const std::unordered_set<std::string>& lora_applied_targets() const noexcept {
        return lora_applied_;
    }
    int lora_tensors() const noexcept { return lora_tensors_; }
    std::size_t lora_bytes() const noexcept { return lora_bytes_; }

    void copy_tensor(void* dst, const checkpoint::TensorInfo& ti) {
        if (ti.bytes == 0) return;
        if (ti.mapped != nullptr) {
            pending_.push_back(cuda::UploadSlice{ti.mapped, ti.file_offset, ti.bytes, dst, nullptr});
        } else {
            copy_host(dst, ti.data, ti.bytes);
        }
    }

    void copy_host(void* dst, const void* src, std::size_t bytes) {
        if (bytes == 0) return;
        HostPending hp;
        hp.dst = dst;
        hp.bytes.resize(bytes);
        std::memcpy(hp.bytes.data(), src, bytes);
        host_.push_back(std::move(hp));
    }

    cuda::DeviceBuffer& scratch(std::size_t bytes) {
        scratch_.push_back(std::make_unique<cuda::DeviceBuffer>(bytes));
        return *scratch_.back();
    }

    void after_upload(std::function<void()> fn) {
        if (fn) callbacks_.push_back(std::move(fn));
    }

    void flush() {
        if (!pending_.empty() || !host_.empty()) {
            std::vector<cuda::UploadSlice> slices;
            slices.reserve(pending_.size() + host_.size());
            for (const cuda::UploadSlice& s : pending_) slices.push_back(s);
            for (const HostPending& h : host_) {
                slices.push_back(cuda::UploadSlice{nullptr, 0, h.bytes.size(), h.dst,
                                                   h.bytes.data()});
            }
            (void)uploader_.upload(slices, stream_);
            pending_.clear();
            host_.clear();
        }
        if (!callbacks_.empty()) {
            for (const std::function<void()>& fn : callbacks_) fn();
            CUDA_CHECK(cudaStreamSynchronize(stream_));
            callbacks_.clear();
        }
        scratch_.clear();
        os::trim_working_set();
    }

  private:
    struct HostPending {
        void* dst = nullptr;
        std::vector<std::byte> bytes;
    };

    Stream stream_{};
    cuda::Uploader uploader_{};
    std::vector<cuda::UploadSlice> pending_;
    std::vector<HostPending> host_;
    std::vector<std::unique_ptr<cuda::DeviceBuffer>> scratch_;
    std::vector<std::function<void()>> callbacks_;
    const lora::Stack* lora_ = nullptr;
    cuda::DeviceBuffer lora_fold_scratch_;
    std::unordered_set<std::string> lora_applied_;
    int lora_tensors_ = 0;
    std::size_t lora_bytes_ = 0;
};

weights::Dense load_dense_impl(checkpoint::Bundle& bundle, Weights& w, WeightLoader& loader,
                               std::string_view name, int rows, int cols, bool to_bf16) {
    Stream stream = loader.stream();
    SEPPIA_CHECK(rows > 0 && cols > 0, "qwen38: invalid dense dims for " + std::string(name));
    const checkpoint::TensorInfo& ti = bundle.require(name);
    const std::size_t elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);

    if (ti.storage == weights::Storage::bf16) {
        SEPPIA_CHECK(ti.bytes == elems * sizeof(uint16_t),
                     "qwen38: bf16 size mismatch for " + std::string(name));
        void* dst = alloc_bytes(w, ti.bytes);
        loader.copy_tensor(dst, ti);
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
        loader.copy_host(dst, bf.data(), elems * sizeof(__nv_bfloat16));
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
        cuda::DeviceBuffer& raw = loader.scratch(ti.bytes);
        loader.copy_tensor(raw.data(), ti);
        weights::Dense src{};
        src.data = raw.data();
        src.rows = rows;
        src.cols = cols;
        src.format = *fmt;
        void* dst = alloc_bytes(w, elems * sizeof(__nv_bfloat16));
        loader.after_upload(
            [src, dst, stream]() { kernels::dense::dequant_rows(src, dst, stream); });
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
        cuda::DeviceBuffer& raw = loader.scratch(ti.bytes);
        loader.copy_tensor(raw.data(), ti);
        std::byte* dst = static_cast<std::byte*>(alloc_bytes(w, elems + n_blk * sizeof(uint16_t)));
        loader.after_upload([raw_ptr = raw.data(), n_blk, dst, elems, stream]() {
            kernels::dense::split_q8_0(raw_ptr, n_blk, dst, dst + elems, stream);
        });
        return weights::Dense{.data = dst,
                              .scales = dst + elems,
                              .rows = rows,
                              .cols = cols,
                              .format = weights::DenseFormat::q8_0};
    }
    void* dst = alloc_bytes(w, ti.bytes);
    loader.copy_tensor(dst, ti);
    weights::Dense dense{.data = dst, .rows = rows, .cols = cols, .format = *fmt};
    if (*fmt == weights::DenseFormat::iq4_xs && (cols % 256) == 0 && rows >= 64) {
        float* row_scales = static_cast<float*>(
            alloc_bytes(w, static_cast<std::size_t>(rows) * sizeof(float)));
        dense.int8_row_scales = row_scales;
        loader.after_upload([dense, row_scales, stream]() {
            kernels::dense::precompute_iq4_xs_row_scales(dense, row_scales, stream);
        });
    }
    return dense;
}

weights::Dense load_dense_lora(checkpoint::Bundle& bundle, Weights& w, WeightLoader& loader,
                               std::string_view name, int rows, int cols, bool force_bf16) {
    Stream stream = loader.stream();
    SEPPIA_CHECK(rows > 0 && cols > 0, "qwen38: invalid dense dims for " + std::string(name));
    const checkpoint::TensorInfo& ti = bundle.require(name);
    const std::size_t elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    const bool float_base = weights::is_float_storage(ti.storage);
    void* wbf = nullptr;
    if (float_base) {
        wbf = alloc_bytes(w, elems * sizeof(__nv_bfloat16));
        if (ti.storage == weights::Storage::bf16) {
            SEPPIA_CHECK(ti.bytes == elems * sizeof(__nv_bfloat16),
                         "qwen38: bf16 LoRA base size mismatch for " + std::string(name));
            loader.copy_tensor(wbf, ti);
        } else {
            const std::vector<float> vals = bundle.read_f32(name);
            SEPPIA_CHECK(vals.size() == elems,
                         "qwen38: float LoRA base numel mismatch for " + std::string(name));
            std::vector<__nv_bfloat16> bf(elems);
            for (std::size_t i = 0; i < elems; ++i) bf[i] = __float2bfloat16_rn(vals[i]);
            loader.copy_host(wbf, bf.data(), elems * sizeof(__nv_bfloat16));
        }
    }

    std::optional<weights::DenseFormat> src_fmt;
    void* raw_src = nullptr;
    void* split_qs = nullptr;
    void* split_ds = nullptr;
    std::vector<lora::Factors> factors = loader.read_lora_factors(name);
    SEPPIA_CHECK(!factors.empty(), "qwen38: empty LoRA factors for " + std::string(name));
    std::size_t fold_scratch_bytes = 0;
    void* fold_scratch = loader.lora_fold_scratch(&fold_scratch_bytes);
    void* out_qs = nullptr;
    void* out_ds = nullptr;
    void* out_raw = nullptr;
    std::size_t n_blk = 0;

    if (float_base) {
        // Fold directly into the persistent bf16 weight buffer.
    } else {
        src_fmt = model::storage_to_dense(ti.storage);
        SEPPIA_CHECK(src_fmt.has_value(),
                     "qwen38: unsupported LoRA base format for " + std::string(name));
        SEPPIA_CHECK((cols % 32) == 0,
                     "qwen38: quantized LoRA base cols not aligned for " + std::string(name));
        n_blk = elems / 32;
        cuda::DeviceBuffer& raw = loader.scratch(ti.bytes);
        raw_src = raw.data();
        loader.copy_tensor(raw_src, ti);
        if (*src_fmt == weights::DenseFormat::q8_0) {
            SEPPIA_CHECK(ti.bytes == n_blk * 34,
                         "qwen38: q8_0 LoRA base size mismatch for " + std::string(name));
            split_qs = loader.scratch(elems).data();
            split_ds = loader.scratch(n_blk * sizeof(uint16_t)).data();
        }
        if (force_bf16) {
            wbf = alloc_bytes(w, elems * sizeof(__nv_bfloat16));
        } else {
            wbf = loader.scratch(elems * sizeof(__nv_bfloat16)).data();
            out_qs = alloc_bytes(w, elems);
            out_ds = alloc_bytes(w, n_blk * sizeof(uint16_t));
            out_raw = loader.scratch(n_blk * 34).data();
        }
    }

    loader.note_lora_applied(name);
    const weights::DenseFormat src_fmt_v = src_fmt.value_or(weights::DenseFormat::bf16);
    loader.after_upload([wbf, rows, cols, elems, float_base, force_bf16, src_fmt_v, raw_src,
                          split_qs, split_ds, out_qs, out_ds, out_raw, n_blk, stream, fold_scratch,
                          fold_scratch_bytes, factors = std::move(factors)]() {
        if (!float_base) {
            weights::Dense src{};
            if (src_fmt_v == weights::DenseFormat::q8_0) {
                kernels::dense::split_q8_0(raw_src, n_blk, split_qs, split_ds, stream);
                src = weights::Dense{split_qs, split_ds, nullptr, nullptr, rows, cols, 0,
                                     weights::DenseFormat::q8_0};
            } else {
                src = weights::Dense{raw_src, nullptr, nullptr, nullptr, rows, cols, 0, src_fmt_v};
            }
            kernels::dense::dequant_rows(src, wbf, stream);
        }
        lora::fold_bf16(wbf, rows, cols, factors, stream, fold_scratch, fold_scratch_bytes);
        if (!float_base && !force_bf16) {
            kernels::dense::pack_bf16_to_q8_0(wbf, rows, cols, out_raw, stream);
            kernels::dense::split_q8_0(out_raw, n_blk, out_qs, out_ds, stream);
        }
    });

    if (float_base || force_bf16) {
        loader.add_lora_bytes(elems * sizeof(__nv_bfloat16));
        return weights::Dense{.data = wbf,
                              .rows = rows,
                              .cols = cols,
                              .format = weights::DenseFormat::bf16};
    }
    loader.add_lora_bytes(elems + n_blk * sizeof(uint16_t));
    return weights::Dense{.data = out_qs,
                          .scales = out_ds,
                          .rows = rows,
                          .cols = cols,
                          .format = weights::DenseFormat::q8_0};
}

weights::Dense load_dense(checkpoint::Bundle& bundle, Weights& w, WeightLoader& loader,
                          std::string_view name, int rows, int cols, Stream stream,
                          bool to_bf16 = false, bool allow_s8tc = true) {
    (void)stream;
    if (loader.has_lora(name)) {
        return load_dense_lora(bundle, w, loader, name, rows, cols, to_bf16);
    }
    Stream actual = loader.stream();
    static const bool row_major_env = std::getenv("QWEN38_ROW_MAJOR") != nullptr;
    static const bool s8tc_env = std::getenv("QWEN38_S8TC") != nullptr;
    // Default to raw row-major weights: on the IQ4_XS/IQ3_S target the s8tc tile expansion
    // (+~4 GiB) leaves no room for context/drafter, while row-major keeps ~3.6 GiB free and
    // still runs prefill at ~100 tok/s. Set QWEN38_S8TC=1 to opt back into s8tc tiles.
    const bool keep_row_major = !s8tc_env || row_major_env ||
                                name.find(".ffn_down.weight") != std::string_view::npos ||
                                name == "output.weight";
    if (to_bf16 || !allow_s8tc || row_major_env || keep_row_major)
        return load_dense_impl(bundle, w, loader, name, rows, cols, to_bf16);
    const checkpoint::TensorInfo& ti = bundle.require(name);
    if (ti.storage == weights::Storage::bf16 || ti.storage == weights::Storage::f16 ||
        ti.storage == weights::Storage::f32) {
        return load_dense_impl(bundle, w, loader, name, rows, cols, to_bf16);
    }
    const std::optional<weights::DenseFormat> fmt = model::storage_to_dense(ti.storage);
    SEPPIA_CHECK(fmt.has_value(), "qwen38: unsupported dense storage for " + std::string(name));
    if (*fmt == weights::DenseFormat::q8_0)
        return load_dense_impl(bundle, w, loader, name, rows, cols, false);
    const std::size_t s8_bytes =
        kernels::dense::s8tc_matrix_bytes(*fmt, rows, cols);
    static const bool load_trace = std::getenv("QWEN38_LOAD_TRACE") != nullptr;
    if (load_trace) {
        log::info("qwen38 load: " + std::string(name) + " fmt=" + std::string(weights::name_of(*fmt)) +
                  " " + std::to_string(rows) + "x" + std::to_string(cols) + " raw=" +
                  std::to_string(ti.bytes >> 10) + "KiB s8=" + std::to_string(s8_bytes >> 10) + "KiB");
    }
    if (s8_bytes == 0) return load_dense_impl(bundle, w, loader, name, rows, cols, false);
    const std::optional<std::size_t> expect = weights::storage_bytes(ti.storage, cols, rows);
    SEPPIA_CHECK(expect.has_value() && *expect == ti.bytes,
                 "qwen38: quantized tensor size mismatch for " + std::string(name));
    cuda::DeviceBuffer& raw = loader.scratch(ti.bytes);
    loader.copy_tensor(raw.data(), ti);
    void* dst = alloc_bytes(w, s8_bytes);
    const weights::DenseFormat fmt_value = *fmt;
    loader.after_upload([raw_ptr = raw.data(), fmt_value, rows, cols, dst, actual]() {
        kernels::dense::repack_to_s8tc(raw_ptr, fmt_value, rows, cols, dst, actual);
    });
    float* row_scales = static_cast<float*>(
        alloc_bytes(w, static_cast<std::size_t>(rows) * sizeof(float)));
    weights::Dense dense{.data = dst,
                         .rows = rows,
                         .cols = cols,
                         .format = *fmt,
                         .layout = weights::DenseLayout::s8tc_16x32,
                         .int8_row_scales = row_scales};
    loader.after_upload([dense, row_scales, actual]() {
        kernels::dense::s8tc_precompute_int8_row_scales(dense, row_scales, actual);
    });
    return dense;
}

const float* load_f32(checkpoint::Bundle& bundle, Weights& w, WeightLoader& loader,
                      std::string_view name, std::size_t expect, bool add_one_if_hf,
                      Stream stream) {
    (void)stream;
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
    loader.copy_host(dst, vals.data(), expect * sizeof(float));
    return static_cast<const float*>(dst);
}

bool try_load_embed_host(checkpoint::Bundle& bundle, Weights& w, std::string_view name,
                         int rows, int cols) {
    const checkpoint::TensorInfo& ti = bundle.require(name);
    const std::size_t elems = static_cast<std::size_t>(rows) * static_cast<std::size_t>(cols);
    weights::DenseFormat fmt = weights::DenseFormat::bf16;
    std::size_t host_bytes = elems * sizeof(__nv_bfloat16);
    if (ti.storage == weights::Storage::bf16) {
        SEPPIA_CHECK(ti.bytes == host_bytes, "qwen38: bf16 embed size mismatch");
    } else if (ti.storage == weights::Storage::f16 || ti.storage == weights::Storage::f32) {
        return false;  // conversion to bf16 goes through the VRAM load path
    } else {
        const std::optional<weights::DenseFormat> fmt_opt = model::storage_to_dense(ti.storage);
        if (!fmt_opt.has_value()) return false;
        const std::optional<std::size_t> expect = weights::storage_bytes(ti.storage, cols, rows);
        SEPPIA_CHECK(expect.has_value() && *expect == ti.bytes,
                     "qwen38: quantized embed size mismatch");
        fmt = *fmt_opt;
        host_bytes = ti.bytes;
    }
    const std::size_t headroom = os::host_pin_headroom_bytes();
    if (!os::has_ram_headroom(host_bytes, headroom)) {
        perf::state().note("embed_host_fallback",
                           "qwen38 load: embedding stays in VRAM (host RAM headroom)");
        return false;
    }
    std::optional<cuda::MappedHost> mapped = cuda::try_map(host_bytes, headroom);
    if (!mapped.has_value()) {
        perf::state().note("embed_host_fallback",
                           "qwen38 load: embedding stays in VRAM (UVA mapping unavailable)");
        return false;
    }
    bundle.read_bytes(name, mapped->data(), host_bytes);
    w.embed = weights::Dense{.data = mapped->device_ptr(),
                             .rows = rows,
                             .cols = cols,
                             .format = fmt};
    w.embed_mapped = std::move(*mapped);
    log::info("qwen38: token embedding mapped in host pinned memory: " +
              std::to_string(w.embed_mapped.bytes() >> 20) + " MiB, format=" +
              std::string(weights::name_of(fmt)));
    return true;
}

}  // namespace

std::unique_ptr<Weights> load_weights(const std::filesystem::path& model_path, const ModelConfig& cfg,
                                      Stream stream, std::span<const LoraAdapterSpec> loras,
                                      bool embed_host, bool load_mtp) {
    const std::filesystem::path file = resolve_model_file(model_path);
    checkpoint::Bundle bundle(file);
    SEPPIA_CHECK(bundle.container() == weights::Container::gguf,
                 "qwen38: only GGUF checkpoints are supported in this milestone");
    WeightLoader loader(stream);
    std::unique_ptr<lora::Stack> lora_stack;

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

    const std::string mtp_prefix = "blk." + std::to_string(layers) + ".";
    const bool has_mtp = bundle.contains(mtp_prefix + "nextn.eh_proj.weight");
    if (!loras.empty()) {
        SEPPIA_CHECK(!w->hadamard,
                     "qwen38: folded LoRA is not supported on Hadamard-transformed checkpoints");
        LoraAliasCtx alias_ctx{layers + (has_mtp ? 1 : 0)};
        const int full_iv = cfg.full_attn_interval > 0 ? cfg.full_attn_interval : k_full_interval;
        const std::vector<lora::Linear> linears =
            collect_qwen38_lora_linears(bundle, cfg, qg_dim, kv_dim, gdn_qkv_dim, gdn_val_dim,
                                        gdn_v_heads, layers, full_iv, has_mtp);
        std::vector<lora::File> lfiles;
        lfiles.reserve(loras.size());
        for (const LoraAdapterSpec& lora : loras) {
            lfiles.push_back(lora::File{lora.path, lora.strength, lora::Apply::fold});
        }
        lora::KeyPolicy policy{};
        policy.ctx = &alias_ctx;
        policy.alias = &resolve_qwen38_lora_alias;
        if (const gguf::File* gf = bundle.gguf(); gf != nullptr) {
            if (const auto arch = gf->kv_string("general.architecture")) {
                policy.expected_arch = std::string(*arch);
            }
        }
        lora_stack = std::make_unique<lora::Stack>(lora::open(lfiles, linears, std::move(policy)));
        loader.set_lora(lora_stack.get());
    }

    w->final_norm = load_f32(bundle, *w, loader, "output_norm.weight", static_cast<std::size_t>(hidden),
                             false, stream);
    bool host_embed = embed_host;
    if (host_embed && !loras.empty()) {
        log::info("qwen38: token embedding stays in VRAM (folded LoRA present)");
        host_embed = false;
    }
    if (!host_embed || !try_load_embed_host(bundle, *w, "token_embd.weight", vocab, hidden)) {
        w->embed = load_dense(bundle, *w, loader, "token_embd.weight", vocab, hidden, stream, false, false);
    }
    w->lm_head = load_dense(bundle, *w, loader, "output.weight", vocab, hidden, stream);
    loader.flush();

    w->layers.resize(static_cast<std::size_t>(layers));
    for (int il = 0; il < layers; ++il) {
        LayerWeights& lw = w->layers[static_cast<std::size_t>(il)];
        const std::string p = "blk." + std::to_string(il) + ".";
        lw.attn_norm = load_f32(bundle, *w, loader, p + "attn_norm.weight",
                                static_cast<std::size_t>(hidden), false, stream);
        lw.post_norm = load_f32(bundle, *w, loader, p + "post_attention_norm.weight",
                                static_cast<std::size_t>(hidden), false, stream);
        lw.full = is_full_attn(il, cfg.full_attn_interval > 0 ? cfg.full_attn_interval
                                                             : k_full_interval);
        if (lw.full) {
            lw.attn.q = load_dense(bundle, *w, loader, p + "attn_q.weight", qg_dim, hidden, stream);
            lw.attn.k = load_dense(bundle, *w, loader, p + "attn_k.weight", kv_dim, hidden, stream);
            lw.attn.v = load_dense(bundle, *w, loader, p + "attn_v.weight", kv_dim, hidden, stream);
            lw.attn.o = load_dense(bundle, *w, loader, p + "attn_output.weight", hidden, q_dim, stream);
            lw.attn.q_norm = load_f32(bundle, *w, loader, p + "attn_q_norm.weight",
                                      static_cast<std::size_t>(head_dim), false, stream);
            lw.attn.k_norm = load_f32(bundle, *w, loader, p + "attn_k_norm.weight",
                                      static_cast<std::size_t>(head_dim), false, stream);
        } else {
            lw.gdn.qkv = load_dense(bundle, *w, loader, p + "attn_qkv.weight", gdn_qkv_dim, hidden, stream);
            lw.gdn.z = load_dense(bundle, *w, loader, p + "attn_gate.weight", gdn_val_dim, hidden, stream);
            // Small alpha/beta projections: dequantize to bf16 so the generic GEMV path handles
            // rows=48 regardless of source quantization.
            lw.gdn.a = load_dense(bundle, *w, loader, p + "ssm_alpha.weight", gdn_v_heads, hidden, stream,
                                  true);
            lw.gdn.b = load_dense(bundle, *w, loader, p + "ssm_beta.weight", gdn_v_heads, hidden, stream,
                                  true);
            lw.gdn.out = load_dense(bundle, *w, loader, p + "ssm_out.weight", hidden, gdn_val_dim, stream);
            lw.gdn.conv_w = load_f32(
                bundle, *w, loader, p + "ssm_conv1d.weight",
                static_cast<std::size_t>(gdn_qkv_dim) * static_cast<std::size_t>(gdn_conv_k),
                false, stream);
            lw.gdn.a_log =
                load_f32(bundle, *w, loader, p + "ssm_a", static_cast<std::size_t>(gdn_v_heads), false,
                         stream);
            lw.gdn.dt_bias = load_f32(bundle, *w, loader, p + "ssm_dt.bias",
                                      static_cast<std::size_t>(gdn_v_heads), false, stream);
            lw.gdn.norm_w = load_f32(bundle, *w, loader, p + "ssm_norm.weight",
                                     static_cast<std::size_t>(gdn_head_dim), false, stream);
            lw.gdn.head_map = kernels::gdn::HeadMap::tiled;
            lw.gdn.a_is_neg_exp = true;
        }
        lw.mlp.gate = load_dense(bundle, *w, loader, p + "ffn_gate.weight", inter, hidden, stream);
        lw.mlp.up = load_dense(bundle, *w, loader, p + "ffn_up.weight", inter, hidden, stream);
        lw.mlp.down = load_dense(bundle, *w, loader, p + "ffn_down.weight", hidden, inter, stream);
        loader.flush();
    }

    // Optional embedded MTP block appended after the 64 decoder layers.
    if (has_mtp && load_mtp) {
        const std::string mp = "blk." + std::to_string(layers) + ".";
        if (bundle.contains(mp + "nextn.eh_proj.weight")) {
            MtpWeights& m = w->mtp;
            m.present = true;
            m.enorm = load_f32(bundle, *w, loader, mp + "nextn.enorm.weight",
                               static_cast<std::size_t>(hidden), false, stream);
            m.hnorm = load_f32(bundle, *w, loader, mp + "nextn.hnorm.weight",
                               static_cast<std::size_t>(hidden), false, stream);
            m.shared_head_norm = load_f32(bundle, *w, loader, mp + "nextn.shared_head_norm.weight",
                                          static_cast<std::size_t>(hidden), false, stream);
            m.eh_proj = load_dense(bundle, *w, loader, mp + "nextn.eh_proj.weight", hidden, 2 * hidden,
                                   stream, false, false);
            m.attn_norm = load_f32(bundle, *w, loader, mp + "attn_norm.weight",
                                   static_cast<std::size_t>(hidden), false, stream);
            m.post_norm = load_f32(bundle, *w, loader, mp + "post_attention_norm.weight",
                                   static_cast<std::size_t>(hidden), false, stream);
            m.attn.q = load_dense(bundle, *w, loader, mp + "attn_q.weight", qg_dim, hidden, stream,
                                  false, false);
            m.attn.k = load_dense(bundle, *w, loader, mp + "attn_k.weight", kv_dim, hidden, stream,
                                  false, false);
            m.attn.v = load_dense(bundle, *w, loader, mp + "attn_v.weight", kv_dim, hidden, stream,
                                  false, false);
            m.attn.o = load_dense(bundle, *w, loader, mp + "attn_output.weight", hidden, q_dim, stream,
                                  false, false);
            m.attn.q_norm = load_f32(bundle, *w, loader, mp + "attn_q_norm.weight",
                                     static_cast<std::size_t>(head_dim), false, stream);
            m.attn.k_norm = load_f32(bundle, *w, loader, mp + "attn_k_norm.weight",
                                     static_cast<std::size_t>(head_dim), false, stream);
            m.mlp.gate = load_dense(bundle, *w, loader, mp + "ffn_gate.weight", inter, hidden, stream,
                                    false, false);
            m.mlp.up = load_dense(bundle, *w, loader, mp + "ffn_up.weight", inter, hidden, stream,
                                  false, false);
            m.mlp.down = load_dense(bundle, *w, loader, mp + "ffn_down.weight", hidden, inter, stream,
                                    false, false);
            log::info("qwen38: native MTP weights loaded (blk." + std::to_string(layers) + ")");
            loader.flush();
        }
    } else if (has_mtp) {
        log::info("qwen38: native MTP block skipped (selected drafter does not use MTP)");
    }
    loader.flush();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (lora_stack) {
        lora::verify_all_applied(*lora_stack, lora::Apply::fold, loader.lora_applied_targets(),
                                 "qwen38");
        log::info("qwen38: folded LoRA applied to " + std::to_string(loader.lora_tensors()) +
                  " tensor(s), " + std::to_string(loader.lora_bytes() >> 20) + " MiB output");
    }
    log::info("qwen38: loaded " + std::to_string(layers) + " layers, " +
              std::to_string(w->total_bytes >> 20) + " MiB from " + os::path_utf8(file));
    return w;
}

}  // namespace seppia::models::qwen38
