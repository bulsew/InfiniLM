#ifdef GEMMA4_WITH_METAX
#include "gemma4_audio_encoder.hpp"
#include "kernels/gemma4_audio_kernels.h"
#include <algorithm>
#include <cmath>
#include <mcblas/mcblas.h>
#include <mcdnn/mcdnn.h>
namespace gemma4 {
namespace {
void check(mcblasStatus_t e, const char *c) {
    if (e) {
        throw std::runtime_error(std::string("[Gemma4Audio] BLAS ") + c + " status=" + std::to_string(int(e)));
    }
}
void dcheck(mcdnnStatus_t e, const char *c) {
    if (e) {
        throw std::runtime_error(std::string("[Gemma4Audio] DNN ") + c + " status=" + std::to_string(int(e)));
    }
}
struct ConvDescriptors {
    mcdnnHandle_t handle{};
    mcdnnTensorDescriptor_t input{}, output{};
    mcdnnFilterDescriptor_t filter{};
    mcdnnConvolutionDescriptor_t conv{};
    ConvDescriptors() {
        dcheck(mcdnnCreate(&handle), "create");
        dcheck(mcdnnCreateTensorDescriptor(&input), "input descriptor");
        dcheck(mcdnnCreateTensorDescriptor(&output), "output descriptor");
        dcheck(mcdnnCreateFilterDescriptor(&filter), "filter descriptor");
        dcheck(mcdnnCreateConvolutionDescriptor(&conv), "convolution descriptor");
    }
    ~ConvDescriptors() {
        if (conv) {
            mcdnnDestroyConvolutionDescriptor(conv);
        }
        if (filter) {
            mcdnnDestroyFilterDescriptor(filter);
        }
        if (output) {
            mcdnnDestroyTensorDescriptor(output);
        }
        if (input) {
            mcdnnDestroyTensorDescriptor(input);
        }
        if (handle) {
            mcdnnDestroy(handle);
        }
    }
};
} // namespace
Gemma4AudioEncoder::Gemma4AudioEncoder(const std::string &p) : config_(Gemma4Config::from_json(p)), pool_(make_memory_pool()), weights(config_, false, true) {
    const auto &a = *config_.audio;
    int H = a.hidden_size;
    std::vector<float> inv(H / 2);
    float inc = std::log(10000.) / std::max(H / 2 - 1, 1);
    for (int i = 0; i < H / 2; ++i) {
        inv[i] = bf16_to_f32(f32_to_bf16(std::exp(float(i) * -inc)));
    }
    frequencies_ = std::make_shared<DeviceBuffer>(inv.size() * sizeof(float));
    runtime_check(gemma4MemcpyAsync(frequencies_->data, inv.data(), frequencies_->bytes, gemma4MemcpyHostToDevice, nullptr), "audio frequency initialization");
    runtime_check(gemma4StreamSynchronize(nullptr), "audio initialize");
}
Gemma4AudioEncoder::~Gemma4AudioEncoder() {
    gemma4StreamSynchronize(nullptr);
    if (blas_) {
        mcblasDestroy(static_cast<mcblasHandle_t>(blas_));
    }
}
void Gemma4AudioEncoder::linear(const gemma4_bf16 *x, gemma4_bf16 *y, gemma4_bf16 *scratch, const std::string &name, int T, int I, int O, bool clipped, gemma4Stream_t s, const gemma4_bf16 *bias) {
    if (clipped) {
        auto z = scratch + size_t(T) * O * 2;
        clamp_0d_bf16(x, weights.get(name + ".input_min"), weights.get(name + ".input_max"), z, size_t(T) * I, s);
        x = z;
    }
    runtime_check(gemma4StreamSynchronize(s), "audio linear dependency");
    const float one = 1, zero = 0;
    const bool wrapped = name.find("layers.") != std::string::npos && name.find("relative_k_proj") == std::string::npos && name.find("depthwise") == std::string::npos;
    const bool column_input = name.find("lconv1d.linear_end") != std::string::npos;
    if (column_input) {
        audio_transpose_rows(x, scratch, T, I, s);
        x = scratch;
        runtime_check(gemma4StreamSynchronize(s), "audio column-major input dependency");
    }
    check(mcblasGemmEx(static_cast<mcblasHandle_t>(blas_), MCBLAS_OP_T, column_input ? MCBLAS_OP_T : MCBLAS_OP_N, O, T, I, &one,
                       weights.get(name + (wrapped ? ".linear.weight" : ".weight")), MACA_R_16BF, I, x, MACA_R_16BF, column_input ? T : I, &zero, bias ? static_cast<void *>(scratch) : static_cast<void *>(y), bias ? MACA_R_32F : MACA_R_16BF, O, MCBLAS_COMPUTE_32F, MCBLAS_GEMM_DEFAULT),
          "FP32 accumulation audio linear");
    if (bias) {
        audio_cast(reinterpret_cast<const float *>(scratch), bias, y, size_t(T) * O, O, s);
    }
    if (clipped) {
        clamp_0d_bf16(y, weights.get(name + ".output_min"), weights.get(name + ".output_max"), y, size_t(T) * O, s);
    }
    runtime_check(gemma4StreamSynchronize(s), "audio linear complete");
}
void Gemma4AudioEncoder::encode(const float *features, gemma4_bf16 *out, int frames, int valid, gemma4Stream_t s, gemma4_bf16 *tower) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!config_.has_audio_tower) {
        throw std::invalid_argument("[Gemma4Audio] model has no audio tower");
    }
    if (!features || !out || frames < 1 || frames > 10000 || valid < 1 || valid > frames) {
        throw std::invalid_argument("[Gemma4Audio] invalid feature geometry");
    }
    weights.assert_all_resident_on_metax0();
    ++calls_;
    const auto &a = *config_.audio;
    int H = a.hidden_size, F = H * 4, D = H / a.num_attention_heads;
    if (!blas_) {
        mcblasHandle_t h;
        check(mcblasCreate(&h), "create");
        blas_ = h;
    }
    auto h = static_cast<mcblasHandle_t>(blas_);
    check(mcblasSetStream(h, s), "stream");
    check(mcblasSetPointerMode(h, MCBLAS_POINTER_MODE_HOST), "host FP32 scalars");
    auto alloc = [&](size_t n) { return std::make_shared<DeviceBuffer>(n, pool_); };
    // Keep the SDK-owned handle workspace: MACA 3.10.2.6 changes BF16
    // transpose GEMM accumulation order after mcblasSetWorkspace(). All
    // application activations and DNN workspaces use pool_; trim_memory()
    // destroys this handle and releases its internal resources as well.
    auto current = alloc(size_t(frames) * 128 * 2);
    audio_cast(features, nullptr, current->bf(), size_t(frames) * 128, 128, s);
    int T = frames, V = valid, C = 1, freq = 128;
    try {
        for (int i = 0; i < 2; ++i) {
            int OT = (T + 1) / 2, OF = (freq + 1) / 2, O = a.subsampling_conv_channels[i];
            auto packed = alloc(size_t(T) * freq * C * 2), convolved = alloc(size_t(OT) * OF * O * 2), next = alloc(convolved->bytes);
            auto n = "model.audio_tower.subsample_conv_projection.layer" + std::to_string(i) + ".";
            audio_layout(current->bf(), packed->bf(), T, freq, C, V, true, s);
            ConvDescriptors d;
            dcheck(mcdnnSetStream(d.handle, s), "stream");
            dcheck(mcdnnSetTensor4dDescriptor(d.input, MCDNN_TENSOR_NCHW, MCDNN_DATA_BFLOAT16, 1, C, T, freq), "input shape");
            dcheck(mcdnnSetTensor4dDescriptor(d.output, MCDNN_TENSOR_NCHW, MCDNN_DATA_BFLOAT16, 1, O, OT, OF), "output shape");
            dcheck(mcdnnSetFilter4dDescriptor(d.filter, MCDNN_DATA_BFLOAT16, MCDNN_TENSOR_NCHW, O, C, 3, 3), "filter shape");
            dcheck(mcdnnSetConvolution2dDescriptor(d.conv, 1, 1, 2, 2, 1, 1, MCDNN_CROSS_CORRELATION, MCDNN_DATA_FLOAT), "symmetric stride2 convolution");
            dcheck(mcdnnSetConvolutionMathType(d.conv, MCDNN_TENSOR_OP_MATH), "BF16 FP32 accumulation");
            int count = 0;
            mcdnnConvolutionFwdAlgoPerf_t perf[8]{};
            dcheck(mcdnnGetConvolutionForwardAlgorithm_v7(d.handle, d.input, d.filter, d.conv, d.output, 8, &count, perf), "algorithm selection");
            if (count < 1) {
                throw std::runtime_error("[Gemma4Audio] no convolution algorithm");
            }
            dcheck(perf[0].status, "selected algorithm");
            size_t bytes = 0;
            dcheck(mcdnnGetConvolutionForwardWorkspaceSize(d.handle, d.input, d.filter, d.conv, d.output, perf[0].algo, &bytes), "workspace size");
            auto workspace = alloc(bytes);
            const float one = 1, zero = 0;
            runtime_check(gemma4StreamSynchronize(s), "audio convolution input dependency");
            dcheck(mcdnnConvolutionForward(d.handle, &one, d.input, packed->data, d.filter, weights.get(n + "conv.weight"), d.conv, perf[0].algo, workspace->data, bytes, &zero, d.output, convolved->data), "forward");
            audio_layout(convolved->bf(), next->bf(), OT, OF, O, (V + 1) / 2, false, s);
            audio_layernorm_relu(next->bf(), weights.get(n + "norm.weight"), OT * OF, O, a.rms_norm_eps, s);
            current = next;
            T = OT;
            V = (V + 1) / 2;
            freq = OF;
            C = O;
        }
        int P = (a.attention_chunk_size + a.attention_context_left - 1) / 2 + 1, context = a.attention_chunk_size + a.attention_context_left - 1;
        auto x = alloc(size_t(T) * H * 2), norm = alloc(x->bytes), tmp = alloc(x->bytes), q = alloc(x->bytes), k = alloc(x->bytes), v = alloc(x->bytes), attn = alloc(x->bytes);
        auto ff = alloc(size_t(T) * F * 2), glu = alloc(size_t(T) * H * 4), scratch = alloc(size_t(std::max(T, P)) * std::max({F, a.output_proj_dims, config_.hidden_size}) * 6);
        auto positions = alloc(size_t(P) * H * 2), relative = alloc(positions->bytes);
        int chunk = a.attention_chunk_size, blocks = (T + chunk - 1) / chunk, heads = a.num_attention_heads;
        auto qp = alloc(size_t(heads) * blocks * chunk * D * 4), kp = alloc(size_t(heads) * blocks * context * D * 4), vp = alloc(kp->bytes), rp = alloc(size_t(heads) * P * D * 4);
        auto ac = alloc(size_t(heads) * blocks * chunk * context * 4), bd = alloc(size_t(heads) * blocks * chunk * P * 4), pv = alloc(qp->bytes);
        const float one = 1.f, zero = 0.f;
        float qs = std::pow(double(D), -.5) / std::log(2.), ks = std::log(1. + std::exp(1.)) / std::log(2.);
        linear(current->bf(), x->bf(), scratch->bf(), "model.audio_tower.subsample_conv_projection.input_proj_linear", T, freq * C, H, false, s);
        current.reset();
        audio_positions(positions->bf(), static_cast<const float *>(frequencies_->data), P, H, s);
        auto mask = [&](gemma4_bf16 *z, int width) { audio_pointwise(z, nullptr, z, T, width, 3, float(a.gradient_clipping), V, s); };
        auto rms = [&](const gemma4_bf16 *z, gemma4_bf16 *y, const std::string &name, int width) { rmsnorm_bf16(z, name.empty() ? nullptr : weights.get(name + ".weight"), y, T, width, a.rms_norm_eps, s, true); };
        auto ffn = [&](const std::string &n) {
            mask(x->bf(), H);
            rms(x->bf(), norm->bf(), n + "pre_layer_norm", H);
            linear(norm->bf(), ff->bf(), scratch->bf(), n + "ffw_layer_1", T, H, F, a.use_clipped_linears, s);
            audio_pointwise(ff->bf(), nullptr, ff->bf(), T, F, 0, 1, V, s);
            linear(ff->bf(), tmp->bf(), scratch->bf(), n + "ffw_layer_2", T, F, H, a.use_clipped_linears, s);
            mask(tmp->bf(), H);
            rms(tmp->bf(), tmp->bf(), n + "post_layer_norm", H);
            audio_pointwise(tmp->bf(), x->bf(), x->bf(), T, H, 2, float(a.residual_weight), V, s);
        };
        for (int layer = 0; layer < a.num_hidden_layers; ++layer) {
            auto n = "model.audio_tower.layers." + std::to_string(layer) + ".";
            ffn(n + "feed_forward1.");
            mask(x->bf(), H);
            rms(x->bf(), norm->bf(), n + "norm_pre_attn", H);
            linear(norm->bf(), q->bf(), scratch->bf(), n + "self_attn.q_proj", T, H, H, a.use_clipped_linears, s);
            linear(norm->bf(), k->bf(), scratch->bf(), n + "self_attn.k_proj", T, H, H, a.use_clipped_linears, s);
            linear(norm->bf(), v->bf(), scratch->bf(), n + "self_attn.v_proj", T, H, H, a.use_clipped_linears, s);
            linear(positions->bf(), relative->bf(), scratch->bf(), n + "self_attn.relative_k_proj", P, H, H, false, s);
            audio_pack_attention(q->bf(), k->bf(), v->bf(), relative->bf(), weights.get(n + "self_attn.per_dim_scale"), static_cast<float *>(qp->data), static_cast<float *>(kp->data), static_cast<float *>(vp->data), static_cast<float *>(rp->data), T, heads, D, chunk, a.attention_context_left, qs, ks, s);
            runtime_check(gemma4StreamSynchronize(s), "audio attention pack dependency");
            check(mcblasSgemmStridedBatched(h, MCBLAS_OP_N, MCBLAS_OP_N, context, chunk, D, &one, static_cast<const float *>(kp->data), context, int64_t(context) * D, static_cast<const float *>(qp->data), D, int64_t(chunk) * D, &zero, static_cast<float *>(ac->data), context, int64_t(chunk) * context, heads * blocks), "FP32 blocked QK");
            check(mcblasSgemmStridedBatched(h, MCBLAS_OP_T, MCBLAS_OP_N, P, blocks * chunk, D, &one, static_cast<const float *>(rp->data), D, int64_t(P) * D, static_cast<const float *>(qp->data), D, int64_t(blocks) * chunk * D, &zero, static_cast<float *>(bd->data), P, int64_t(blocks) * chunk * P, heads), "FP32 dynamic QR");
            audio_cap_scores(static_cast<float *>(ac->data), static_cast<float *>(bd->data), T, heads, chunk, a.attention_context_left, V, heads * blocks * chunk, a.attention_logit_cap, a.attention_invalid_logits_value, s);
            audio_normalize(static_cast<float *>(ac->data), heads * blocks * chunk, context, s);
            check(mcblasSgemmStridedBatched(h, MCBLAS_OP_N, MCBLAS_OP_N, D, chunk, context, &one, static_cast<const float *>(vp->data), D, int64_t(context) * D, static_cast<const float *>(ac->data), context, int64_t(chunk) * context, &zero, static_cast<float *>(pv->data), D, int64_t(chunk) * D, heads * blocks), "FP32 blocked PV");
            audio_unpack_attention(static_cast<float *>(pv->data), attn->bf(), T, heads, D, chunk, V, s);
            linear(attn->bf(), tmp->bf(), scratch->bf(), n + "self_attn.post", T, H, H, a.use_clipped_linears, s);
            mask(tmp->bf(), H);
            rms(tmp->bf(), tmp->bf(), n + "norm_post_attn", H);
            audio_pointwise(tmp->bf(), x->bf(), x->bf(), T, H, 2, 1, V, s);
            mask(x->bf(), H);
            rms(x->bf(), norm->bf(), n + "lconv1d.pre_layer_norm", H);
            linear(norm->bf(), glu->bf(), scratch->bf(), n + "lconv1d.linear_start", T, H, 2 * H, a.use_clipped_linears, s);
            audio_pointwise(glu->bf(), nullptr, tmp->bf(), T, H, 1, 1, V, s);
            mask(tmp->bf(), H);
            audio_depthwise(tmp->bf(), weights.get(n + "lconv1d.depthwise_conv1d.weight"), norm->bf(), T, H, a.conv_kernel_size, V, s);
            mask(norm->bf(), H);
            audio_conv_rmsnorm(norm->bf(), weights.get(n + "lconv1d.conv_norm.weight"), norm->bf(), T, H, a.rms_norm_eps, s);
            audio_pointwise(norm->bf(), nullptr, norm->bf(), T, H, 0, 1, V, s);
            linear(norm->bf(), tmp->bf(), scratch->bf(), n + "lconv1d.linear_end", T, H, H, a.use_clipped_linears, s);
            audio_pointwise(tmp->bf(), x->bf(), x->bf(), T, H, 2, 1, V, s);
            ffn(n + "feed_forward2.");
            mask(x->bf(), H);
            rms(x->bf(), x->bf(), n + "norm_out", H);
        }
        auto projected = alloc(size_t(T) * a.output_proj_dims * 2), pnorm = alloc(projected->bytes), final = alloc(size_t(T) * config_.hidden_size * 2);
        linear(x->bf(), projected->bf(), scratch->bf(), "model.audio_tower.output_proj", T, H, a.output_proj_dims, false, s, weights.get("model.audio_tower.output_proj.bias"));
        if (tower) {
            runtime_check(gemma4MemcpyAsync(tower, projected->data, size_t(V) * a.output_proj_dims * 2, gemma4MemcpyDeviceToDevice, s), "audio tower output");
        }
        rms(projected->bf(), pnorm->bf(), "", a.output_proj_dims);
        linear(pnorm->bf(), final->bf(), scratch->bf(), "model.embed_audio.embedding_projection", T, a.output_proj_dims, config_.hidden_size, false, s);
        runtime_check(gemma4MemcpyAsync(out, final->data, size_t(V) * config_.hidden_size * 2, gemma4MemcpyDeviceToDevice, s), "audio soft token output");
        runtime_check(gemma4StreamSynchronize(s), "audio encode complete");
    } catch (...) {
        gemma4StreamSynchronize(s);
        throw;
    }
}
size_t Gemma4AudioEncoder::encode_call_count(bool reset) {
    std::lock_guard<std::mutex> l(mutex_);
    auto n = calls_;
    if (reset) {
        calls_ = 0;
    }
    return n;
}
nlohmann::json Gemma4AudioEncoder::audit() const {
    std::lock_guard<std::mutex> l(mutex_);
    return {{"weights", weights.audit()}, {"pool", pool_stats_json(pool_->stats())}, {"encode_call_count", calls_}, {"score_dtype", "float32"}, {"compute_type", "MCBLAS_COMPUTE_32F"}, {"frequency_device_bytes", frequencies_->bytes}, {"blas_workspace_owner", "SDK handle; released by trim_memory"}};
}
nlohmann::json Gemma4AudioEncoder::trim_memory() {
    std::lock_guard<std::mutex> l(mutex_);
    runtime_check(gemma4StreamSynchronize(nullptr), "audio trim");
    if (blas_) {
        check(mcblasDestroy(static_cast<mcblasHandle_t>(blas_)), "destroy before trim");
        blas_ = nullptr;
    }
    pool_->trimMemory();
    return pool_stats_json(pool_->stats());
}
} // namespace gemma4
#endif
