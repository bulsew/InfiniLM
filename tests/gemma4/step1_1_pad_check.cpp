#include "execution/tensor_expressions.hpp"
#include "runtime/runtime.hpp"
#include <base/clover_block_conv1d.h>
#include <base/matmul_weight_nz.h>

#include <iostream>
#include <stdexcept>
#include <vector>

int main() {
    using namespace infinilm::runtime;
    for (auto type : {Device::Type::kCpu, Device::Type::kMetax}) {
        if (!infini::ops::CloverBlockConv1d::active_implementation_indices(type).empty()
            || !infini::ops::MatmulWeightNz::active_implementation_indices(type).empty()) {
            throw std::runtime_error("unavailable operator was reported as supported");
        }
        bool rejected = false;
        try { (void)infini::ops::MatmulWeightNz::DefaultConfig(type); }
        catch (const std::exception &) { rejected = true; }
        if (!rejected) { throw std::runtime_error("unavailable NZ operator was accepted"); }
        auto runtime = Runtime::create(Device{type, 0});
        auto input = Tensor::empty(*runtime, {2, 2}, DataType::kFloat32);
        const std::vector<float> values{1, 2, 3, 4};
        runtime->memcpyH2D(input->data(), values.data(), values.size() * sizeof(float), false);
        auto output = infinilm::execution::pad_constant_alloc(*runtime, input, {1, 1, 1, 0}, -2.0);
        std::vector<float> actual(output->numel());
        runtime->memcpyD2H(actual.data(), output->data(), actual.size() * sizeof(float));
        runtime->syncStream();
        const std::vector<float> expected{-2, -2, -2, -2, -2, 1, 2, -2, -2, 3, 4, -2};
        if (actual != expected) {
            throw std::runtime_error("constant Pad compatibility result mismatch");
        }
        std::cout << (type == Device::Type::kCpu ? "CPU" : "MetaX")
                  << " Pad shape=3x4 fill=-2 max_abs_err=0\n";
    }
}
