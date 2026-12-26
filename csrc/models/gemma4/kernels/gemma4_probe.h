#pragma once

#include <cstddef>
#include <string>
#include <vector>

namespace gemma4 {
struct ProbeResult {
    std::string device_name;
    std::size_t total_vram_mib;
    int wavefront_size;
    int max_threads_per_block;
    bool sync_debug;
    std::vector<float> output;
    float max_abs_err;
};
ProbeResult check_hardware_probe(std::size_t n, int block_dim);
} // namespace gemma4
