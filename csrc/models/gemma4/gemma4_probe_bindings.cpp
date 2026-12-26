#ifdef GEMMA4_WITH_METAX
#include "models/gemma4/kernels/gemma4_probe.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;

void bind_gemma4_probe(py::module_ &m) {
    m.def("gemma4_check_hardware_probe", [](std::size_t n, int block_dim) {
        gemma4::ProbeResult result;
        {
            py::gil_scoped_release release;
            result = gemma4::check_hardware_probe(n, block_dim);
        }
        py::dict probe;
        probe["device_name"] = result.device_name;
        probe["total_vram_mib"] = result.total_vram_mib;
        probe["wavefront_size"] = result.wavefront_size;
        probe["max_threads_per_block"] = result.max_threads_per_block;
        probe["sync_debug"] = result.sync_debug;
        probe["output"] = result.output;
        probe["max_abs_err"] = result.max_abs_err;
        probe["cxx11_abi"] = _GLIBCXX_USE_CXX11_ABI;
        return probe;
    }, py::arg("n") = 4097, py::arg("block_dim") = 256,
       "Run the Gemma4 BF16 hardware probe. block_dim=4096 tests launch errors.");
}

#endif
