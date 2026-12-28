#include "models/gemma4/gemma4_config.hpp"
#include <pybind11/pybind11.h>

namespace py = pybind11;
void bind_gemma4_config(py::module_ &m) {
    // Conversion only: parsing, validation and all geometry inference run in C++.
    m.def("gemma4_parse_config", [](const std::string &path) {
        std::string serialized;
        { py::gil_scoped_release release; serialized=gemma4::Gemma4Config::from_json(path).to_json().dump(); }
        return py::module_::import("json").attr("loads")(serialized);
    }, py::arg("config_json_path"));
    m.def("gemma4_parse_config_string", [](const std::string &text) {
        std::string serialized;
        { py::gil_scoped_release release; serialized=gemma4::Gemma4Config::from_json_string(text).to_json().dump(); }
        return py::module_::import("json").attr("loads")(serialized);
    }, py::arg("config_json"));
}
