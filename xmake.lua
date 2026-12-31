-- Explicit include inputs let a provisioned environment supply system or pip
-- installed pybind11 headers without re-downloading the pinned xrepo package.
-- Leaving PYBIND11_INCLUDE unset preserves the default managed-package path.
-- PYTHON_INCLUDE_DIR is consumed only in explicit-header mode and supplies the
-- matching interpreter headers.
local PYBIND11_INCLUDE = os.getenv("PYBIND11_INCLUDE")
local PYTHON_INCLUDE_DIR = os.getenv("PYTHON_INCLUDE_DIR")
if PYBIND11_INCLUDE and not os.isdir(PYBIND11_INCLUDE) then
    raise("PYBIND11_INCLUDE does not exist: " .. PYBIND11_INCLUDE)
end
if PYTHON_INCLUDE_DIR and not os.isdir(PYTHON_INCLUDE_DIR) then
    raise("PYTHON_INCLUDE_DIR does not exist: " .. PYTHON_INCLUDE_DIR)
end
if not PYBIND11_INCLUDE then
    add_requires("pybind11 3.0.4", {system = false})
end

-- Core owns SDK builds; LM consumes an explicitly installed prefix.
local INFINI_ROOT = os.getenv("INFINI_ROOT")
if not INFINI_ROOT or INFINI_ROOT == "" then
    raise("INFINI_ROOT is required. Build the pinned stack using third_party/InfiniCore/README.md, then set INFINI_ROOT to its installed prefix.")
end
local CUDA_ROOT = os.getenv("CUDA_HOME") or os.getenv("CUDA_PATH") or "/usr/local/cuda"
local NEUWARE_ROOT = os.getenv("NEUWARE_HOME") or "/usr/local/neuware"
local ASCEND_ROOT = os.getenv("ASCEND_HOME_PATH") or os.getenv("ASCEND_TOOLKIT_HOME") or os.getenv("ASCEND_HOME") or "/usr/local/Ascend/ascend-toolkit/latest"
local MUSA_ROOT =
    os.getenv("MUSA_ROOT")
    or os.getenv("MUSA_HOME")
    or os.getenv("MUSA_PATH")
    or "/usr/local/musa"
local TORCH_LIB = os.getenv("TORCH_LIB")
set_toolchains("gcc")

-- A build configured with `-m release` does not gain optimization unless the
-- project selects a mode rule or optimization explicitly. Keep symbols for
-- runtime diagnostics while optimizing every production target.
if is_mode("release") then
    set_optimize("fastest")
end

option("cxx11-abi")
    set_default(nil)
    set_showmenu(true)
    set_description("Set _GLIBCXX_USE_CXX11_ABI to match PyTorch and the installed Infini stack")
    set_values("0", "1")
option_end()

local cxx11_abi = os.getenv("INFINILM_CXX11_ABI")
if not cxx11_abi or cxx11_abi == "" then
    cxx11_abi = get_config("cxx11-abi")
    -- xmake stores command-line 0/1 option values as Lua booleans.
    if cxx11_abi == false then
        cxx11_abi = "0"
    elseif cxx11_abi == true then
        cxx11_abi = "1"
    end
end
if cxx11_abi and cxx11_abi ~= "" then
    if cxx11_abi ~= "0" and cxx11_abi ~= "1" then
        raise("INFINILM_CXX11_ABI must be 0 or 1")
    end
    add_defines("_GLIBCXX_USE_CXX11_ABI=" .. cxx11_abi)
end

-- MACA/HPCC device sources are compiled separately from the host C++ sources.
local gemma4_gpu_compiler
local gemma4_hpcc = false
for _, bindir in ipairs(path.splitenv(os.getenv("PATH") or "")) do
    local candidate = path.join(bindir, "mxcc")
    if os.isfile(candidate) then
        gemma4_gpu_compiler = candidate
        break
    end
end
if not gemma4_gpu_compiler and os.isfile("/opt/hpcc/bin/htcc") then
    gemma4_gpu_compiler = "/opt/hpcc/bin/htcc"
    gemma4_hpcc = true
end

if gemma4_gpu_compiler then
    local sdk = gemma4_hpcc and "/opt/hpcc" or (os.getenv("MACA_PATH") or "/opt/maca")
    add_includedirs(path.join(sdk, "include"))
end

rule("maca.kernel")
    set_extensions(".maca")
    on_load(function (target)
        if not gemma4_gpu_compiler then
            raise("maca.kernel requires mxcc or /opt/hpcc/bin/htcc")
        end
        target:add("defines", "GEMMA4_WITH_METAX")
        local sdk = gemma4_hpcc and "/opt/hpcc" or (os.getenv("MACA_PATH") or "/opt/maca")
        target:add("linkdirs", path.join(sdk, "lib"))
        target:add("links", gemma4_hpcc and "hcruntime" or "mcruntime", "mcblas", "mcdnn")
    end)
    on_build_file(function (target, sourcefile, opt)
        import("core.project.depend")
        import("utils.progress")
        local abi = cxx11_abi
        if abi ~= "1" then
            raise("Gemma4 MACA kernels require an explicit cxx11-abi=1 configuration")
        end
        local objectfile = target:objectfile(sourcefile)
        table.insert(target:objectfiles(), objectfile)
        local flags = {"-x", gemma4_hpcc and "hpcc" or "maca", "-O3", "-std=c++17", "-fPIC",
                       "-D_GLIBCXX_USE_CXX11_ABI=" .. abi, "-ffp-contract=off"}
        if gemma4_hpcc then
            table.insert(flags, "-DUSE_HPCC_MARS")
        end
        for _, dir in ipairs(target:get("includedirs") or {}) do
            table.insert(flags, "-I" .. dir)
        end
        table.join2(flags, {"-c", sourcefile, "-o", objectfile})
        depend.on_changed(function ()
            progress.show(opt.progress, "compiling.maca %s", sourcefile)
            os.mkdir(path.directory(objectfile))
            os.vrunv(gemma4_gpu_compiler, flags)
        end, {dependfile = target:dependfile(objectfile),
              files = {sourcefile, path.join(path.directory(sourcefile), "gemma4_maca_compat.h"),
                       path.join(path.directory(sourcefile), "gemma4_probe.h"),
                       path.join(path.directory(sourcefile), "gemma4_common_kernels.h"),
                       path.join(path.directory(sourcefile), "gemma4_dense_kernels.h"),
                       path.join(path.directory(sourcefile), "gemma4_cache_kernels.h"),
                       path.join(path.directory(sourcefile), "gemma4_attention_kernels.h"),
                       path.join(path.directory(sourcefile), "gemma4_vision_kernels.h"),
                       path.join(path.directory(sourcefile), "gemma4_multimodal_kernels.h"),
                       path.join(path.directory(sourcefile), "gemma4_audio_kernels.h")},
              values = {gemma4_gpu_compiler, flags},
              changed = target:is_rebuilt()})
    end)
rule_end()

-- Add spdlog from third_party directory
add_includedirs("third_party/spdlog/include")
add_includedirs("third_party/json/single_include/")
if os.isdir(CUDA_ROOT .. "/include") then
    add_includedirs(CUDA_ROOT .. "/include")
end
if os.isdir(NEUWARE_ROOT .. "/include") then
    add_includedirs(NEUWARE_ROOT .. "/include")
    add_linkdirs(NEUWARE_ROOT .. "/lib64")
end
if os.isdir(ASCEND_ROOT .. "/include") then
    add_includedirs(ASCEND_ROOT .. "/include")
    add_linkdirs(ASCEND_ROOT .. "/lib64")
end
if os.isdir(MUSA_ROOT .. "/include") then
    add_includedirs(MUSA_ROOT .. "/include")
    add_linkdirs(MUSA_ROOT .. "/lib", MUSA_ROOT .. "/lib64")
end

target("infinilm_runtime")
    set_default(false)
    set_kind("shared")
    set_languages("cxx17")
    add_defines("USE_INFINIRT_GRAPH")
    if not is_plat("windows") then
        add_cxflags("-fPIC")
    end

    add_includedirs("csrc", { public = true })
    add_includedirs(INFINI_ROOT .. "/include", { public = true })
    add_includedirs(INFINI_ROOT .. "/include/infiniccl", { public = true })

    add_linkdirs(INFINI_ROOT .. "/lib", INFINI_ROOT .. "/lib64", { public = true })
    if is_plat("linux") then
        add_rpathdirs("$ORIGIN")
        -- A shared-library link otherwise tolerates missing provider symbols
        -- and only fails later at native executable link or Python import.
        -- Shared targets consume shflags; ldflags only affect binary links.
        add_shflags("-Wl,--no-undefined", {force = true})
    elseif is_plat("macosx") then
        add_rpathdirs("@loader_path")
    end
    add_links("infiniops", "infiniccl", "infinirt", { public = true })
    if gemma4_gpu_compiler then
        local sdk = gemma4_hpcc and "/opt/hpcc" or (os.getenv("MACA_PATH") or "/opt/maca")
        add_linkdirs(path.join(sdk, "lib"), {public = true})
        add_links(gemma4_hpcc and "hcruntime" or "mcruntime", {public = true})
    end

    add_files("csrc/runtime/*.cc")
    add_files("csrc/runtime/tensor/*.cc")
    add_files("csrc/execution/trace/op_trace.cc")
    add_files("csrc/execution/graph/graph.cc")

    set_installdir("python/infinilm/_lib")
    on_install(function (target)
        os.mkdir(target:installdir())
        os.cp(target:targetfile(), target:installdir())
    end)
target_end()

target("_infinilm")
    if PYBIND11_INCLUDE then
        add_includedirs(PYBIND11_INCLUDE)
        if PYTHON_INCLUDE_DIR then
            add_includedirs(PYTHON_INCLUDE_DIR)
        end
    else
        add_packages("pybind11")
    end
    set_default(false)
    add_rules("python.module", {soabi = true})
    set_languages("cxx17")
    set_kind("shared")

    add_deps("infinilm_runtime")

    if gemma4_gpu_compiler then
        add_rules("maca.kernel")
        add_files("csrc/models/gemma4/kernels/*.maca")
    end

    if is_plat("linux") then
        add_rpathdirs("$ORIGIN/infinilm/_lib")
    elseif is_plat("macosx") then
        add_rpathdirs("@loader_path/infinilm/_lib")
    end

    add_includedirs("csrc")
    add_includedirs(INFINI_ROOT .. "/include")
    add_includedirs(INFINI_ROOT .. "/include/infiniccl")

    add_files("csrc/**.cpp|runtime/**.cpp")
    add_files("csrc/**.cc|runtime/**.cc|execution/graph/graph.cc|execution/trace/op_trace.cc")

    set_installdir("python")
    on_install(function (target)
        os.mkdir(target:installdir())
        os.cp(target:targetfile(), target:installdir())
    end)

target_end()

target("test_rank_barrier")
    set_default(false)
    set_kind("binary")
    set_languages("cxx17")
    add_includedirs("csrc/engine")
    add_files("test/native/rank_barrier_test.cpp")
    add_files("csrc/engine/rank_barrier.cpp")
    if is_plat("linux") then
        add_syslinks("pthread")
    end
target_end()

for _, name in ipairs({"operator_tuning", "tensor_empty_view"}) do
    target("test_" .. name)
        set_default(false)
        set_kind("binary")
        set_languages("cxx17")
        add_deps("infinilm_runtime")
        add_includedirs("csrc")
        add_files("test/native/" .. name .. "_test.cpp")
        if is_plat("linux") then
            add_syslinks("pthread")
        end
    target_end()
end

target("test_post_load_traversal")
    set_default(false)
    set_kind("binary")
    set_languages("cxx17")
    add_deps("infinilm_runtime")
    add_includedirs("csrc")
    add_files("test/native/post_load_traversal_test.cpp")
    add_files("csrc/weights/weights.cpp", "csrc/layers/embedding/embedding.cpp")
    add_files("csrc/layers/normalization/*.cpp")
    add_files("csrc/models/infinilm_model.cpp", "csrc/models/models_registry.cpp", "csrc/models/model_factory.cpp")
    add_files("csrc/models/minicpm4/minicpm4_for_causal_lm.cpp")
    add_files("csrc/cache/kv_cache.cpp")
    add_files("csrc/layers/linear/*.cpp", "csrc/layers/mlp/mlp.cpp")
    add_files("csrc/layers/attention/attention.cpp", "csrc/layers/attention/backends/*.cpp")
    add_files("csrc/layers/attention/kv_cache_quant_params.cpp")
    add_files("csrc/layers/rotary_embedding/*.cpp", "csrc/layers/quantization/kv_quant.cpp")
    add_files("csrc/config/model_config.cpp", "csrc/config/quant_config.cpp")
    add_files("csrc/layers/quantization/base_quantization.cpp", "csrc/layers/quantization/none_quantization.cpp")
    add_files("csrc/layers/quantization/awq.cpp", "csrc/layers/quantization/gptq.cpp")
    add_files("csrc/layers/quantization/w4_execution.cpp", "csrc/layers/quantization/w4_marlin_adapter.cpp")
    add_files("csrc/engine/distributed/communication_group.cpp",
              "csrc/engine/distributed/tcp_rendezvous.cpp",
              "csrc/engine/distributed/dist_config.cpp")
    if is_plat("linux") then
        add_syslinks("pthread")
    end
target_end()

target("test_parallel_topology")
    set_default(false)
    set_kind("binary")
    set_languages("cxx17")
    add_files("test/native/parallel_topology_test.cpp",
              "csrc/engine/distributed/dist_config.cpp")
target_end()

if gemma4_gpu_compiler then
    target("test_gemma4_pad")
        set_default(false)
        set_kind("binary")
        set_languages("cxx17")
        add_deps("infinilm_runtime")
        add_includedirs("csrc")
        add_files("tests/gemma4/step1_1_pad_check.cpp")
    target_end()
end
