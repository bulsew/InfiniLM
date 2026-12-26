"""Step 1.1 acceptance gates. The controller never imports a GPU library."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


def loaded_stack_paths():
    prefix = Path(os.environ["INFINI_ROOT"]).resolve() / "lib"
    produced = {p.resolve().name for p in prefix.glob("*.so*") if p.is_file()}
    required = {"libinfinirt.so", "libinfiniops.so", "libinfiniccl.so"}
    assert required <= produced, (required, produced)
    paths = set()
    for line in Path("/proc/self/maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) != 6 or not fields[5].startswith("/"):
            continue
        path = Path(fields[5])
        name = path.name
        related = name in produced or (
            name.startswith(("libinfinirt", "libinfiniops", "libinfiniccl"))
            and ".so" in name
        )
        if related:
            assert path.parent == prefix and path.resolve().parent == prefix, str(path)
            paths.add(str(path))
    loaded = {Path(p).name for p in paths}
    assert produced <= loaded, {"missing": sorted(produced - loaded), "loaded": sorted(paths)}
    return sorted(paths)


def child_probe():
    from infinilm import gemma4_check_hardware_probe

    probe_fn = gemma4_check_hardware_probe
    expected_sync = os.environ.get("GEMMA4_SYNC_DEBUG") == "1"
    cases = []
    for n in (1, 257, 4097):
        probe = probe_fn(n=n, block_dim=256)
        assert probe["wavefront_size"] == 64, probe["wavefront_size"]
        assert probe["total_vram_mib"] >= 64000, probe["total_vram_mib"]
        assert probe["cxx11_abi"] == 1
        assert probe["sync_debug"] is expected_sync
        expected = [(i % 17 - 8) * 0.5 + (i % 9 - 4) * 0.25 for i in range(n)]
        error = max(abs(a - b) for a, b in zip(probe["output"], expected, strict=True))
        assert probe["max_abs_err"] == error == 0.0, error
        cases.append({"n": n, "max_abs_err": error})
    started = time.monotonic()
    try:
        probe_fn(n=4097, block_dim=4096)
    except RuntimeError as error:
        message = str(error)
        assert "[Gemma4 Kernel Launch Error]" in message, message
        assert "gemma4_probe bf16_vector_add" in message
    else:
        raise AssertionError("block_dim=4096 did not raise a launch error")
    elapsed = time.monotonic() - started
    # The launch checker consumes the launch error. A new valid call must work.
    assert probe_fn(n=257, block_dim=64)["max_abs_err"] == 0.0
    # Confirm the header-only flag is cached after its first read.
    os.environ["GEMMA4_SYNC_DEBUG"] = "0" if expected_sync else "1"
    assert probe_fn(n=1)["sync_debug"] is expected_sync
    result = {
        "device_name": probe["device_name"],
        "total_vram_mib": probe["total_vram_mib"],
        "wavefront_size": probe["wavefront_size"],
        "max_threads_per_block": probe["max_threads_per_block"],
        "cxx11_abi": probe["cxx11_abi"],
        "sync_debug": expected_sync,
        "cases": cases,
        "launch_error": message,
        "launch_error_seconds": round(elapsed, 6),
        "stack_library_paths": loaded_stack_paths(),
    }
    print(json.dumps(result, ensure_ascii=False))


def smi_snapshot():
    result = subprocess.run(["mx-smi"], check=True, capture_output=True, text=True)
    match = re.search(r"(\d+)\s*/\s*(\d+)\s*MiB", result.stdout)
    assert match, result.stdout
    return int(match.group(1)), result.stdout


def controller():
    baseline, before = smi_snapshot()
    results = []
    for value in (None, "0", "1", "2"):
        env = os.environ.copy()
        env.pop("GEMMA4_SYNC_DEBUG", None)
        if value is not None:
            env["GEMMA4_SYNC_DEBUG"] = value
        child = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--child"],
            env=env, check=False, capture_output=True, text=True, timeout=120,
        )
        if child.returncode:
            raise RuntimeError(
                f"probe child failed ({child.returncode})\n{child.stdout}\n{child.stderr}"
            )
        # Native logging may precede the last JSON line.
        data = json.loads(child.stdout.strip().splitlines()[-1])
        data["GEMMA4_SYNC_DEBUG"] = value
        results.append(data)
        print(json.dumps(data, ensure_ascii=False), flush=True)
    deadline = time.monotonic() + 15
    while True:
        after_mib, after = smi_snapshot()
        delta = abs(after_mib - baseline)
        if delta <= 2 or time.monotonic() >= deadline:
            break
        time.sleep(0.5)
    output = {
        "baseline_mib": baseline,
        "after_exit_mib": after_mib,
        "delta_mib": delta,
        "gates": {
            "library_purity": "PASS",
            "hardware": "PASS",
            "bf16_and_launch_check": "PASS",
            "memory_cleanup": "PASS" if delta <= 2 else "FAIL",
        },
        "runs": results,
        "mx_smi_before": before,
        "mx_smi_after": after,
    }
    out = Path("build/gemma4-step1.1")
    out.mkdir(parents=True, exist_ok=True)
    (out / "acceptance.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(f"memory baseline={baseline} MiB after_exit={after_mib} MiB delta={delta} MiB", flush=True)
    print(after, end="", flush=True)
    assert delta <= 2, output
    print("STEP_1_1_ALL_GATES_PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    if args.child:
        child_probe()
    else:
        controller()
