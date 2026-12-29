from . import _core as _core
from . import base_config, cache, distributed, llm
from .llm import (
    LLM,
    AsyncLLMEngine,
    RequestOutput,
    SamplingParams,
    TokenOutput,
)

__all__ = [
    "distributed",
    "cache",
    "llm",
    "base_config",
    # LLM classes
    "LLM",
    "AsyncLLMEngine",
    "SamplingParams",
    "RequestOutput",
    "TokenOutput",
]


# The probe is available when the extension was built with MACA or HPCC.
import _infinilm as _native

if hasattr(_native, "gemma4_check_hardware_probe"):
    gemma4_check_hardware_probe = _native.gemma4_check_hardware_probe
    __all__.append("gemma4_check_hardware_probe")

# Dedicated native-family router; existing LLM/InferEngine entry points are preserved.
from .models import load_model
__all__.append("load_model")
