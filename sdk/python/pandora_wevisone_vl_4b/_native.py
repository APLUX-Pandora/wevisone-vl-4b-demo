import ctypes as ct
from functools import lru_cache
from pathlib import Path

from pandora_runtime import load_library


class Image(ct.Structure):
    _fields_ = [
        ("data", ct.c_void_p),
        ("size", ct.c_size_t),
        ("row_stride", ct.c_size_t),
        ("width", ct.c_uint32),
        ("height", ct.c_uint32),
    ]


TextCallback = ct.CFUNCTYPE(ct.c_int, ct.c_char_p, ct.c_void_p)


class Request(ct.Structure):
    _fields_ = [
        ("task", ct.c_int),
        ("image", ct.POINTER(Image)),
        ("text", ct.c_char_p),
        ("max_new_tokens", ct.c_uint32),
    ]


class Box(ct.Structure):
    _fields_ = [(name, ct.c_double) for name in ("x_min", "y_min", "x_max", "y_max")]


class MaskPrompt(ct.Structure):
    _fields_ = [("box", Box), ("label", ct.c_char_p)]


class Metrics(ct.Structure):
    _fields_ = [
        ("vit_ms", ct.c_double),
        ("llm_ttft_ms", ct.c_double),
        ("llm_decode_ms", ct.c_double),
        ("llm_ms", ct.c_double),
        ("mask_ms", ct.c_double),
        ("prompt_tokens", ct.c_uint32),
        ("generated_tokens", ct.c_uint32),
        ("has_vision", ct.c_uint8),
        ("has_mask", ct.c_uint8),
    ]


@lru_cache(maxsize=1)
def library():
    load_library()
    lib = ct.CDLL(str(Path(__file__).resolve().parent / "_lib" / "libwevisone_vl.so"))
    handle = ct.c_void_p
    signatures = {
        "model_create": (ct.c_int, ct.c_char_p, handle, ct.POINTER(handle)),
        "model_infer": (ct.c_int, handle, ct.POINTER(Request), ct.POINTER(handle)),
        "model_generate_mask": (ct.c_int, handle, ct.POINTER(Request), ct.POINTER(MaskPrompt), ct.POINTER(handle)),
        "result_alpha": (handle, handle, ct.POINTER(ct.c_uint32), ct.POINTER(ct.c_uint32), ct.POINTER(Box)),
        "result_boxes": (ct.POINTER(Box), handle, ct.POINTER(ct.c_size_t)),
        "model_generate_stream": (ct.c_int, handle, ct.POINTER(Request), TextCallback, handle, ct.POINTER(handle)),
        "model_generate_cached": (
            ct.c_int, handle, ct.POINTER(Request), handle, TextCallback, handle,
            ct.POINTER(handle), ct.POINTER(handle),
        ),
        "cache_destroy": (None, handle),
        "model_destroy": (ct.c_int, handle),
        "last_error": (ct.c_char_p,),
        "result_text": (ct.c_char_p, handle),
        "result_cancelled": (ct.c_int, handle),
        "result_hit_token_limit": (ct.c_int, handle),
        "result_metrics": (ct.c_int, handle, ct.POINTER(Metrics)),
        "result_destroy": (None, handle),
    }
    for name, (result, *args) in signatures.items():
        symbol = getattr(lib, f"wevisone_{name}")
        symbol.restype = result
        symbol.argtypes = args
    return lib
