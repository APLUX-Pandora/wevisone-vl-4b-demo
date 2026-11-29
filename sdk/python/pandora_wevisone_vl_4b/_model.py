import ctypes as ct
import math
import os
import threading
from codecs import getincrementaldecoder
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from queue import SimpleQueue
from weakref import finalize

from PIL import Image as PillowImage
from PIL import UnidentifiedImageError

from . import _native
from ._runtime import Runtime


class GenerationError(RuntimeError):
    def __init__(self, message="", *, code=None):
        super().__init__(message)
        self.code = code


class InputError(GenerationError, ValueError):
    pass


class UnsupportedFeatureError(GenerationError):
    pass


class BusyError(GenerationError):
    pass


class ClosedError(GenerationError):
    pass


class InferenceError(GenerationError):
    pass


class ModelError(InferenceError):
    pass


class BackendError(InferenceError):
    pass


class OutputError(InferenceError):
    pass


class InternalError(InferenceError):
    pass


class ResourceError(InferenceError):
    pass


_STATUS_ERRORS = {
    1: InputError,
    2: ModelError,
    3: BackendError,
    4: UnsupportedFeatureError,
    5: OutputError,
    6: InternalError,
    7: ResourceError,
}


def _free_cache(pid, destroy, handle):
    if pid == os.getpid() and handle:
        destroy(handle)


class DynamicCache:
    """Own the optional conversation state for one loaded model."""

    def __init__(self):
        self._pid = os.getpid()
        self._lock = threading.Lock()
        self._handle = ct.c_void_p()
        destroy = _native.library().wevisone_cache_destroy
        self._finalizer = finalize(self, _free_cache, self._pid, destroy, self._handle)

    @contextmanager
    def _borrow(self):
        if self._pid != os.getpid():
            raise ClosedError("Create a new conversation cache in this process")
        if not self._lock.acquire(blocking=False):
            raise BusyError("The conversation cache is in use")
        try:
            if not self._finalizer.alive:
                raise ClosedError("The conversation cache is closed")
            yield self._handle
        finally:
            self._lock.release()

    def close(self):
        if self._pid != os.getpid():
            raise ClosedError("Create a new conversation cache in this process")
        if not self._lock.acquire(blocking=False):
            raise BusyError("The conversation cache is in use")
        try:
            self._finalizer()
            self._handle.value = None
        finally:
            self._lock.release()

    def __enter__(self):
        with self._borrow():
            return self

    def __exit__(self, *_):
        self.close()


@dataclass(frozen=True)
class PixelResult:
    width: int
    height: int
    alpha: bytes
    normalized_box: tuple[float, float, float, float]


@dataclass(frozen=True)
class GenerationMetrics:
    vit_ms: float | None = None
    llm_ttft_ms: float | None = None
    llm_decode_ms: float | None = None
    llm_ms: float | None = None
    mask_ms: float | None = None
    total_ms: float = 0.0
    prompt_tokens: int = 0
    generated_tokens: int = 0
    prefill_tps: float | None = None
    decode_tps: float | None = None


@dataclass(frozen=True)
class GenerationResult:
    text: str
    audio: None
    finish_reason: str
    pixels: PixelResult | None = None
    boxes: tuple[tuple[float, float, float, float], ...] = ()
    metrics: GenerationMetrics | None = None

    @property
    def is_complete(self):
        return self.finish_reason == "stop"


@dataclass(frozen=True)
class GenerationUpdate:
    text: str
    delta: str
    finish_reason: str | None = None

    @property
    def is_final(self):
        return self.finish_reason is not None


def _text(value):
    if not isinstance(value, str) or not value.strip() or "\0" in value or "<|" in value:
        raise InputError("Expected nonempty text without reserved markers")
    try:
        return value.encode("utf-8")
    except UnicodeEncodeError as error:
        raise InputError("Expected valid UTF-8 text") from error


def _image(path):
    if not isinstance(path, (str, os.PathLike)):
        raise InputError("Expected a local JPEG or PNG path")
    try:
        with PillowImage.open(Path(path).expanduser(), formats=("JPEG", "PNG")) as image:
            width, height = image.size
            if width * height > 16_777_216 or max(width, height) > 16_384 or getattr(image, "n_frames", 1) != 1:
                raise InputError("Expected one image of at most 16,777,216 pixels")
            content = image.convert("RGB").tobytes()
    except (OSError, ValueError, UnidentifiedImageError, PillowImage.DecompressionBombError) as error:
        if isinstance(error, InputError):
            raise
        raise InputError("Cannot read the supplied JPEG or PNG image") from error
    return content, width, height


def _message(messages):
    if not isinstance(messages, (list, tuple)) or not messages:
        raise InputError("Expected one user message")
    if len(messages) != 1:
        raise UnsupportedFeatureError("Send one user turn per generation call")
    item = messages[0]
    if not isinstance(item, dict) or set(item) != {"role", "content"} or item["role"] != "user":
        raise InputError("Expected one message with role 'user' and content")
    content = item["content"]
    if isinstance(content, str):
        return _text(content), None
    if (
        isinstance(content, (tuple, list)) and len(content) == 2
        and all(isinstance(part, dict) for part in content)
        and set(content[0]) == {"type", "image"} and content[0]["type"] == "image"
        and set(content[1]) == {"type", "text"} and content[1]["type"] == "text"
    ):
        path = content[0]["image"]
        if not isinstance(path, (str, os.PathLike)):
            raise InputError("Expected a local JPEG or PNG path")
        return _text(content[1]["text"]), path
    raise UnsupportedFeatureError("Expected text or one image followed by instruction text")


def _max_new_tokens(value):
    if value is not None and (type(value) is not int or not 1 <= value <= 0xFFFFFFFF):
        raise InputError("max_new_tokens must be a positive integer")
    return value or 0


def _generation_request(
    messages, max_new_tokens, do_sample, temperature, top_p, top_k, repetition_penalty,
    return_audio, past_key_values,
):
    if do_sample is not None and type(do_sample) is not bool:
        raise InputError("do_sample must be a bool")
    if type(return_audio) is not bool:
        raise InputError("return_audio must be a bool")
    if do_sample or any(value is not None for value in (temperature, top_p, top_k, repetition_penalty)):
        raise UnsupportedFeatureError("The model uses fixed sampling settings")
    if return_audio:
        raise UnsupportedFeatureError("Audio output is unavailable")
    if past_key_values is not None and not isinstance(past_key_values, DynamicCache):
        raise InputError("past_key_values must be a DynamicCache or None")
    budget = _max_new_tokens(max_new_tokens)
    text, path = _message(messages)
    request = _native.Request(0, None, text, budget)
    if path is not None:
        rgb, width, height = _image(path)
        pixels = ct.cast(ct.c_char_p(rgb), ct.c_void_p)
        request.image = ct.pointer(_native.Image(pixels, len(rgb), width * 3, width, height))
        request._pixels = rgb
    return request


def _mask_region(box, label):
    if box is None:
        if label is not None:
            raise InputError("A mask label requires a box")
        return None
    if not isinstance(box, (tuple, list)) or len(box) != 4 or not all(
        type(value) in (int, float) and 0 <= value <= 1 and math.isfinite(value) for value in box
    ) or box[0] >= box[2] or box[1] >= box[3]:
        raise InputError("Expected four normalized xyxy box coordinates with positive area")
    if not isinstance(label, str) or "<" in label or ">" in label:
        raise InputError("Expected a mask label without markup")
    return _native.MaskPrompt(_native.Box(*box), _text(label))


class _StreamState:
    """Worker and lifecycle state detached from GenerationStream for GC cleanup."""

    def __init__(self, model, request, cache):
        self._model = model
        self._request = request
        self._cache = cache
        self._events = SimpleQueue()
        self._resume = threading.Event()
        self._cancel = threading.Event()
        self._abandoned = threading.Event()
        self._iteration = threading.Lock()
        self._thread = None
        self._closed = False
        self._result = None
        self._error = None
        self._text = ""

    def _produce(self):
        decoder = getincrementaldecoder("utf-8")()
        callback_error = None

        @_native.TextCallback
        def text_delta(raw, _):
            nonlocal callback_error
            try:
                self._resume.clear()
                if self._cancel.is_set():
                    return 1
                delta = decoder.decode(raw)
                if delta:
                    self._events.put(delta)
                    self._resume.wait()
                return int(self._cancel.is_set())
            # Exceptions cannot cross a ctypes callback.
            except BaseException as error:  # noqa: BLE001
                callback_error = error
                return 1

        try:
            result = self._model._infer_request(self._request, self._cache, text_delta)
            if callback_error is not None:
                raise InferenceError("Could not decode a streamed text update") from callback_error
        # Always wake the consumer when the worker exits.
        except BaseException as error:  # noqa: BLE001
            self._events.put(error)
        else:
            self._events.put(result)
        finally:
            self._request = None
            self._cache = None
            self._model._clear_stream(self)

    def _finish(self, event, *, suppress_error=False):
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join()
        self._closed = True
        self._request = None
        self._cache = None
        self._model._clear_stream(self)
        if isinstance(event, BaseException):
            self._error = event
            if not suppress_error:
                raise event
            return
        if event is not None and event.finish_reason == "cancelled":
            event = GenerationResult(self._text, None, "cancelled")
        self._result = event

    def step(self):
        self._model._check_process()
        if not self._iteration.acquire(blocking=False):
            raise BusyError("Stream iteration is already active")
        try:
            if self._closed or self._cancel.is_set():
                raise StopIteration
            if self._thread is None:
                worker = threading.Thread(target=self._produce, daemon=True)
                try:
                    worker.start()
                except RuntimeError as error:
                    self._finish(error)
                self._thread = worker
            else:
                self._resume.set()
            event = self._events.get()
            if isinstance(event, str):
                self._text += event
                return GenerationUpdate(self._text, event)
            self._finish(event)
            return GenerationUpdate(event.text, "", event.finish_reason)
        finally:
            self._iteration.release()

    def abandon(self):
        if os.getpid() != self._model._pid:
            return
        self._abandoned.set()
        self._cancel.set()
        self._resume.set()

    def close(self, *, suppress_error=False):
        if os.getpid() != self._model._pid:
            return
        self._cancel.set()
        self._resume.set()
        with self._iteration:
            if self._closed:
                return
            event = None
            if self._thread is not None:
                event = self._events.get()
                while isinstance(event, str):
                    event = self._events.get()
            self._finish(event, suppress_error=suppress_error)


class GenerationStream:
    """Iterate over text deltas. Close the stream before closing the model."""

    def __init__(self, model, request, cache):
        self._state = _StreamState(model, request, cache)
        self._finalizer = finalize(self, self._state.abandon)

    def __iter__(self):
        return self

    def __next__(self):
        return self._state.step()

    @property
    def result(self):
        if self._state._error is not None:
            raise InferenceError("Generation failed", code=getattr(self._state._error, "code", None)) from self._state._error
        if self._state._result is None:
            raise BusyError("Generation has no final result")
        return self._state._result

    def close(self):
        self._state._model._check_process()
        self._finalizer.detach()
        self._state.close(suppress_error=False)

    def __enter__(self):
        if self._state._closed:
            raise ClosedError("The stream is closed")
        return self

    def __exit__(self, *_):
        self.close()


class LanguageModel:
    def __init__(self, model_dir, *, runtime=None):
        self._pid = os.getpid()
        self._lock = threading.Lock()
        self._handle = ct.c_void_p()
        self._active_state = None
        self._lib = _native.library()
        self.runtime = runtime
        if runtime is not None and not isinstance(runtime, Runtime):
            raise InputError("Expected a Pandora Runtime")
        if not isinstance(model_dir, (str, os.PathLike)):
            raise InputError("Expected a local model folder")
        model_path = os.fsencode(Path(model_dir).expanduser())
        if b"\0" in model_path:
            raise InputError("Invalid model folder")
        borrow = runtime.borrow_handle() if runtime is not None else nullcontext(None)
        with borrow as handle:
            self._check(self._lib.wevisone_model_create(model_path, handle, ct.byref(self._handle)))

    @classmethod
    def from_pretrained(cls, model_dir, *, runtime=None):
        return cls(model_dir, runtime=runtime)

    def _clear_stream(self, state):
        with self._lock:
            if self._active_state is state:
                self._active_state = None

    def _reap_abandoned_stream(self):
        with self._lock:
            state = self._active_state
        if state is not None and state._abandoned.is_set():
            state.close(suppress_error=True)

    def _check(self, code):
        if not code:
            return
        message = self._lib.wevisone_last_error().decode("utf-8", errors="replace")
        exception = _STATUS_ERRORS.get(code, InferenceError)
        raise exception(message, code=code)

    def _check_process(self):
        if os.getpid() != self._pid:
            raise ClosedError("Open a new WeVisOne model in this process")

    def _check_ready(self):
        if not self._handle:
            raise ClosedError("The model is closed")
        if self._active_state is not None:
            raise BusyError("Close the active generation stream first")

    def _infer_request(self, request, cache, callback=None, *, return_mask=False, region=None):
        borrow = cache._borrow() if cache is not None else nullcontext(None)
        with borrow as past:
            result = ct.c_void_p()
            next_cache = ct.c_void_p()
            if past is not None:
                code = self._lib.wevisone_model_generate_cached(
                    self._handle, ct.byref(request), past, callback or _native.TextCallback(),
                    None, ct.byref(next_cache), ct.byref(result),
                )
            elif return_mask:
                code = self._lib.wevisone_model_generate_mask(
                    self._handle, ct.byref(request), ct.byref(region) if region is not None else None, ct.byref(result),
                )
            elif callback is None:
                code = self._lib.wevisone_model_infer(self._handle, ct.byref(request), ct.byref(result))
            else:
                code = self._lib.wevisone_model_generate_stream(
                    self._handle, ct.byref(request), callback, None, ct.byref(result),
                )
            self._check(code)
            try:
                answer = self._read_result(result)
                if next_cache:
                    self._lib.wevisone_cache_destroy(past)
                    past.value, next_cache.value = next_cache.value, None
                return answer
            finally:
                if next_cache:
                    self._lib.wevisone_cache_destroy(next_cache)
                self._lib.wevisone_result_destroy(result)

    def _read_result(self, result):
        raw = self._lib.wevisone_result_text(result)
        cancelled = self._lib.wevisone_result_cancelled(result)
        decoder = getincrementaldecoder("utf-8")()
        try:
            answer = decoder.decode(raw, final=not cancelled)
        except UnicodeError as error:
            raise OutputError("Invalid UTF-8 in generated text", code=5) from error
        raw_metrics = _native.Metrics()
        metrics = None
        if self._lib.wevisone_result_metrics(result, ct.byref(raw_metrics)):
            vit_ms = float(raw_metrics.vit_ms) if raw_metrics.has_vision else None
            llm_ttft_ms = float(raw_metrics.llm_ttft_ms)
            llm_decode_ms = float(raw_metrics.llm_decode_ms)
            llm_ms = float(raw_metrics.llm_ms)
            mask_ms = float(raw_metrics.mask_ms) if raw_metrics.has_mask else None
            total_ms = (vit_ms or 0.0) + llm_ms + (mask_ms or 0.0)
            prompt_tokens = int(raw_metrics.prompt_tokens)
            generated_tokens = int(raw_metrics.generated_tokens)
            prefill_tps = (
                prompt_tokens / (llm_ttft_ms / 1000.0)
                if prompt_tokens > 0 and llm_ttft_ms > 0
                else None
            )
            decode_tps = (
                (generated_tokens - 1) / (llm_decode_ms / 1000.0)
                if generated_tokens > 1 and llm_decode_ms > 0
                else None
            )
            metrics = GenerationMetrics(
                vit_ms=vit_ms,
                llm_ttft_ms=llm_ttft_ms,
                llm_decode_ms=llm_decode_ms,
                llm_ms=llm_ms,
                mask_ms=mask_ms,
                total_ms=total_ms,
                prompt_tokens=prompt_tokens,
                generated_tokens=generated_tokens,
                prefill_tps=prefill_tps,
                decode_tps=decode_tps,
            )
        if cancelled:
            return GenerationResult(answer, None, "cancelled", metrics=metrics)
        limited = self._lib.wevisone_result_hit_token_limit(result)
        width, height, box = ct.c_uint32(), ct.c_uint32(), _native.Box()
        alpha = self._lib.wevisone_result_alpha(result, ct.byref(width), ct.byref(height), ct.byref(box))
        pixels = None
        if alpha:
            data = ct.string_at(alpha, width.value * height.value)
            pixels = PixelResult(width.value, height.value, data, (box.x_min, box.y_min, box.x_max, box.y_max))
        box_count = ct.c_size_t()
        raw_boxes = self._lib.wevisone_result_boxes(result, ct.byref(box_count))
        boxes = tuple(
            (raw_boxes[i].x_min, raw_boxes[i].y_min, raw_boxes[i].x_max, raw_boxes[i].y_max)
            for i in range(box_count.value)
        ) if raw_boxes and box_count.value else ()
        return GenerationResult(answer, None, "length" if limited else "stop", pixels, boxes, metrics)

    def detect(self, image, description, *, max_new_tokens=None):
        self._check_process()
        self._reap_abandoned_stream()
        with self._lock:
            self._check_ready()
            budget = _max_new_tokens(max_new_tokens)
            text = _text(description)
            rgb, width, height = _image(image)
            pixels = ct.cast(ct.c_char_p(rgb), ct.c_void_p)
            request = _native.Request(
                1, ct.pointer(_native.Image(pixels, len(rgb), width * 3, width, height)), text, budget,
            )
            request._pixels = rgb
            return self._infer_request(request, None)

    def generate(
        self, messages, *, max_new_tokens=None, do_sample=None, temperature=None, top_p=None,
        top_k=None, repetition_penalty=None, return_audio=False, past_key_values=None,
        return_mask=False, mask_box=None, mask_label=None,
    ):
        self._check_process()
        self._reap_abandoned_stream()
        with self._lock:
            self._check_ready()
            request = _generation_request(
                messages, max_new_tokens, do_sample, temperature, top_p, top_k,
                repetition_penalty, return_audio, past_key_values,
            )
            if type(return_mask) is not bool:
                raise InputError("return_mask must be a bool")
            if return_mask and past_key_values is not None:
                raise UnsupportedFeatureError("Mask generation takes an independent image input")
            if return_mask and not request.image:
                raise InputError("Mask generation requires an image")
            if not return_mask and (mask_box is not None or mask_label is not None):
                raise InputError("A box and label require return_mask=True")
            if mask_box is not None and max_new_tokens is not None:
                raise InputError("A supplied box does not take a generation token budget")
            region = _mask_region(mask_box, mask_label)
            return self._infer_request(request, past_key_values, return_mask=return_mask, region=region)

    def generate_stream(
        self, messages, *, max_new_tokens=None, do_sample=None, temperature=None, top_p=None,
        top_k=None, repetition_penalty=None, return_audio=False, past_key_values=None,
    ):
        self._check_process()
        self._reap_abandoned_stream()
        with self._lock:
            self._check_ready()
            request = _generation_request(
                messages, max_new_tokens, do_sample, temperature, top_p, top_k,
                repetition_penalty, return_audio, past_key_values,
            )
            stream = GenerationStream(self, request, past_key_values)
            self._active_state = stream._state
            return stream

    def close(self):
        self._check_process()
        with self._lock:
            state = self._active_state
        if state is not None:
            state.close(suppress_error=True)
        with self._lock:
            if self._handle:
                handle, self._handle = self._handle, ct.c_void_p()
                self._check(self._lib.wevisone_model_destroy(handle))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
