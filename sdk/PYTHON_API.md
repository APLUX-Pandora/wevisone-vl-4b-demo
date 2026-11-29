# Python API

`pandora_wevisone_vl_4b` · Text and image-conditioned generation with native object detection and optional pixel output.

## Quick start

```python
from pandora_wevisone_vl_4b import LanguageModel

with LanguageModel.from_pretrained("models") as model:
    messages = [{"role": "user", "content": [
        {"type": "image", "image": "examples/assets/sample.png"},
        {"type": "text", "text": "Describe this image."},
    ]}]
    print(model.generate(messages).text)
```

## API overview

| Name | Signature | Returns | Purpose |
| --- | --- | --- | --- |
| `LanguageModel.from_pretrained` | `(model_dir, *, runtime=None)` | `LanguageModel` | Load a model folder |
| `DynamicCache` | `()` | `DynamicCache` | Own optional conversation state for one loaded model |
| `DynamicCache.close` | `()` | `None` | Release conversation state, safe to call twice |
| `detect` | `(image, description, *, max_new_tokens=None)` | `GenerationResult` | Run native object detection and return pixel boxes |
| `generate` | `(messages, *, max_new_tokens=None, do_sample=None, temperature=None, top_p=None, top_k=None, repetition_penalty=None, return_audio=False, past_key_values=None, return_mask=False, mask_box=None, mask_label=None)` | `GenerationResult` | Generate text and optionally a pixel result |
| `generate_stream` | Text generation parameters through `past_key_values` | `GenerationStream` | Iterate over generated text updates |
| `GenerationStream.result` | Property | `GenerationResult` | Read the final result |
| `GenerationStream.close` | `()` | `None` | Stop generation and release the request |
| `LanguageModel.close` | `()` | `None` | Release the model, safe to call twice |

## Parameters

### `from_pretrained`

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `model_dir` | Path-like | Required | Model folder with a target compatible with the device |
| `runtime` | `Runtime` or `None` | `None` | Omission uses the shared Runtime defaults |

### `detect`

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `image` | Path-like | Required | Local JPEG or PNG image |
| `description` | `str` | Required | Nonempty UTF-8 target description without reserved markers |
| `max_new_tokens` | `int` or `None` | `None` | Positive integer within the remaining context. Omission uses the model budget. |

### `generate` and `generate_stream`

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `messages` | List or tuple of mappings | Required | One user message containing text or a local JPEG or PNG item followed by text |
| `max_new_tokens` | `int` or `None` | `None` | Positive integer within the remaining context. Omission uses the model budget. |
| `do_sample` | `bool` or `None` | `None` | `False` or `None` use the fixed model settings |
| `temperature`, `top_p`, `top_k`, `repetition_penalty` | `None` | `None` | Explicit sampling overrides raise an error |
| `return_audio` | `bool` | `False` | `False` only. The output is text. |
| `past_key_values` | `DynamicCache` or `None` | `None` | Omission starts an independent request. An explicit cache is updated in place. |

### Pixel output with `generate`

| Parameter | Type | Default | Meaning |
| --- | --- | --- | --- |
| `return_mask` | `bool` | `False` | Request a single object's opacity on an image with a mask-capable model package. This call takes an independent image. |
| `mask_box` | Four `float` values or `None` | `None` | Optional normalized `[left, top, right, bottom]` values in [0, 1], with positive area. Omit the token budget when supplying a box. |
| `mask_label` | `str` or `None` | `None` | Target label required when supplying a box. |

## Results and cleanup

### `GenerationResult`

| Field | Type | Meaning |
| --- | --- | --- |
| `text` | `str` | Newly generated answer |
| `audio` | `None` | This model produces text |
| `finish_reason` | `str` | `stop` at natural completion, `length` at the token limit or `cancelled` after early close |
| `pixels` | `PixelResult` or `None` | Opacity when requested and a target is present. |
| `boxes` | `tuple[tuple[float, float, float, float], ...]` | Pixel boxes `[left, top, right, bottom]` from `detect`; empty otherwise or when no target matches |
| `metrics` | `GenerationMetrics` or `None` | Read-only pure on-device model execution timings and token counts |
| `is_complete` | `bool` | True when the finish reason is `stop` |

### `GenerationMetrics`

Read-only timings (in milliseconds) and token counts measured strictly around native on-device model execution (excluding host image decoding, preprocessing, tokenization, and postprocessing).

| Field | Type | Meaning |
| --- | --- | --- |
| `vit_ms` | `float` or `None` | Vision encoder QNN execution time (`None` for text-only requests) |
| `llm_ttft_ms` | `float` or `None` | Language model query start to first emitted token |
| `llm_decode_ms` | `float` or `None` | First emitted token to language model query end |
| `llm_ms` | `float` or `None` | Total language model execution time |
| `mask_ms` | `float` or `None` | Mask decoder QNN execution time (`None` when no mask is decoded) |
| `total_ms` | `float` | Sum of native model execution times (`vit_ms + llm_ms + mask_ms`) |
| `prompt_tokens` | `int` | Prompt tokens submitted to language model prefill |
| `generated_tokens` | `int` | Output tokens generated by the language model |
| `prefill_tps` | `float` or `None` | Prefill throughput (`prompt_tokens / (llm_ttft_ms / 1000)`) |
| `decode_tps` | `float` or `None` | Decode throughput (`(generated_tokens - 1) / (llm_decode_ms / 1000)`, `None` when fewer than 2 tokens are generated) |

### `PixelResult`

| Field | Type | Meaning |
| --- | --- | --- |
| `width`, `height` | `int` | Dimensions in original-image pixels |
| `alpha` | `bytes` | Row-major opacity, one byte per pixel from 0 to 255 |
| `normalized_box` | `tuple[float, float, float, float]` | Object bounds as left, top, right and bottom in [0, 1] |

### `GenerationUpdate`

| Field | Type | Meaning |
| --- | --- | --- |
| `text` | `str` | Accumulated answer |
| `delta` | `str` | Newly emitted text |
| `finish_reason` | `str` or `None` | `None` during generation, or the reason on the terminal update |
| `is_final` | `bool` | True on the terminal update |

### Errors

Every SDK exception inherits from `GenerationError` and carries an optional `code` attribute matching the C ABI status code when raised from native code. `ModelError`, `BackendError`, `OutputError`, `InternalError` and `ResourceError` subclass `InferenceError`.

| Exception | C ABI code | When | Recommended action |
| --- | --- | --- | --- |
| `InputError` | `WEVISONE_INVALID_INPUT` (1) | An image, message or token budget is invalid. | Correct the input and retry. |
| `ModelError` | `WEVISONE_MODEL_ERROR` (2) | Missing, incompatible or unauthorized model package. | Check the model folder and device activation. |
| `BackendError` | `WEVISONE_BACKEND_ERROR` (3) | Runtime or inference backend failure. | Close and reopen the model before retrying. |
| `UnsupportedFeatureError` | `WEVISONE_UNSUPPORTED` (4) | A message form or option is unavailable. | Choose a supported operation. |
| `OutputError` | `WEVISONE_OUTPUT_ERROR` (5) | Malformed or incomplete spatial result. | Adjust the description or generation budget. |
| `InternalError` | `WEVISONE_INTERNAL_ERROR` (6) | Unexpected native SDK failure. | Inspect the error details. |
| `ResourceError` | `WEVISONE_RESOURCE_ERROR` (7) | Memory or device resource exhaustion. | Free memory or close other NPU workloads before retrying. |
| `InferenceError` | — | Base class for native model/backend/output/internal/resource failures. | Catch specific subclasses above for targeted recovery. |
| `BusyError` | — | A generation stream owns the model, or its result is pending. | Finish or close the active stream first. |
| `ClosedError` | — | The model is closed or was created in another process. | Open a new model in the current process. |

### Lifecycle

Use context managers for the model and stream. Iteration uses one consumer and delivers one terminal update on completion. Early `stream.close()` stops generation and waits for the request to release its state. Closing the model also cancels and drains any active stream, and abandoned streams are cancelled and drained on garbage collection. Results are immutable and can outlive the model.

```python
with model.generate_stream(messages) as stream:
    for update in stream:
        print(update.delta, end="", flush=True)
    result = stream.result
```

## Advanced

A cache starts empty and belongs to the model instance that first updates it. Each call takes one new user message. A completed call, including one stopped at its token budget, updates the cache. Cancellation or failure leaves the previous cache usable. Close the cache when finished. It supports a context manager.

`LanguageModel.detect` calls the native `WEVISONE_DETECT` task and populates `GenerationResult.boxes` directly from `wevisone_result_boxes`, matching the C ABI. Referring localization, counting and point localization in [the spatial examples](../examples/README.md) are example-level prompt and post-processing workflows built on `LanguageModel.generate` and do not have dedicated C ABI tasks. See [Runtime](RUNTIME_API.md) for device and performance settings.
