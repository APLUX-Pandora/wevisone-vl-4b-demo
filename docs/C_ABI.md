# C ABI

`sdk/include/wevisone_vl.h` · `sdk/lib/libwevisone_vl.so` · Image-conditioned generation and spatial results.

## Build and link

Install the bundled Runtime wheel as described in the [SDK installation](../sdk/README.md#install). From the Demo root, compile against the shipped header and library; the library carries its QNN runtime:

```bash
runtime_dir=$(python -c "import pathlib,pandora_runtime; print(pathlib.Path(pandora_runtime.__file__).parent)")
cc -std=c99 -I sdk/include your_app.c -L sdk/lib -L"$runtime_dir" -Wl,--no-as-needed -l:libpandora_runtime.so.5 -Wl,--as-needed -Wl,-rpath,"$runtime_dir" -lwevisone_vl -Wl,-rpath,'$ORIGIN/sdk/lib' -o your_app
```

## Lifecycle

```text
wevisone_model_create → wevisone_model_infer → read result → wevisone_result_destroy → wevisone_model_destroy
```

## Functions

| Function | Purpose | Returns |
| --- | --- | --- |
| `wevisone_model_create` | Load a local model package, optionally with a Runtime | Status and model handle |
| `wevisone_model_infer` | Submit UTF-8 text and an optional RGB image | Status and result handle |
| `wevisone_model_generate_mask` | Generate one object's opacity, optionally with a supplied normalized box and label | Status and result handle |
| `wevisone_model_generate_stream` | Generate text and deliver incremental UTF-8 bytes through a callback | Status and result handle |
| `wevisone_model_generate_cached` | Generate with optional conversation state and an optional text callback | Status, result handle and updated cache handle |
| `wevisone_cache_destroy` | Free a conversation cache | No return value |
| `wevisone_result_text` | Read the generated answer | Borrowed UTF-8 string |
| `wevisone_result_boxes` | Read detection boxes in original image pixels | Borrowed array and length |
| `wevisone_result_alpha` | Read row-major opacity in original-image pixels and optional normalized bounds | Borrowed byte array or null |
| `wevisone_result_hit_token_limit` | Check for output-budget termination | Boolean as a C int |
| `wevisone_result_cancelled` | Check for explicit callback cancellation | Boolean as a C int |
| `wevisone_result_metrics` | Read native model execution timings and token counts | Boolean as a C int |
| `wevisone_result_destroy` | Free a result | No return value |
| `wevisone_model_destroy` | Close and release the model | Status |
| `wevisone_last_error` | Read the last status details on the calling thread | Borrowed UTF-8 string |

## Error codes

| Code | Meaning | What the caller should do |
| --- | --- | --- |
| `WEVISONE_OK` | Request succeeded | Read the result. A confirmed no-target answer has zero boxes. |
| `WEVISONE_INVALID_INPUT` | Invalid input or budget | Correct the input and retry. |
| `WEVISONE_MODEL_ERROR` | Missing, incompatible or unauthorized model package | Check the package and device activation. |
| `WEVISONE_BACKEND_ERROR` | Runtime or inference failure | Read the error, close and reopen the model before retrying. |
| `WEVISONE_UNSUPPORTED` | Unsupported operation | Choose a supported operation. |
| `WEVISONE_OUTPUT_ERROR` | Malformed or incomplete spatial result | Check the description and generation budget. |
| `WEVISONE_INTERNAL_ERROR` | Unexpected SDK failure | Read the error details. |
| `WEVISONE_RESOURCE_ERROR` | Memory or device resource exhaustion | Free memory or close other NPU workloads before retrying. |

## Threads and ownership

The caller owns the image buffer, text and any supplied region until synchronized inference returns. Each result owns its text, box and opacity views until it is destroyed. Results can outlive the model. Calls on one model serialize. Stop submitting work and wait for all calls to finish before destroying the model. Keep handles in the process that opened the model.

The streaming callback runs on the Runtime worker and borrows delta bytes for the duration of that invocation. Return nonzero to stop generation and read the partial result. Model API calls from inside the callback would re-enter the worker and are unsupported.

Conversation caches belong to their original model instance. Keep the borrowed cache alive through generation and use a separate output variable for the updated cache. The caller owns and releases each returned cache. Cancellation and failures leave the previous cache usable.

## Example

A complete program is in [examples/c/detect.c](../examples/c/detect.c).
