#ifndef PANDORA_WEVISONE_VL_H
#define PANDORA_WEVISONE_VL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct wevisone_model wevisone_model;
typedef struct wevisone_result wevisone_result;
typedef struct wevisone_cache wevisone_cache;
typedef struct pandora_runtime pandora_runtime_t;

typedef enum wevisone_status {
    WEVISONE_OK = 0,
    WEVISONE_INVALID_INPUT = 1,
    WEVISONE_MODEL_ERROR = 2,
    WEVISONE_BACKEND_ERROR = 3,
    WEVISONE_UNSUPPORTED = 4,
    WEVISONE_OUTPUT_ERROR = 5,
    WEVISONE_INTERNAL_ERROR = 6,
    WEVISONE_RESOURCE_ERROR = 7
} wevisone_status;

typedef struct wevisone_rgb_image {
    const uint8_t* data;
    size_t size;
    size_t row_stride;
    uint32_t width;
    uint32_t height;
} wevisone_rgb_image;

typedef struct wevisone_box {
    double x_min, y_min, x_max, y_max;
} wevisone_box;

/* Optional user-supplied region in normalized xyxy coordinates. */
typedef struct wevisone_mask_prompt {
    wevisone_box box;
    const char* label;
} wevisone_mask_prompt;

typedef enum wevisone_task {
    WEVISONE_GENERATE = 0,
    WEVISONE_DETECT = 1
} wevisone_task;

typedef int (*wevisone_text_callback)(const char* delta, void* user_data);

typedef struct wevisone_request {
    wevisone_task task;
    const wevisone_rgb_image* image;
    const char* text;               /* UTF-8 instruction or target description */
    uint32_t max_new_tokens;        /* zero uses the model default */
} wevisone_request;

/* Pure on-device model execution timings (milliseconds) and token counts,
 * excluding host image decoding, preprocessing, tokenization and postprocessing. */
typedef struct wevisone_metrics {
    double vit_ms;
    double llm_ttft_ms;
    double llm_decode_ms;
    double llm_ms;
    double mask_ms;
    uint32_t prompt_tokens;
    uint32_t generated_tokens;
    uint8_t has_vision;
    uint8_t has_mask;
} wevisone_metrics;

#if defined(__GNUC__)
#define WEVISONE_API __attribute__((visibility("default")))
#else
#define WEVISONE_API
#endif

/* A null Runtime selects the shared Runtime defaults. On failure *out is null.
 * Error text belongs to the calling thread, until its next create/infer/destroy. */
WEVISONE_API wevisone_status wevisone_model_create(const char* model_dir,
    const pandora_runtime_t* runtime, wevisone_model** out);
WEVISONE_API const char* wevisone_last_error(void);

/* Request memory is borrowed only for this call. Calls on one model serialize.
 * Stop issuing calls and wait for in-flight requests before destroying it. */
WEVISONE_API wevisone_status wevisone_model_infer(wevisone_model* model,
    const wevisone_request* request, wevisone_result** out);
/* Generate one object mask. A null region lets the model locate the object.
 * The request must contain an image and use WEVISONE_GENERATE. */
WEVISONE_API wevisone_status wevisone_model_generate_mask(wevisone_model* model,
    const wevisone_request* request, const wevisone_mask_prompt* region, wevisone_result** out);
/* Like infer, for WEVISONE_GENERATE. The callback receives text deltas borrowed
 * for that invocation, on the Runtime worker. Return nonzero to stop generation.
 * Do not call model APIs from the callback. A cancelled request returns its partial result. */
WEVISONE_API wevisone_status wevisone_model_generate_stream(wevisone_model* model,
    const wevisone_request* request, wevisone_text_callback callback, void* user_data,
    wevisone_result** out);
/* Generate with optional past state on the model that produced it. A null
 * callback selects synchronous generation. *next is a new caller-owned cache
 * on completion and null on cancellation or failure. Use distinct variables
 * for past and next, and keep past alive until the call returns. */
WEVISONE_API wevisone_status wevisone_model_generate_cached(wevisone_model* model,
    const wevisone_request* request, const wevisone_cache* past, wevisone_text_callback callback,
    void* user_data, wevisone_cache** next, wevisone_result** out);
WEVISONE_API void wevisone_cache_destroy(wevisone_cache* cache);
WEVISONE_API wevisone_status wevisone_model_destroy(wevisone_model* model);

/* A successful result owns all views until result_destroy. Empty collections for
 * a confirmed no-target response have length zero; backend failures return no result.
 * A result remains usable after the model closes. */
WEVISONE_API const char* wevisone_result_text(const wevisone_result* result);
WEVISONE_API const wevisone_box* wevisone_result_boxes(const wevisone_result* result, size_t* count);
/* Row-major opacity in the original image size, one byte per pixel.
 * Returns null if the result has no mask. The normalized box is optional. */
WEVISONE_API const uint8_t* wevisone_result_alpha(const wevisone_result* result,
    uint32_t* width, uint32_t* height, wevisone_box* box);
WEVISONE_API int wevisone_result_hit_token_limit(const wevisone_result* result);
WEVISONE_API int wevisone_result_cancelled(const wevisone_result* result);
WEVISONE_API int wevisone_result_metrics(const wevisone_result* result, wevisone_metrics* out);
WEVISONE_API void wevisone_result_destroy(wevisone_result* result);

#undef WEVISONE_API

#ifdef __cplusplus
}
#endif
#endif
