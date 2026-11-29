#include <wevisone_vl.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>

static unsigned long dimension(const char* value) {
    char* end;
    errno = 0;
    const unsigned long number = strtoul(value, &end, 10);
    return errno || end == value || *end || number == 0 || number > 4096 ? 0 : number;
}

int main(int argc, char** argv) {
    if (argc != 6) {
        fprintf(stderr, "Usage: %s MODEL_DIR RGB_FILE WIDTH HEIGHT DESCRIPTION\n", argv[0]);
        return 2;
    }
    const unsigned long width = dimension(argv[3]), height = dimension(argv[4]);
    if (!width || !height) return 2;
    const size_t bytes = width * height * 3;
    uint8_t* rgb = malloc(bytes);
    if (!rgb) return 1;
    FILE* input = fopen(argv[2], "rb");
    if (!input) {
        free(rgb);
        return 1;
    }
    const int valid = fread(rgb, 1, bytes, input) == bytes && fgetc(input) == EOF && !ferror(input);
    fclose(input);
    if (!valid) {
        free(rgb);
        fprintf(stderr, "Expected exactly width × height × 3 bytes of RGB data\n");
        return 2;
    }

    wevisone_model* model = NULL;
    wevisone_result* result = NULL;
    const wevisone_rgb_image image = {rgb, bytes, width * 3, width, height};
    const wevisone_request request = {WEVISONE_DETECT, &image, argv[5], 0};
    wevisone_status status = wevisone_model_create(argv[1], NULL, &model);
    if (status == WEVISONE_OK) status = wevisone_model_infer(model, &request, &result);
    free(rgb);
    if (status != WEVISONE_OK) {
        fprintf(stderr, "%s\n", wevisone_last_error());
    } else {
        puts(wevisone_result_text(result));
        size_t count;
        const wevisone_box* boxes = wevisone_result_boxes(result, &count);
        for (size_t i = 0; i < count; ++i) {
            const wevisone_box box = boxes[i];
            printf("%.6f %.6f %.6f %.6f\n", box.x_min, box.y_min, box.x_max, box.y_max);
        }
    }
    wevisone_result_destroy(result);
    if (wevisone_model_destroy(model) != WEVISONE_OK) {
        fprintf(stderr, "%s\n", wevisone_last_error());
        return 1;
    }
    return status == WEVISONE_OK ? 0 : 1;
}
