# Examples

## Overview

| Example | Input | Output |
| --- | --- | --- |
| [Object detection](python/detect.py) | Image and target description | All matching boxes (native `LanguageModel.detect`) |
| [Referring localization](python/locate.py) | Image and target description | Box or null |
| [Box counting](python/count_boxes.py) | Image and target description | Boxes and count |
| [Point counting](python/count_points.py) | Image and target description | Points and count |
| [Point localization](python/locate_point.py) | Image and target description | Point or null |
| [Segmentation](python/segment.py) | Image and target description | Original-size binary PNG |
| [Free matting](python/matte.py) | Image and target description | Original-size alpha PNG |
| [Box-guided matting](python/matte_box.py) | Image, target description and box | Original-size alpha PNG |
| [Image chat](python/image_chat.py) | Image and instruction | Generated text |
| [Detection from C](c/detect.c) | Packed RGB bytes, dimensions and target description | Generated text and pixel boxes |

## Before you run

Complete [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model). Run every command from the Demo root in the activated environment. Stop the Web Demo first; examples and the Web Demo share the NPU.

Every Python example defaults to `models` and the bundled CC0 sample image `examples/assets/sample.png` (480×640, a bowl of assorted fruits: limes, oranges, lemons and an apple), so each script runs with no arguments. You can also pass your own model folder, JPEG/PNG image and target description as positional arguments.

`detect.py` uses `LanguageModel.detect` (`WEVISONE_DETECT` / `wevisone_result_boxes`), matching the C detection example. Referring localization, counting and point localization (`locate.py`, `count_boxes.py`, `count_points.py`, `locate_point.py`) are example-level prompt and post-processing workflows built on `LanguageModel.generate` and do not correspond to separate C ABI tasks. Boxes are `[left, top, right, bottom]` and points are `[x, y]` in original-image pixels. A no-target result has an empty list or `null`. Incomplete inference raises `OutputError`.

## Python examples

### Object detection

```bash
python examples/python/detect.py
```

```json
{"boxes": [[7.199999999999999, 309.76, 134.88000000000002, 449.28], [147.84, 72.96000000000001, 263.04, 195.84], [194.88000000000002, 238.07999999999998, 313.92, 362.88], [213.12, 449.91999999999996, 334.08, 579.2]]}
```

### Referring localization

```bash
python examples/python/locate.py
```

```json
{"box": [280.8, 312.32, 454.08, 490.24]}
```

### Box counting

```bash
python examples/python/count_boxes.py
```

```json
{"boxes": [[148.8, 74.24, 263.04, 195.84], [195.84, 236.8, 312.96, 362.88], [213.12, 449.92, 334.08, 579.84]], "count": 3}
```

### Point counting

```bash
python examples/python/count_points.py
```

```json
{"points": [[72.48, 385.28], [204.0, 135.68], [251.04, 298.88], [272.64, 515.84]], "count": 4}
```

### Point localization

```bash
python examples/python/locate_point.py
```

```json
{"point": [366.24, 401.92]}
```

### Segmentation

```bash
python examples/python/segment.py
```

```json
{"box": [280.7999897003174, 311.04000091552734, 454.0799903869629, 490.23998260498047], "output": "mask.png"}
```

The PNG uses white for the target and black for the background.

### Free matting

```bash
python examples/python/matte.py
```

```json
{"box": [280.7999897003174, 311.04000091552734, 454.0799903869629, 490.23998260498047], "output": "alpha.png"}
```

The PNG stores opacity from 0 to 255. For either matting example, add `--cutout subject.png` to save the original colors with transparent background.

### Box-guided matting

```bash
python examples/python/matte_box.py
```

```json
{"box": [280.7999897003174, 312.3200035095215, 454.0799903869629, 490.23998260498047], "output": "alpha.png"}
```

The supplied box is in original-image pixels (defaults to `--box 280.8 312.32 454.08 490.24` for the apple in `examples/assets/sample.png`). The PNG retains the estimated fractional opacity. All three pixel examples print the output path and region, or `null` if the model found no target.

### Image chat

```bash
python examples/python/image_chat.py
```

```text
<ref>a white bowl with assorted fruits</ref><box><15><89><971><930></box>
```

## C example

First convert `examples/assets/sample.png` to packed RGB8 bytes, then compile and run the C example.

Build against the headers and prebuilt library in `sdk/`:

```bash
python -c "from PIL import Image; open('examples/c/sample.rgb', 'wb').write(Image.open('examples/assets/sample.png').convert('RGB').tobytes())"
runtime_dir=$(python -c "import pathlib,pandora_runtime; print(pathlib.Path(pandora_runtime.__file__).parent)")
cc -std=c99 -Wall -Wextra -Werror -I sdk/include examples/c/detect.c \
  -L sdk/lib -L"$runtime_dir" -Wl,--no-as-needed -l:libpandora_runtime.so.5 \
  -Wl,--as-needed -Wl,-rpath,"$runtime_dir" -lwevisone_vl \
  -Wl,-rpath,'$ORIGIN/../../sdk/lib' -o examples/c/detect
examples/c/detect models examples/c/sample.rgb 480 640 lime
```

```text
<ref>lime</ref><box><15><484><281><702>,<308><114><548><306>,<406><372><654><567>,<444><703><696><905></box>
7.200000 309.760000 134.880000 449.280000
147.840000 72.960000 263.040000 195.840000
194.880000 238.080000 313.920000 362.880000
213.120000 449.920000 334.080000 579.200000
```

Replace the dimensions with those of your own RGB input when using another image. See [C ABI](../docs/C_ABI.md#build-and-link) for ownership and error handling.
