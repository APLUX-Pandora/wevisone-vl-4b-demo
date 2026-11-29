# WeVisOne-VL-4B SDK

Load a local WeVisOne model for image-conditioned text, object localization and pixel masks.

## What's included

| Path | Content |
| --- | --- |
| `pandora_wevisone_vl_4b/` | Python package (`from pandora_wevisone_vl_4b import LanguageModel`) |
| `include/` | C header |
| `lib/` | Prebuilt native library with its QNN runtime |
| `SHA256SUMS` | Checksums of the shipped files |

## Install

In your application's activated Python 3.10–3.12 environment, from the Demo root:

```bash
python -m pip install sdk/wheels/pandora_runtime-*.whl
python -m pip install ./sdk
```

The device must pass `sudo lms check`. The SDK does not install LMS or drivers and does not download models; see [Get the model](../README.md#2-get-the-model).

## Usage

```python
from pandora_wevisone_vl_4b import LanguageModel

with LanguageModel.from_pretrained("models") as model:
    messages = [{"role": "user", "content": [
        {"type": "image", "image": "examples/assets/sample.png"},
        {"type": "text", "text": "Describe this image."},
    ]}]
    print(model.generate(messages).text)
```

## Documentation

- [Python API](PYTHON_API.md)
- [C ABI](../docs/C_ABI.md)
- [Examples](../examples/README.md)
- [Licensing](../LICENSING.md)
- [Runtime settings](RUNTIME_API.md)
