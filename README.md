# WeVisOne-VL-4B

<p align="center">
  <a href="https://huggingface.co/APLUX-Pandora/WeVisOne-VL-4B"><img src="https://img.shields.io/badge/Hugging%20Face-WEVISONE--VL--4B-E3B800?style=for-the-badge&amp;logo=huggingface&amp;logoColor=FFD21E&amp;labelColor=555555" alt="Hugging Face: WeVisOne-VL-4B"></a>
  <a href="https://github.com/APLUX-Pandora/wevisone-vl-4b-demo"><img src="https://img.shields.io/badge/GitHub-WEVISONE--VL--4B-000000?style=for-the-badge&amp;logo=github&amp;logoColor=white&amp;labelColor=555555" alt="GitHub: WeVisOne-VL-4B"></a>
</p>

The SDK runs image-conditioned generation, localization, counting, segmentation and matting on a compatible Linux device with NPU acceleration.

Based on [WeVisOne-VL-4B](https://huggingface.co/tencent/WeVisOne-VL-4B).

**Demo recording**

https://github.com/user-attachments/assets/d5dd5918-85d9-4b6f-8cae-ddad5acac041

On-device walkthrough on QCS8550 (40 seconds). Runs all eight built-in vision-language tasks in sequence: object detection, referring localization, box/point counting, point localization, segmentation, free matting, and box-guided matting.

## 1. Install

Clone the Demo and enter its root directory:

```bash
git clone https://github.com/APLUX-Pandora/wevisone-vl-4b-demo.git
cd wevisone-vl-4b-demo
```

### Prepare the device

Use a compatible Linux device with Aidlux LMS and the required drivers, DSP firmware and BSP/FastRPC support. The SDK includes its QNN runtime libraries; no separate QNN installation or path configuration is required.

Check the activation:

```bash
sudo lms check
```

Continue only when it returns true.

### Install the Demo and SDK

Use Python 3.10–3.12. Create and activate the Demo environment, then install:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

This installs the SDK, the Web Demo and the Hugging Face CLI. To use only the SDK in your own application, see the [SDK installation](sdk/README.md#install).

## 2. Get the model

Download the shared files and one device target. The commands below use QCS8550; for another device, use the folder in the [targets table](docs/MODEL_SETUP.md#targets).

For a private model, run `hf auth login` first.

```bash
hf download APLUX-Pandora/WeVisOne-VL-4B --local-dir models --exclude "targets/*" --exclude "media/*" --exclude README.md --exclude .gitattributes
hf download APLUX-Pandora/WeVisOne-VL-4B --local-dir models --include "targets/qcs8550_qnn248/*"
```

## 3. Run the Web Demo

```bash
bash demo/run.sh --host 0.0.0.0 --port 7860
```

Open `http://<device-ip>:7860/` to select any of the eight vision-language tasks, load a task sample or upload your own image, and run on-device inference with live model timing metrics. Stop it with `Ctrl+C`. See the [Web Demo guide](demo/README.md).

## 4. Python Usage

In the same environment, from the Demo root:

```python
from pandora_wevisone_vl_4b import LanguageModel

with LanguageModel.from_pretrained("models") as model:
    messages = [{"role": "user", "content": [
        {"type": "image", "image": "examples/assets/sample.png"},
        {"type": "text", "text": "Describe this image."},
    ]}]
    print(model.generate(messages).text)
```

More in the [Python API](sdk/PYTHON_API.md) and [examples](examples/README.md).

## Documentation

- [Model setup](docs/MODEL_SETUP.md): device requirements, targets, download and folder layout
- [Python API](sdk/PYTHON_API.md): every public class, method and parameter
- [C ABI](docs/C_ABI.md): native integration
- [Examples](examples/README.md): runnable Python and C examples
- [Runtime settings](sdk/RUNTIME_API.md): CPU affinity, QNN performance mode, priority and NPU device

## License

See [LICENSING.md](LICENSING.md), [NOTICE](NOTICE) and [LICENSES](LICENSES/).
