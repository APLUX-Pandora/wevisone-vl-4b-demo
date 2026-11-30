# Model setup

## Device requirements

- A compatible Linux device with Aidlux LMS (`sudo lms check` returns true), drivers, DSP firmware and BSP/FastRPC support.
- Python 3.10–3.12 in the Demo environment (see [Install](../README.md#1-install)).
- The SDK includes its QNN runtime libraries. Do not install QNN separately or set QNN paths.

## Targets

Pick the folder for your device's SoC:

| SoC | Target folder |
| --- | --- |
| QCS8550 | `qcs8550_qnn248` |
| QCS9075 | `qcs9075_qnn248` |
| QCS8625 | `qcs8625_qnn248` |
| QCS8275 | `qcs8275_qnn248` |

## Download

From the Demo root, in the activated environment, download the shared resources once and then one target:

```bash
hf download APLUX-Pandora/WeVisOne-VL-4B --local-dir models --exclude "targets/*" --exclude "media/*" --exclude README.md --exclude .gitattributes
hf download APLUX-Pandora/WeVisOne-VL-4B --local-dir models --include "targets/<target-folder>/*"
```

Run `hf auth login` first if the repository is private. Keep one target per model folder: to switch devices, move the old `targets/` folder out or download into a new folder.

## Folder layout

After the download, `models/` looks like this:

```text
models/
  models.json
  SHA256SUMS
  tokenizer.json
  embedding.bin
  common/fourier.onnx
  prefix/kv-cache.primary.qnn-htp
  targets/qcs8550_qnn248/
    vision.bin.aidem
    mask_decoder.bin.aidem
    decoder_1_of_2.bin.aidem
    decoder_2_of_2.bin.aidem
```

The SDK reads `models.json`, checks that the shared resources and one complete target are present, and reports what is missing. `hf download` verifies each large file's checksum.

A local package has a `models.json` index, a tokenizer, an embedding table, a shared prefix state and a matching target's ordered language shards and vision context. A mask-capable target also has a mask decoder context. Mask-capable packages include one shared CPU Fourier ONNX file, declared in the top-level `box_fourier_fp32_cpu` entry. The index pairs the vision and decoder graph names for each image canvas. The SDK picks one canvas from the original image's aspect ratio and uses its paired graphs. The index declares each file size and the prefix token IDs. Language shards, vision contexts and mask decoder contexts use AIDEM.

## Troubleshooting

| Message or symptom | What to do |
| --- | --- |
| Missing, misplaced or wrong-size model file | Check that the files and sizes match the package index. |
| No model for the detected SoC | Use the authorized package for your device. |
| Model authorization failure | Check Aidlux LMS activation and access to the model package. |
