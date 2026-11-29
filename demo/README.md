# Web Demo

Run the Demo from the repository root in the active environment.

```bash
bash demo/run.sh --model-dir models --host 0.0.0.0 --port 7860
```

Open `http://<device-ip>:7860/` from another computer, or omit `--host` to bind only `127.0.0.1` and open `http://localhost:7860/` on the device. Stop it with `Ctrl+C`.

## Interface

- **Task bar**: Eight segmented buttons across the top select the task (`Object detection`, `Referring localization`, `Count with boxes`, `Count with points`, `Point localization`, `Segmentation`, `Free matting`, `Box-guided matting`), each with a short input/output description. Switching tasks resets the input and output panes to their initial empty state (clearing the image, description, box coordinates/overlay, result, and metrics).
- **Built-in samples & custom upload**: Each task includes a dedicated sample image and default prompt. Click **Use sample** to fill in the sample image, prompt, and box (for box-guided matting) without running automatically. Uploading or dropping your own JPEG or PNG image keeps the active task selected. Click **Clear** to reset the image, description, box coordinates/overlay, result, and metrics while keeping the current task selected.
- **Task-specific inputs**: The prompt label and placeholder adapt to the active task. For **Box-guided matting**, drag directly on the input image to draw a bounding box and use the `L`, `T`, `R`, `B` pixel inputs to inspect or fine-tune the coordinates.
- **Readable output & downloads**: The output pane renders boxes, points, a segmentation mask overlay, or an alpha matte cutout, followed by a readable summary (count and rounded integer coordinates) and a collapsible **Raw JSON** section. Segmentation and matting results provide PNG download links (`segmentation.png`, `alpha.png`, `cutout.png`).
- **On-device performance bar**: Reports pure on-device model execution timings from the native SDK — **ViT**, **LLM TTFT**, **Prefill** speed, **Decode** speed, and **Total (model)** time — excluding image decoding, pre/post-processing, and PNG encoding.

## Bundled sample images

All eight bundled sample images are dedicated to the public domain under **CC0 1.0 Universal** (see [LICENSES/CC0-1.0.txt](../LICENSES/CC0-1.0.txt) and [NOTICE](../NOTICE)):

| Task | File | Source (Wikimedia Commons) | License |
| --- | --- | --- | --- |
| Object detection | `demo/static/samples/detect.jpg` | [Row of Apples (Unsplash).jpg](https://commons.wikimedia.org/wiki/File:Row_of_Apples_(Unsplash).jpg) (Holly Mindrup) | CC0 1.0 |
| Referring localization | `demo/static/samples/locate.jpg` | [Coffee-desk-laptop-notebook (24244320481).jpg](https://commons.wikimedia.org/wiki/File:Coffee-desk-laptop-notebook_(24244320481).jpg) (www.Pixel.la Free Stock Photos) | CC0 1.0 |
| Count with boxes | `examples/assets/sample.png` | [Fruits in bowl oranges lime apples (1).jpg](https://commons.wikimedia.org/wiki/File:Fruits_in_bowl_oranges_lime_apples_(1).jpg) (Gerardolagunes) | CC0 1.0 |
| Count with points | `demo/static/samples/count_points.jpg` | [Egg-3506222 1920.jpg](https://commons.wikimedia.org/wiki/File:Egg-3506222_1920.jpg) (congerdesign) | CC0 1.0 |
| Point localization | `demo/static/samples/locate_point.jpg` | [Japanese spicy miso ramen with teppanyaki beef on cast iron skillet.jpg](https://commons.wikimedia.org/wiki/File:Japanese_spicy_miso_ramen_with_teppanyaki_beef_on_cast_iron_skillet.jpg) (Wiki.cullin) | CC0 1.0 |
| Segmentation | `demo/static/samples/segment.jpg` | [Boxer dog posing on the grass.jpg](https://commons.wikimedia.org/wiki/File:Boxer_dog_posing_on_the_grass.jpg) (Joselodos) | CC0 1.0 |
| Free matting | `demo/static/samples/matte.jpg` | [Domestic shorthair cat portrait in grass.jpg](https://commons.wikimedia.org/wiki/File:Domestic_shorthair_cat_portrait_in_grass.jpg) (Marko Milivojevic / Pixnio) | CC0 1.0 |
| Box-guided matting | `demo/static/samples/matte_box.jpg` | [Two French bulldogs swimming in life jackets.jpg](https://commons.wikimedia.org/wiki/File:Two_French_bulldogs_swimming_in_life_jackets.jpg) (W.carter) | CC0 1.0 |

See the [Python examples](../examples/README.md) for the corresponding command-line workflows.
