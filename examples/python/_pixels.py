import argparse
import json
from pathlib import Path

from pandora_wevisone_vl_4b import LanguageModel, OutputError
from PIL import Image

if __package__:
    from ._geometry import DEFAULT_IMAGE, DEFAULT_MODEL_DIR, phrase
else:
    from _geometry import DEFAULT_IMAGE, DEFAULT_MODEL_DIR, phrase


def pixels(model, image, description, *, threshold=False, box=None, max_new_tokens=None):
    target = phrase(description)
    prompt = (
        "\nLocate a single instance that best matches the following description "
        f"and provide the alpha mattes: {target}"
    )
    message = {"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": prompt},
    ]}
    if box is None:
        result = model.generate([message], return_mask=True, max_new_tokens=max_new_tokens)
    else:
        with Image.open(image) as original:
            width, height = original.size
        if len(box) != 4:
            raise ValueError("Enter four box coordinates in original-image pixels")
        normalized = [v / axis for v, axis in zip(box, (width, height, width, height))]
        result = model.generate([message], return_mask=True, mask_box=normalized, mask_label=target)
    if result.finish_reason != "stop":
        raise OutputError("The model did not finish generating the object region", code=5)
    output = result.pixels
    if output is None:
        return {"box": None, "image": None}
    size = (output.width, output.height)
    opacity = Image.frombytes("L", size, output.alpha)
    if threshold:
        opacity = opacity.point([0] * 128 + [255] * 128)
    bounds = [value * axis for value, axis in zip(output.normalized_box, size * 2)]
    return {"box": bounds, "image": opacity}


def main(
    run, summary, *, given_box=False, matting=False,
    default_description="apple", default_output="mask.png", default_box=None,
):
    parser = argparse.ArgumentParser(description=summary)
    parser.add_argument("model_dir", nargs="?", type=Path, default=Path(DEFAULT_MODEL_DIR))
    parser.add_argument("image", nargs="?", type=Path, default=Path(DEFAULT_IMAGE))
    parser.add_argument("description", nargs="?", default=default_description)
    parser.add_argument("output", nargs="?", type=Path, default=Path(default_output), help="Output PNG")
    if matting:
        parser.add_argument("--cutout", type=Path, help="Optional transparent RGBA PNG")
    if given_box:
        parser.add_argument(
            "--box", nargs=4, type=float, default=default_box, required=default_box is None,
            metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"),
        )
    else:
        parser.add_argument("--max-new-tokens", type=int)
    args = parser.parse_args()
    options = {"box": args.box} if given_box else {"max_new_tokens": args.max_new_tokens}
    with LanguageModel.from_pretrained(args.model_dir) as model:
        result = run(model, args.image, args.description, **options)
    image = result.pop("image")
    if image is not None:
        image.save(args.output, format="PNG")
    result["output"] = str(args.output) if image is not None else None
    cutout = getattr(args, "cutout", None)
    if cutout is not None and image is not None:
        with Image.open(args.image) as original:
            rgba = original.convert("RGBA")
            rgba.putalpha(image)
            rgba.save(cutout, format="PNG")
        result["cutout"] = str(cutout)
    print(json.dumps(result, ensure_ascii=False))
