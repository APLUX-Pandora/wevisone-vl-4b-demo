import argparse
import base64
import io
import math
import tempfile
import threading
from pathlib import Path

from examples.python import _geometry
from flask import Flask, abort, jsonify, render_template, request, send_file
from pandora_wevisone_vl_4b import GenerationError, LanguageModel, OutputError
from PIL import Image, ImageOps

DEMO_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = DEMO_DIR / "static" / "samples"
SAMPLE_IMAGE = DEMO_DIR.parent / "examples" / "assets" / "sample.png"
MATTE_BOX_SAMPLE = (308, 142, 534, 240)

TASK_SPECS = (
    {
        "id": "detect",
        "label": "Object detection",
        "summary": "Enter a category; returns all matching boxes.",
        "tag": "BOXES",
        "input_label": "Category",
        "input_placeholder": "e.g. apple, car, person",
        "sample_prompt": "apple",
        "sample_caption": "Three green apples",
        "sample_path": SAMPLES_DIR / "detect.jpg",
        "sample_mime": "image/jpeg",
        "needs_box": False,
        "streaming": False,
    },
    {
        "id": "locate",
        "label": "Referring localization",
        "summary": "Enter a description; returns one target box.",
        "tag": "BOX",
        "input_label": "Description",
        "input_placeholder": "e.g. the coffee cup on the left",
        "sample_prompt": "the coffee cup on the left",
        "sample_caption": "Desk scene",
        "sample_path": SAMPLES_DIR / "locate.jpg",
        "sample_mime": "image/jpeg",
        "needs_box": False,
        "streaming": True,
    },
    {
        "id": "count_boxes",
        "label": "Count with boxes",
        "summary": "Enter a category; returns count and boxes.",
        "tag": "COUNT",
        "input_label": "Category",
        "input_placeholder": "e.g. limes, apples, bottles",
        "sample_prompt": "limes",
        "sample_caption": "Fruit bowl",
        "sample_path": SAMPLE_IMAGE,
        "sample_mime": "image/png",
        "needs_box": False,
        "streaming": True,
    },
    {
        "id": "count_points",
        "label": "Count with points",
        "summary": "Enter a category; returns count and points.",
        "tag": "COUNT",
        "input_label": "Category",
        "input_placeholder": "e.g. eggs, birds, chairs",
        "sample_prompt": "eggs",
        "sample_caption": "Eggs in carton",
        "sample_path": SAMPLES_DIR / "count_points.jpg",
        "sample_mime": "image/jpeg",
        "needs_box": False,
        "streaming": True,
    },
    {
        "id": "locate_point",
        "label": "Point localization",
        "summary": "Enter a description; returns one target point.",
        "tag": "POINT",
        "input_label": "Description",
        "input_placeholder": "e.g. the wooden spoon",
        "sample_prompt": "the wooden spoon",
        "sample_caption": "Ramen table",
        "sample_path": SAMPLES_DIR / "locate_point.jpg",
        "sample_mime": "image/jpeg",
        "needs_box": False,
        "streaming": True,
    },
    {
        "id": "segment",
        "label": "Segmentation",
        "summary": "Enter a target; returns a binary mask.",
        "tag": "MASK",
        "input_label": "Target",
        "input_placeholder": "e.g. dog, bicycle, mug",
        "sample_prompt": "dog",
        "sample_caption": "Boxer on grass",
        "sample_path": SAMPLES_DIR / "segment.jpg",
        "sample_mime": "image/jpeg",
        "needs_box": False,
        "streaming": False,
    },
    {
        "id": "matte",
        "label": "Free matting",
        "summary": "Enter a subject; returns an alpha matte.",
        "tag": "MATTE",
        "input_label": "Subject",
        "input_placeholder": "e.g. cat, bird, person",
        "sample_prompt": "cat",
        "sample_caption": "Cat portrait",
        "sample_path": SAMPLES_DIR / "matte.jpg",
        "sample_mime": "image/jpeg",
        "needs_box": False,
        "streaming": False,
    },
    {
        "id": "matte_box",
        "label": "Box-guided matting",
        "summary": "Enter a label and drag a box; returns an alpha matte.",
        "tag": "MATTE",
        "input_label": "Label",
        "input_placeholder": "e.g. dog (drag a box on the image)",
        "sample_prompt": "dog",
        "sample_caption": "Two bulldogs",
        "sample_path": SAMPLES_DIR / "matte_box.jpg",
        "sample_mime": "image/jpeg",
        "needs_box": True,
        "sample_box": list(MATTE_BOX_SAMPLE),
        "streaming": False,
    },
)

TASKS_BY_ID = {spec["id"]: spec for spec in TASK_SPECS}


def _extract_metrics(generation):
    raw = getattr(generation, "metrics", None)
    if raw is None:
        return {
            "vit_ms": None,
            "llm_ttft_ms": None,
            "prefill_tps": None,
            "decode_tps": None,
            "mask_ms": None,
            "total_ms": None,
            "prompt_tokens": None,
            "generated_tokens": None,
        }
    return {
        "vit_ms": round(raw.vit_ms, 1) if raw.vit_ms is not None else None,
        "llm_ttft_ms": round(raw.llm_ttft_ms, 1) if raw.llm_ttft_ms is not None else None,
        "prefill_tps": round(raw.prefill_tps, 1) if raw.prefill_tps is not None else None,
        "decode_tps": round(raw.decode_tps, 1) if raw.decode_tps is not None else None,
        "mask_ms": round(raw.mask_ms, 1) if raw.mask_ms is not None else None,
        "total_ms": round(raw.total_ms, 1) if raw.total_ms is not None else None,
        "prompt_tokens": raw.prompt_tokens,
        "generated_tokens": raw.generated_tokens,
    }


def _geometry_prompt(task, description):
    target = _geometry.phrase(description)
    if task == "locate":
        if target[-1] not in ".?!":
            target += "."
        return f"Locate the instances that match the following description: {target}", "box", False, True
    if task == "count_boxes":
        return f"How many {target} in the image? Please count them with bounding boxes.", "box", True, False
    if task == "count_points":
        return f"How many {target} in the image?", "point", True, False
    if task == "locate_point":
        return f"point to: {target}\nReturn a single point in <point><x><y></point> format.", "point", False, True
    raise ValueError(f"Unsupported geometry task: {task}")


def _run_streaming_geometry(model, source, task, description, width, height):
    prompt, kind, count, single = _geometry_prompt(task, description)
    message = {
        "role": "user",
        "content": [
            {"type": "image", "image": source},
            {"type": "text", "text": prompt},
        ],
    }
    with model.generate_stream([message]) as stream:
        for _update in stream:
            pass
        generation = stream.result

    if generation.finish_reason != "stop":
        raise OutputError("The model did not finish generating the spatial answer", code=5)
    coordinates = _geometry._parse_spatial(generation.text, kind, width, height, count=count, single=single)
    key = kind if single else {"box": "boxes", "point": "points"}[kind]
    if single:
        result = {key: coordinates[0] if coordinates else None}
    else:
        result = {key: coordinates}
        if count:
            result["count"] = len(coordinates)

    return result, _extract_metrics(generation)


def _run_pixels(model, source, description, width, height, *, threshold=False, box=None):
    target = _geometry.phrase(description)
    prompt = (
        "\nLocate a single instance that best matches the following description "
        f"and provide the alpha mattes: {target}"
    )
    message = {
        "role": "user",
        "content": [
            {"type": "image", "image": source},
            {"type": "text", "text": prompt},
        ],
    }
    if box is None:
        generation = model.generate([message], return_mask=True)
    else:
        if len(box) != 4:
            raise ValueError("Enter four box coordinates in original-image pixels")
        normalized = [v / axis for v, axis in zip(box, (width, height, width, height))]
        generation = model.generate([message], return_mask=True, mask_box=normalized, mask_label=target)

    if generation.finish_reason != "stop":
        raise OutputError("The model did not finish generating the object region", code=5)
    metrics = _extract_metrics(generation)
    output = generation.pixels
    if output is None:
        return {"box": None, "image": None}, metrics
    size = (output.width, output.height)
    opacity = Image.frombytes("L", size, output.alpha)
    if threshold:
        opacity = opacity.point([0] * 128 + [255] * 128)
    bounds = [value * axis for value, axis in zip(output.normalized_box, size * 2)]
    return {"box": bounds, "image": opacity}, metrics


def _run_task(model, task, source, description, width, height, *, box=None):
    if task == "detect":
        target = _geometry.phrase(description)
        generation = model.detect(source, target)
        return {"boxes": [list(item) for item in generation.boxes]}, _extract_metrics(generation)
    if task in ("locate", "count_boxes", "count_points", "locate_point"):
        return _run_streaming_geometry(model, source, task, description, width, height)
    if task == "segment":
        return _run_pixels(model, source, description, width, height, threshold=True)
    if task == "matte":
        return _run_pixels(model, source, description, width, height, threshold=False)
    if task == "matte_box":
        return _run_pixels(model, source, description, width, height, threshold=False, box=box)
    raise ValueError(f"Unsupported task: {task}")


def create_app(model):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 24 * 1024 * 1024
    infer_lock = threading.Lock()

    @app.get("/")
    def home():
        return render_template("index.html", tasks=TASK_SPECS)

    @app.get("/sample")
    def sample():
        return send_file(SAMPLE_IMAGE, mimetype="image/png")

    @app.get("/sample/<task_id>")
    def task_sample(task_id):
        spec = TASKS_BY_ID.get(task_id)
        if spec is None:
            abort(404)
        return send_file(spec["sample_path"], mimetype=spec["sample_mime"])

    @app.errorhandler(413)
    def oversized(_error):
        return jsonify(error="Choose an image under 24 MB."), 413

    @app.post("/infer")
    def infer():
        task = request.form.get("task")
        photo = request.files.get("image")
        description = request.form.get("description", "").strip()
        if task not in TASKS_BY_ID or photo is None or not description or len(description) > 4096:
            return jsonify(error="Select a task, provide an image, and fill in the target."), 400
        box = None
        if task == "matte_box":
            try:
                box = [float(request.form[key]) for key in ("left", "top", "right", "bottom")]
                if not all(math.isfinite(v) for v in box):
                    raise ValueError()
            except (KeyError, ValueError):
                return jsonify(error="Draw a box on the image or enter valid L, T, R, B pixel coordinates."), 400
        try:
            with tempfile.TemporaryDirectory(prefix="wevisone-") as folder:
                source = Path(folder) / "input"
                photo.save(source)
                with Image.open(source, formats=("JPEG", "PNG")) as original:
                    width, height = original.size
                    if width * height > 16_777_216 or max(width, height) > 16_384 or getattr(original, "n_frames", 1) != 1:
                        return jsonify(error="Choose a single image of at most 16,777,216 pixels."), 422
                    if original.getexif().get(274, 1) in range(2, 9):
                        # Match the orientation that browsers use for the uploaded preview.
                        upright = ImageOps.exif_transpose(original)
                        width, height = upright.size
                        source = Path(folder) / "upright.png"
                        upright.convert("RGB").save(source)
                with infer_lock:
                    result, metrics = _run_task(model, task, source, description, width, height, box=box)
        except (GenerationError, OSError, ValueError, Image.DecompressionBombError) as error:
            message = str(error) if isinstance(error, GenerationError) else "Check the image or input values."
            return jsonify(error=message), 422
        mask = result.pop("image", None)
        if mask is not None:
            data = io.BytesIO()
            mask.save(data, format="PNG")
            result["opacity"] = base64.b64encode(data.getvalue()).decode("ascii")
        return jsonify(result=result, metrics=metrics, width=width, height=height)

    return app


def main():
    parser = argparse.ArgumentParser(description="Run the WeVisOne-VL Web Demo")
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    with LanguageModel.from_pretrained(args.model_dir) as model:
        create_app(model).run(host=args.host, port=args.port, use_reloader=False)


if __name__ == "__main__":
    main()
