import argparse
import json

from pandora_wevisone_vl_4b import LanguageModel, OutputError
from PIL import Image

DEFAULT_MODEL_DIR = "models"
DEFAULT_IMAGE = "examples/assets/sample.png"


def phrase(description):
    description = description.strip()
    if not description:
        raise ValueError("A target description is required")
    return description


def _consume_number(text):
    if not text.startswith("<"):
        raise OutputError("The model returned malformed coordinates", code=5)
    end = text.find(">", 1)
    if end < 2:
        raise OutputError("The model returned malformed coordinates", code=5)
    digits = text[1:end]
    if not digits.isascii() or not digits.isdigit():
        raise OutputError("The model returned malformed coordinates", code=5)
    value = int(digits)
    if value > 1000:
        raise OutputError("The model returned a coordinate outside 0–1000", code=5)
    return value, text[end + 1:]


def _split_count(text):
    marker = "Total number:"
    pos = text.rfind(marker)
    if pos == -1:
        raise OutputError("The model did not return a count", code=5)
    head = text[:pos]
    if head and not head.rstrip(" \t").endswith("\n"):
        raise OutputError("The model did not return a count", code=5)
    tail = text[pos + len(marker):].strip()
    if tail.endswith("."):
        tail = tail[:-1].strip()
    if not tail or len(tail) > 6 or not tail.isascii() or not tail.isdigit():
        raise OutputError("The model did not return a count", code=5)
    return head, int(tail)


def _parse_spatial(text, kind, width, height, *, count=False, single=False):
    if count:
        text, expected_count = _split_count(text)
    else:
        expected_count = None

    open_tag = f"<{kind}>"
    close_tag = f"</{kind}>"
    arity = 4 if kind == "box" else 2
    scales = (width, height) * (arity // 2)
    coordinates = []
    no_target = False
    remaining = text.strip()
    while remaining:
        if no_target:
            raise OutputError("A no-target answer also contains spatial output", code=5)
        if remaining.startswith("<ref>"):
            ref_end = remaining.find("</ref>", 5)
            if ref_end <= 5 or "<" in remaining[5:ref_end] or ">" in remaining[5:ref_end]:
                raise OutputError("The model returned malformed spatial output", code=5)
            remaining = remaining[ref_end + 6:].lstrip()
        if not remaining.startswith(open_tag):
            raise OutputError("The model returned malformed spatial output", code=5)
        remaining = remaining[len(open_tag):]
        close_pos = remaining.find(close_tag)
        if close_pos == -1:
            raise OutputError("The model returned malformed spatial output", code=5)
        body = remaining[:close_pos].strip()
        remaining = remaining[close_pos + len(close_tag):].lstrip()
        if body == "none":
            if coordinates or remaining:
                raise OutputError("A no-target answer also contains spatial output", code=5)
            no_target = True
            break
        for item in body.split(","):
            cursor = item.strip()
            values = []
            for _ in range(arity):
                value, cursor = _consume_number(cursor)
                values.append(value)
            if cursor:
                raise OutputError("The model returned malformed coordinates", code=5)
            if kind == "box" and (values[0] >= values[2] or values[1] >= values[3]):
                raise OutputError("The model returned a box with no area", code=5)
            coordinates.append([value * scale / 1000 for value, scale in zip(values, scales)])
    if not (coordinates or no_target) or (single and len(coordinates) > 1):
        raise OutputError("The model returned an unexpected number of targets", code=5)
    if expected_count is not None and len(coordinates) != expected_count:
        raise OutputError("The generated count disagrees with the spatial output", code=5)
    return coordinates


def geometry(model, image, instruction, *, kind, count=False, single=False, max_new_tokens=None):
    with Image.open(image) as original:
        width, height = original.size
    message = {"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": instruction},
    ]}
    result = model.generate([message], max_new_tokens=max_new_tokens)
    if result.finish_reason != "stop":
        raise OutputError("The model did not finish generating the spatial answer", code=5)
    coordinates = _parse_spatial(result.text, kind, width, height, count=count, single=single)
    key = kind if single else {"box": "boxes", "point": "points"}[kind]
    if single:
        return {key: coordinates[0] if coordinates else None}
    answer = {key: coordinates}
    if count:
        answer["count"] = len(coordinates)
    return answer


def main(run, summary, *, default_description="lime"):
    parser = argparse.ArgumentParser(description=summary)
    parser.add_argument("model_dir", nargs="?", default=DEFAULT_MODEL_DIR)
    parser.add_argument("image", nargs="?", default=DEFAULT_IMAGE)
    parser.add_argument("description", nargs="?", default=default_description)
    parser.add_argument("--max-new-tokens", type=int)
    args = parser.parse_args()
    with LanguageModel.from_pretrained(args.model_dir) as model:
        result = run(model, args.image, args.description, max_new_tokens=args.max_new_tokens)
    print(json.dumps(result, ensure_ascii=False))
