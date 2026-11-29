if __package__:
    from ._geometry import main, phrase
else:
    from _geometry import main, phrase


def run(model, image, description, *, max_new_tokens=None):
    result = model.detect(image, phrase(description), max_new_tokens=max_new_tokens)
    return {"boxes": [list(box) for box in result.boxes]}


if __name__ == "__main__":
    main(run, "Detect objects described by text", default_description="lime")
