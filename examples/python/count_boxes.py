if __package__:
    from ._geometry import geometry, main, phrase
else:
    from _geometry import geometry, main, phrase


def run(model, image, description, *, max_new_tokens=None):
    prompt = f"How many {phrase(description)} in the image? Please count them with bounding boxes."
    return geometry(model, image, prompt, kind="box", count=True, max_new_tokens=max_new_tokens)


if __name__ == "__main__":
    main(run, "Count objects and return a box for each", default_description="limes")
