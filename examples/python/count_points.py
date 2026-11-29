if __package__:
    from ._geometry import geometry, main, phrase
else:
    from _geometry import geometry, main, phrase


def run(model, image, description, *, max_new_tokens=None):
    prompt = f"How many {phrase(description)} in the image?"
    return geometry(model, image, prompt, kind="point", count=True, max_new_tokens=max_new_tokens)


if __name__ == "__main__":
    main(run, "Count objects and return a point for each", default_description="limes")
