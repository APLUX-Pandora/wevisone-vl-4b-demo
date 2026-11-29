if __package__:
    from ._geometry import geometry, main, phrase
else:
    from _geometry import geometry, main, phrase


def run(model, image, description, *, max_new_tokens=None):
    target = phrase(description)
    if target[-1] not in ".?!":
        target += "."
    prompt = f"Locate the instances that match the following description: {target}"
    return geometry(model, image, prompt, kind="box", single=True, max_new_tokens=max_new_tokens)


if __name__ == "__main__":
    main(run, "Locate a described instance with a box", default_description="apple")
