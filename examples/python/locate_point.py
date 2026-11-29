if __package__:
    from ._geometry import geometry, main, phrase
else:
    from _geometry import geometry, main, phrase


def run(model, image, description, *, max_new_tokens=None):
    prompt = f"point to: {phrase(description)}\nReturn a single point in <point><x><y></point> format."
    return geometry(model, image, prompt, kind="point", single=True, max_new_tokens=max_new_tokens)


if __name__ == "__main__":
    main(run, "Locate a described instance with a point", default_description="apple")
