if __package__:
    from ._pixels import main, pixels
else:
    from _pixels import main, pixels


def run(model, image, description, *, max_new_tokens=None):
    return pixels(model, image, description, threshold=True, max_new_tokens=max_new_tokens)


if __name__ == "__main__":
    main(run, "Segment an object described by text", default_description="apple", default_output="mask.png")
