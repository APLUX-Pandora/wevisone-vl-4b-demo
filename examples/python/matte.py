if __package__:
    from ._pixels import main, pixels
else:
    from _pixels import main, pixels


def run(model, image, description, *, max_new_tokens=None):
    return pixels(model, image, description, max_new_tokens=max_new_tokens)


if __name__ == "__main__":
    main(
        run, "Estimate the alpha matte of an object described by text",
        matting=True, default_description="apple", default_output="alpha.png",
    )
