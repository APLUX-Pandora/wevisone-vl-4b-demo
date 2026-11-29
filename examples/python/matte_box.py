if __package__:
    from ._pixels import main, pixels
else:
    from _pixels import main, pixels


def run(model, image, description, *, box):
    return pixels(model, image, description, box=box)


if __name__ == "__main__":
    main(
        run, "Estimate the alpha matte inside a supplied box",
        given_box=True, matting=True, default_description="apple",
        default_output="alpha.png", default_box=[280.8, 312.32, 454.08, 490.24],
    )
