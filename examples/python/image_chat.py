import argparse

from pandora_wevisone_vl_4b import LanguageModel

DEFAULT_MODEL_DIR = "models"
DEFAULT_IMAGE = "examples/assets/sample.png"
DEFAULT_INSTRUCTION = "Describe this image."


def main():
    parser = argparse.ArgumentParser(description="Ask WeVisOne about a local image")
    parser.add_argument("model_dir", nargs="?", default=DEFAULT_MODEL_DIR)
    parser.add_argument("image", nargs="?", default=DEFAULT_IMAGE)
    parser.add_argument("instruction", nargs="?", default=DEFAULT_INSTRUCTION)
    args = parser.parse_args()
    message = {"role": "user", "content": [
        {"type": "image", "image": args.image},
        {"type": "text", "text": args.instruction},
    ]}
    with LanguageModel.from_pretrained(args.model_dir) as model:
        print(model.generate([message]).text)


if __name__ == "__main__":
    main()
