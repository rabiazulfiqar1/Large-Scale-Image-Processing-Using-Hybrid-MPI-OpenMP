
import argparse
from PIL import Image
from pathlib import Path

# Disable Pillow's default pixel limit.
# Only do this for trusted images.
Image.MAX_IMAGE_PIXELS = None

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ORIGINAL_DIR = PROJECT_ROOT / "images" / "original"
CONVERTED_DIR = PROJECT_ROOT / "images" / "converted"
RECONVERTED_DIR = PROJECT_ROOT / "images" / "reconverted"


def convert_images(input_dir, output_dir, extensions, output_suffix, output_format):
    output_dir.mkdir(parents=True, exist_ok=True)

    image_files = sorted(
        file for file in input_dir.iterdir()
        if file.is_file() and file.suffix.lower() in extensions
    )

    if not image_files:
        print(f"No {', '.join(extensions)} images found in {input_dir}")

    for file_path in image_files:
        output_path = output_dir / f"{file_path.stem}{output_suffix}"
        convert_image(file_path, output_path, output_format)


def convert_image(file_path, output_path, output_format):
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        print(f"\nProcessing: {file_path.name}")

        with Image.open(file_path) as img:
            print(f"Original dimensions: {img.width} x {img.height}")
            print(f"Total pixels: {img.width * img.height:,}")

            rgb_image = img.convert("RGB")
            rgb_image.save(output_path, format=output_format)
            rgb_image.close()

            print(f"Successfully saved: {output_path}")
            print(f"Output size: {output_path.stat().st_size / (1024**3):.2f} GB")

    except (OSError, ValueError) as e:
        print(f"Failed: {file_path.name}: {e}")


def main():
    parser = argparse.ArgumentParser(description="Convert JPG and PPM images.")
    parser.add_argument(
        "direction",
        nargs="?",
        choices=("jpg-to-ppm", "ppm-to-jpg"),
        default="jpg-to-ppm",
        help="conversion direction (default: jpg-to-ppm)",
    )
    parser.add_argument(
        "--input",
        type=Path,
        help="full path to one image; without it, convert the default input folder",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="full output file path (requires --input)",
    )
    args = parser.parse_args()

    if args.direction == "jpg-to-ppm":
        input_dir = ORIGINAL_DIR
        output_dir = CONVERTED_DIR
        extensions = (".jpg", ".jpeg")
        output_suffix = ".ppm"
        output_format = "PPM"
        output_extensions = (".ppm",)
    else:
        input_dir = CONVERTED_DIR
        output_dir = RECONVERTED_DIR
        extensions = (".ppm",)
        output_suffix = ".jpg"
        output_format = "JPEG"
        output_extensions = (".jpg", ".jpeg")

    if args.input:
        if not args.input.is_file():
            parser.error(f"input file does not exist: {args.input}")
        if args.input.suffix.lower() not in extensions:
            parser.error(
                f"{args.direction} does not accept {args.input.suffix or 'extensionless'} files"
            )
        if args.output and args.output.suffix.lower() not in output_extensions:
            parser.error(
                f"{args.direction} output must use one of: {', '.join(output_extensions)}"
            )

        output_path = args.output or output_dir / f"{args.input.stem}{output_suffix}"
        convert_image(args.input, output_path, output_format)
    else:
        if args.output:
            parser.error("--output requires --input")
        convert_images(input_dir, output_dir, extensions, output_suffix, output_format)

    print("\nConversion completed!")


if __name__ == "__main__":
    main()
