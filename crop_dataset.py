import glob
import os
from pathlib import Path
import cv2


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT_DIR = BASE_DIR / "dataset"
DEFAULT_OUTPUT_DIR = BASE_DIR / "dataset_cropped"


def crop_dataset(input_dir=None, output_dir=None, overwrite=False):
    """
    Center-crop eye images from input dataset directory to output directory.
    Uses portable relative paths derived from the script location.
    Does not overwrite existing files unless overwrite=True.
    """
    input_path = Path(input_dir) if input_dir else DEFAULT_INPUT_DIR
    output_path = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input dataset directory not found at: {input_path}. "
            "Please ensure the 'dataset' directory exists in the project root."
        )

    output_path.mkdir(parents=True, exist_ok=True)
    processed_count = 0
    skipped_count = 0

    for class_name in ["cataract", "normal"]:
        class_in_dir = input_path / class_name
        class_out_dir = output_path / class_name

        if not class_in_dir.exists():
            print(f"[WARNING] Class directory missing: {class_in_dir}")
            continue

        class_out_dir.mkdir(parents=True, exist_ok=True)

        for img_path_str in glob.glob(str(class_in_dir / "*.*")):
            img_path = Path(img_path_str)
            out_file = class_out_dir / img_path.name

            if out_file.exists() and not overwrite:
                skipped_count += 1
                continue

            img = cv2.imread(str(img_path))
            if img is None:
                continue

            orig_h, orig_w = img.shape[:2]
            crop_size = int(min(orig_h, orig_w) * 0.6)
            start_y = (orig_h - crop_size) // 2
            start_x = (orig_w - crop_size) // 2

            cropped = img[start_y:start_y + crop_size, start_x:start_x + crop_size]
            cv2.imwrite(str(out_file), cropped)
            processed_count += 1

    print(f"Cropping finished: {processed_count} processed, {skipped_count} existing skipped.")
    return processed_count, skipped_count


if __name__ == "__main__":
    crop_dataset()
