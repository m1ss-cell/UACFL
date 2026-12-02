"""Convert ACDC NIfTI volumes into per-slice HDF5 files."""

import argparse
from pathlib import Path

import h5py
import numpy as np
import SimpleITK as sitk


DEFAULT_DATASET_ROOT = Path(__file__).resolve().parents[1] / "data" / "ACDC"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image_dir",
        type=Path,
        default=DEFAULT_DATASET_ROOT / "image",
        help="directory containing ACDC image volumes (*.nii.gz)",
    )
    parser.add_argument(
        "--label_dir",
        type=Path,
        default=DEFAULT_DATASET_ROOT / "label",
        help="directory containing matching *_gt.nii.gz labels",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=DEFAULT_DATASET_ROOT / "data" / "slices",
        help="directory for generated HDF5 slices",
    )
    return parser.parse_args()


def convert_dataset(image_dir: Path, label_dir: Path, output_dir: Path) -> int:
    image_paths = sorted(image_dir.glob("*.nii.gz"))
    if not image_paths:
        raise FileNotFoundError(f"No .nii.gz images found in {image_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    slice_num = 0

    for image_path in image_paths:
        case_name = image_path.name.removesuffix(".nii.gz")
        label_path = label_dir / f"{case_name}_gt.nii.gz"
        if not label_path.exists():
            print(f"Skipping {case_name}: label not found")
            continue

        image = sitk.GetArrayFromImage(sitk.ReadImage(str(image_path)))
        label = sitk.GetArrayFromImage(sitk.ReadImage(str(label_path)))
        if image.shape != label.shape:
            raise ValueError(
                f"Shape mismatch for {case_name}: image={image.shape}, label={label.shape}"
            )

        image_min, image_max = float(image.min()), float(image.max())
        if image_max > image_min:
            image = (image - image_min) / (image_max - image_min)
        else:
            image = np.zeros_like(image, dtype=np.float32)
        image = image.astype(np.float32)

        for slice_index in range(image.shape[0]):
            output_path = output_dir / f"{case_name}_slice_{slice_index}.h5"
            with h5py.File(output_path, "w") as h5_file:
                h5_file.create_dataset(
                    "image", data=image[slice_index], compression="gzip"
                )
                h5_file.create_dataset(
                    "label", data=label[slice_index], compression="gzip"
                )
            slice_num += 1

    return slice_num


if __name__ == "__main__":
    args = parse_args()
    converted_slices = convert_dataset(
        args.image_dir, args.label_dir, args.output_dir
    )
    print(f"Converted {converted_slices} ACDC slices")
