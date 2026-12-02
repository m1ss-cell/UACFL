import os
import random

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


KVASIR_RGB_MEAN = np.asarray(
    [0.55667674, 0.32089339, 0.23533928], dtype=np.float32
).reshape(3, 1, 1)
KVASIR_RGB_STD = np.asarray(
    [0.31996198, 0.22223419, 0.18774368], dtype=np.float32
).reshape(3, 1, 1)


def prepare_rgb_image(image):
    """Convert uint8/HWC or float/CHW input to RGB float32 in [0, 1]."""
    image = np.asarray(image)
    if image.ndim != 3:
        raise ValueError("Kvasir image must be 3-D, got shape {}".format(image.shape))
    if image.shape[0] == 3:
        image = image.astype(np.float32)
    elif image.shape[-1] == 3:
        image = image.transpose(2, 0, 1).astype(np.float32)
    else:
        raise ValueError("Kvasir image must have exactly three RGB channels.")
    if image.max() > 1.0:
        image /= 255.0
    return np.clip(image, 0.0, 1.0)


def normalize_kvasir_rgb(image):
    return (image - KVASIR_RGB_MEAN) / KVASIR_RGB_STD


def resize_image_and_mask(image, mask, output_size):
    height, width = int(output_size[0]), int(output_size[1])
    image_tensor = torch.from_numpy(np.ascontiguousarray(image)).unsqueeze(0)
    mask_tensor = (
        torch.from_numpy(np.ascontiguousarray(mask).astype(np.float32))
        .unsqueeze(0)
        .unsqueeze(0)
    )
    image_tensor = F.interpolate(
        image_tensor, size=(height, width), mode="bilinear", align_corners=False
    )[0]
    mask_tensor = F.interpolate(mask_tensor, size=(height, width), mode="nearest")[0, 0]
    return image_tensor.numpy(), mask_tensor.numpy().astype(np.uint8)


def _spatial_augmentation(image, mask):
    if random.random() < 0.5:
        image = np.flip(image, axis=2)
        mask = np.flip(mask, axis=1)
    if random.random() < 0.5:
        image = np.flip(image, axis=1)
        mask = np.flip(mask, axis=0)
    rotation = random.randint(0, 3)
    if rotation:
        image = np.rot90(image, rotation, axes=(1, 2))
        mask = np.rot90(mask, rotation, axes=(0, 1))
    return np.ascontiguousarray(image), np.ascontiguousarray(mask)


def _color_augmentation(image):
    """Mild endoscopy-specific photometric jitter without changing the mask."""
    if random.random() < 0.8:
        contrast = random.uniform(0.85, 1.15)
        brightness = random.uniform(-0.08, 0.08)
        channel_scale = np.asarray(
            [random.uniform(0.9, 1.1) for _ in range(3)], dtype=np.float32
        ).reshape(3, 1, 1)
        image = (image - 0.5) * contrast + 0.5 + brightness
        image = image * channel_scale
    if random.random() < 0.3:
        gamma = random.uniform(0.85, 1.15)
        image = np.power(np.clip(image, 0.0, 1.0), gamma)
    return np.clip(image, 0.0, 1.0)


class KvasirDataset(Dataset):
    """RGB Kvasir-SEG H5 dataset with image-level train/val/test lists."""

    def __init__(
        self,
        base_dir,
        split="train",
        output_size=(256, 256),
        augment=False,
        normalize=True,
    ):
        if split not in ("train", "val", "test"):
            raise ValueError("split must be train, val or test")
        self.base_dir = base_dir
        self.split = split
        self.output_size = tuple(output_size)
        self.augment = bool(augment)
        self.normalize = bool(normalize)
        list_path = os.path.join(base_dir, "{}.txt".format(split))
        with open(list_path, "r", encoding="utf-8") as list_file:
            self.sample_list = [
                line.strip().removesuffix(".h5")
                for line in list_file
                if line.strip()
            ]
        if not self.sample_list:
            raise RuntimeError("No samples found in {}".format(list_path))
        print("Kvasir {}: {} images".format(split, len(self.sample_list)))

    def __len__(self):
        return len(self.sample_list)

    def __getitem__(self, index):
        sample_name = self.sample_list[index]
        h5_path = os.path.join(self.base_dir, "data", "{}.h5".format(sample_name))
        with h5py.File(h5_path, "r") as h5_file:
            image = prepare_rgb_image(h5_file["image"][:])
            mask = (h5_file["label"][:] > 0).astype(np.uint8)
        original_size = mask.shape

        if self.augment:
            image, mask = _spatial_augmentation(image, mask)
            image = _color_augmentation(image)
        if image.shape[1:] != self.output_size:
            image, mask = resize_image_and_mask(image, mask, self.output_size)
        if self.normalize:
            image = normalize_kvasir_rgb(image)

        return {
            "image": torch.from_numpy(np.ascontiguousarray(image)).float(),
            "label": torch.from_numpy(np.ascontiguousarray(mask)).long(),
            "case": sample_name,
            "original_size": torch.as_tensor(original_size, dtype=torch.int64),
        }
