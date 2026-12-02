import numpy as np
import torch
import torch.nn.functional as F
from skimage.measure import label


def _forward_probability(net, image):
    logits = net(image)
    if isinstance(logits, tuple):
        logits = logits[0]
    return F.softmax(logits, dim=1)


@torch.no_grad()
def predict_with_tta(net, image, output_size):
    """Average three aligned probability maps and resize them before argmax."""
    probability = _forward_probability(net, image)
    for dims in ((-1,), (-2,)):
        flipped_image = torch.flip(image, dims=dims)
        flipped_probability = _forward_probability(net, flipped_image)
        probability += torch.flip(flipped_probability, dims=dims)

    resized_probability = F.interpolate(
        probability / 3.0, size=output_size, mode="bilinear", align_corners=False
    )
    return resized_probability.argmax(dim=1)


def keep_largest_components(prediction, num_classes, connectivity):
    """Keep the largest connected component for each foreground class."""
    result = np.zeros_like(prediction)
    for class_id in range(1, num_classes):
        class_mask = prediction == class_id
        if not class_mask.any():
            continue
        components = label(class_mask, connectivity=connectivity)
        counts = np.bincount(components[class_mask])
        largest_id = counts.argmax()
        result[components == largest_id] = class_id
    return result


def keep_largest_components_per_slice(prediction, num_classes):
    """Apply 8-connected component filtering to each slice independently."""
    result = np.zeros_like(prediction)
    for slice_index, prediction_slice in enumerate(prediction):
        result[slice_index] = keep_largest_components(
            prediction_slice, num_classes, connectivity=2
        )
    return result
