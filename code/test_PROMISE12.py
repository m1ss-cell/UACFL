import argparse
import os
import re

import h5py
import numpy as np
import torch
import torch.backends.cudnn as cudnn
from scipy.ndimage import binary_erosion, distance_transform_edt, zoom
from tqdm import tqdm

from networks.net_factory import uacfl_net
from utils.inference_postprocessing import keep_largest_components, predict_with_tta

try:
    from medpy import metric as medpy_metric
except ImportError:
    medpy_metric = None


CODE_DIR = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser()
parser.add_argument(
    "--root_path",
    type=str,
    default=os.path.join(CODE_DIR, "data", "PROMISE"),
    help="PROMISE12 dataset path",
)
parser.add_argument("--exp", type=str, default="UACFL", help="experiment name")
parser.add_argument("--model", type=str, default="unet", help="model name")
parser.add_argument(
    "--implementation_scheme",
    type=int,
    default=2,
    choices=[1, 2],
    help="1: current MFSE implementation; 2: paper SSFM and HF-UASR",
)
parser.add_argument("--num_classes", type=int, default=2, help="background + prostate")
parser.add_argument(
    "--labelnum",
    type=int,
    default=7,
    help="number of labeled training cases (4 is about 10%%, 7 is 20%%)",
)
parser.add_argument(
    "--stage_name", type=str, default="self_train", choices=["self_train", "pre_train"]
)
parser.add_argument("--use_wavelet", type=int, default=1, choices=[0, 1])
parser.add_argument("--gpu", type=str, default="0", help="GPU id")


def calculate_metric_per_case(prediction, target, voxel_spacing=None):
    prediction = prediction.astype(bool)
    target = target.astype(bool)
    if not prediction.any() and not target.any():
        return np.asarray([1.0, 1.0, 0.0, 0.0], dtype=np.float64)
    if not prediction.any() or not target.any():
        return np.asarray([0.0, 0.0, np.nan, np.nan], dtype=np.float64)

    intersection = np.logical_and(prediction, target).sum()
    dice = 2.0 * intersection / (prediction.sum() + target.sum())
    jaccard = intersection / np.logical_or(prediction, target).sum()
    if medpy_metric is not None:
        kwargs = {}
        if voxel_spacing is not None:
            kwargs["voxelspacing"] = voxel_spacing
        hd95 = medpy_metric.binary.hd95(prediction, target, **kwargs)
        asd = medpy_metric.binary.asd(prediction, target, **kwargs)
    else:
        hd95, asd = _surface_distance_metrics(
            prediction, target, voxel_spacing=voxel_spacing
        )
    return np.asarray([dice, jaccard, hd95, asd], dtype=np.float64)


def _surface_distance_metrics(prediction, target, voxel_spacing=None):
    """SciPy fallback matching the usual symmetric surface-distance definition."""
    sampling = voxel_spacing if voxel_spacing is not None else 1.0
    structure = np.ones((3,) * prediction.ndim, dtype=bool)
    prediction_surface = prediction ^ binary_erosion(
        prediction, structure=structure, border_value=0
    )
    target_surface = target ^ binary_erosion(
        target, structure=structure, border_value=0
    )
    distance_to_target = distance_transform_edt(~target_surface, sampling=sampling)
    distance_to_prediction = distance_transform_edt(
        ~prediction_surface, sampling=sampling
    )
    prediction_distances = distance_to_target[prediction_surface]
    target_distances = distance_to_prediction[target_surface]
    all_distances = np.concatenate([prediction_distances, target_distances])
    return float(np.percentile(all_distances, 95)), float(all_distances.mean())


def _read_spacing_zyx(h5_file):
    """Read optional spacing metadata; old processed files simply return None."""
    if "spacing_zyx" in h5_file:
        return tuple(float(value) for value in h5_file["spacing_zyx"][:])
    if "spacing_xyz" in h5_file:
        return tuple(float(value) for value in h5_file["spacing_xyz"][:][::-1])
    return None


def test_single_volume(case, net, flags):
    volume_path = os.path.join(flags.root_path, "data", "{}.h5".format(case))
    with h5py.File(volume_path, "r") as h5_file:
        image = h5_file["image"][:]
        target = h5_file["label"][:]
        voxel_spacing = _read_spacing_zyx(h5_file)

    prediction = np.zeros_like(target, dtype=np.uint8)
    device = next(net.parameters()).device
    net.eval()

    for slice_index in range(image.shape[0]):
        image_slice = image[slice_index]
        original_size = image_slice.shape
        resized_slice = zoom(
            image_slice,
            (256.0 / original_size[0], 256.0 / original_size[1]),
            order=3,
        )
        network_input = (
            torch.from_numpy(resized_slice)
            .unsqueeze(0)
            .unsqueeze(0)
            .float()
            .to(device)
        )

        prediction[slice_index] = predict_with_tta(
            net, network_input, original_size
        )[0].cpu().numpy()

    prediction = keep_largest_components(prediction, num_classes=2, connectivity=1)
    return calculate_metric_per_case(prediction == 1, target == 1, voxel_spacing)


def _find_checkpoint(snapshot_path, model_name):
    best_path = os.path.join(snapshot_path, "{}_best_model.pth".format(model_name))
    if os.path.exists(best_path):
        return best_path
    if not os.path.isdir(snapshot_path):
        return best_path

    checkpoint_files = [
        name for name in os.listdir(snapshot_path) if name.endswith(".pth")
    ]

    def iteration_number(filename):
        match = re.search(r"iter_(\d+)", filename)
        return int(match.group(1)) if match else -1

    if checkpoint_files:
        return os.path.join(snapshot_path, max(checkpoint_files, key=iteration_number))
    return best_path


def inference(flags):
    if flags.num_classes != 2:
        raise ValueError("PROMISE12 is binary: --num_classes must be 2.")
    os.environ["CUDA_VISIBLE_DEVICES"] = flags.gpu
    if not torch.cuda.is_available():
        raise RuntimeError("PROMISE12 evaluation requires a CUDA-enabled PyTorch environment.")

    with open(os.path.join(flags.root_path, "test.list"), "r") as list_file:
        case_list = sorted(
            line.strip().split(".")[0] for line in list_file if line.strip()
        )
    if not case_list:
        raise RuntimeError("No test cases found in test.list")

    experiment_name = (
        flags.exp
        if flags.implementation_scheme == 1
        else "{}_scheme2".format(flags.exp)
    )
    experiment_dir = os.path.join(
        CODE_DIR,
        "model",
        "UACFL",
        "PROMISE12_{}_{}_labeled".format(experiment_name, flags.labelnum),
    )
    snapshot_path = os.path.join(experiment_dir, flags.stage_name)
    checkpoint_path = _find_checkpoint(snapshot_path, flags.model)
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError("Model checkpoint not found: {}".format(checkpoint_path))

    net = uacfl_net(
        in_chns=1,
        class_num=flags.num_classes,
        use_wavelet=flags.use_wavelet == 1,
        implementation_scheme=flags.implementation_scheme,
    )
    state_dict = torch.load(checkpoint_path, map_location="cuda")
    if isinstance(state_dict, dict) and "net" in state_dict:
        state_dict = state_dict["net"]
    net.load_state_dict(state_dict)
    net.eval()

    print("Loaded model from {}".format(checkpoint_path))
    if flags.implementation_scheme == 1:
        print("Scheme 1 MFSE: kernels=(3, 5, 7)")
    else:
        print(
            "Scheme 2 SSFM: levels=(1, 2, 3), dilations=(1, 2, 4), "
            "filter=cubic B-spline Starlet"
        )
    print("PROMISE12 inference with 3-way TTA, probability interpolation and 3D LCC")

    case_metrics = []
    for case in tqdm(case_list):
        case_metric = test_single_volume(case, net, flags)
        case_metrics.append(case_metric)
        print(
            "{}: Dice={:.4f}, JC={:.4f}, HD95={:.4f}, ASD={:.4f}".format(
                case, *case_metric
            )
        )

    case_metrics = np.asarray(case_metrics)
    average_metric = np.nanmean(case_metrics, axis=0)
    result_path = os.path.join(experiment_dir, "performance_PROMISE12.txt")
    with open(result_path, "w", encoding="utf-8") as result_file:
        result_file.write("Dataset: PROMISE12\n")
        result_file.write("Implementation scheme: {}\n".format(flags.implementation_scheme))
        result_file.write("Labeled training cases: {}\n".format(flags.labelnum))
        result_file.write("Stage: {}\n".format(flags.stage_name))
        result_file.write("Checkpoint: {}\n".format(checkpoint_path))
        result_file.write("Probability interpolation: True\n")
        result_file.write("3D LCC: True\n")
        result_file.write("TTA: True\n\n")
        for case, values in zip(case_list, case_metrics):
            result_file.write(
                "{}: Dice={:.4f}, JC={:.4f}, HD95={:.4f}, ASD={:.4f}\n".format(
                    case, *values
                )
            )
        result_file.write(
            "\nAverage: Dice={:.4f}, JC={:.4f}, HD95={:.4f}, ASD={:.4f}\n".format(
                *average_metric
            )
        )
    return average_metric, result_path


if __name__ == "__main__":
    FLAGS = parser.parse_args()
    torch.manual_seed(1337)
    torch.cuda.manual_seed_all(1337)
    cudnn.benchmark = False
    cudnn.deterministic = True

    metrics, saved_result_path = inference(FLAGS)
    print("=" * 60)
    print(
        "PROMISE12 prostate - Dice: {:.4f}, JC: {:.4f}, "
        "HD95: {:.4f}, ASD: {:.4f}".format(*metrics)
    )
    print("Results saved to {}".format(saved_result_path))
    print("=" * 60)
