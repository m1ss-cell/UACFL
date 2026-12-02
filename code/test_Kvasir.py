import argparse
import json
import os
import re
import warnings

import h5py
import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn.functional as F
from scipy.ndimage import binary_erosion, distance_transform_edt
from tqdm import tqdm

from dataloaders.kvasir_dataset import normalize_kvasir_rgb, prepare_rgb_image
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
    default=os.path.join(CODE_DIR, "data", "Kvasir"),
    help="Kvasir-SEG processed H5 dataset path",
)
parser.add_argument("--exp", type=str, default="UACFLnew2")
parser.add_argument("--model", type=str, default="unet")
parser.add_argument(
    "--implementation_scheme",
    type=int,
    default=2,
    choices=[1, 2],
    help="1: current MFSE implementation; 2: paper SSFM and HF-UASR",
)
parser.add_argument("--num_classes", type=int, default=2)
parser.add_argument("--labelnum", type=int, default=80)
parser.add_argument(
    "--stage_name", type=str, default="self_train", choices=["self_train", "pre_train"]
)
parser.add_argument(
    "--patch_size",
    type=int,
    nargs=2,
    default=[256, 256],
    metavar=("HEIGHT", "WIDTH"),
)
parser.add_argument("--use_wavelet", type=int, default=1, choices=[0, 1])
parser.add_argument("--gpu", type=str, default="0")
parser.add_argument(
    "--auto_detect",
    type=int,
    default=1,
    choices=[0, 1],
    help="auto-detect implementation_scheme/use_wavelet from training args.json snapshot; "
         "will only override explicitly if CLI flags kept their defaults",
)
parser.add_argument(
    "--tag",
    type=str,
    default="",
    help="optional suffix for the performance file to distinguish evaluation runs",
)


def _surface_distances(prediction, target):
    structure = np.ones((3, 3), dtype=bool)
    prediction_surface = prediction ^ binary_erosion(
        prediction, structure=structure, border_value=0
    )
    target_surface = target ^ binary_erosion(
        target, structure=structure, border_value=0
    )
    distance_to_target = distance_transform_edt(~target_surface)
    distance_to_prediction = distance_transform_edt(~prediction_surface)
    return np.concatenate(
        [
            distance_to_target[prediction_surface],
            distance_to_prediction[target_surface],
        ]
    )


def calculate_metrics(prediction, target):
    prediction = prediction.astype(bool)
    target = target.astype(bool)
    if not prediction.any() and not target.any():
        return np.asarray([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    if not prediction.any() or not target.any():
        mae = np.abs(prediction.astype(np.float32) - target).mean()
        return np.asarray([0.0, 0.0, 0.0, 0.0, np.nan, np.nan, mae])

    true_positive = np.logical_and(prediction, target).sum()
    false_positive = np.logical_and(prediction, ~target).sum()
    false_negative = np.logical_and(~prediction, target).sum()
    dice = 2.0 * true_positive / (prediction.sum() + target.sum())
    iou = true_positive / np.logical_or(prediction, target).sum()
    precision = true_positive / (true_positive + false_positive)
    recall = true_positive / (true_positive + false_negative)
    if medpy_metric is not None:
        hd95 = medpy_metric.binary.hd95(prediction, target)
        asd = medpy_metric.binary.asd(prediction, target)
    else:
        distances = _surface_distances(prediction, target)
        hd95 = float(np.percentile(distances, 95))
        asd = float(distances.mean())
    mae = np.abs(prediction.astype(np.float32) - target).mean()
    return np.asarray([dice, iou, precision, recall, hd95, asd, mae])


def test_single_image(sample_name, net, flags):
    h5_path = os.path.join(flags.root_path, "data", "{}.h5".format(sample_name))
    with h5py.File(h5_path, "r") as h5_file:
        image = prepare_rgb_image(h5_file["image"][:])
        target = (h5_file["label"][:] > 0).astype(np.uint8)

    original_size = target.shape
    image_tensor = torch.from_numpy(image).unsqueeze(0)
    if tuple(image.shape[1:]) != tuple(flags.patch_size):
        image_tensor = F.interpolate(
            image_tensor,
            size=tuple(flags.patch_size),
            mode="bilinear",
            align_corners=False,
        )
    image_tensor = torch.from_numpy(
        normalize_kvasir_rgb(image_tensor[0].numpy())
    ).unsqueeze(0).float().cuda()

    prediction = predict_with_tta(net, image_tensor, original_size)[0].cpu().numpy()
    prediction = prediction.astype(np.uint8)
    prediction = keep_largest_components(prediction, num_classes=2, connectivity=1)
    return calculate_metrics(prediction, target)


def _find_checkpoint(snapshot_path, model_name):
    best_path = os.path.join(snapshot_path, "{}_best_model.pth".format(model_name))
    if os.path.exists(best_path):
        return best_path
    if not os.path.isdir(snapshot_path):
        return best_path
    candidates = [name for name in os.listdir(snapshot_path) if name.endswith(".pth")]

    def iteration_number(filename):
        match = re.search(r"iter_(\d+)", filename)
        return int(match.group(1)) if match else -1

    if candidates:
        return os.path.join(snapshot_path, max(candidates, key=iteration_number))
    return best_path


def _load_training_args(snapshot_stage_dir):
    """尝试读回训练时保存的 args.json，用于自检配置一致性。"""
    args_json = os.path.join(snapshot_stage_dir, "code_snapshot", "args.json")
    if not os.path.exists(args_json):
        return None
    try:
        with open(args_json, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        warnings.warn(
            "Failed to parse training args snapshot {}: {}".format(args_json, exc)
        )
        return None


def _reconcile_with_training_args(flags, parser_defaults, training_args):
    """若 args.json 存在，则用它对关键字段做自检。

    规则：
    - implementation_scheme / use_wavelet：如果 CLI 用户"仍是默认值"，则用
      训练时的记录覆盖；如果用户已显式指定，则只校验并在不一致时警告。
    - 其他 UACFL 训练侧参数 (freq_branch_mode, uasr_*) 在推理路径上不生效，
      仅打印出来，方便你复核。
    """
    if training_args is None:
        return

    def _maybe_override(name, cli_value):
        default = parser_defaults.get(name)
        train_value = training_args.get(name)
        if train_value is None:
            return cli_value
        if cli_value == default and train_value != default:
            print(
                "[auto_detect] Overriding --{} from CLI default {} to training-time {}"
                .format(name, default, train_value)
            )
            return train_value
        if cli_value != train_value:
            warnings.warn(
                "CLI --{}={} disagrees with training args.json {}. "
                "Continuing with CLI value; make sure this is intentional."
                .format(name, cli_value, train_value)
            )
        return cli_value

    flags.implementation_scheme = int(
        _maybe_override("implementation_scheme", flags.implementation_scheme)
    )
    flags.use_wavelet = int(_maybe_override("use_wavelet", flags.use_wavelet))


def inference(flags):
    if flags.num_classes != 2:
        raise ValueError("Kvasir polyp segmentation is binary: --num_classes must be 2.")
    os.environ["CUDA_VISIBLE_DEVICES"] = flags.gpu
    if not torch.cuda.is_available():
        raise RuntimeError("Kvasir evaluation requires a CUDA-enabled PyTorch environment.")

    list_path = os.path.join(flags.root_path, "test.txt")
    with open(list_path, "r", encoding="utf-8") as list_file:
        sample_list = [
            line.strip().removesuffix(".h5") for line in list_file if line.strip()
        ]

    # ------------------------------------------------------------------
    # 第一步：先按 CLI 里给的 implementation_scheme 找出实验目录，
    # 再读 args.json 做自检与可选覆盖。auto_detect 关闭时跳过。
    # ------------------------------------------------------------------
    def _experiment_dir(scheme):
        experiment_name = flags.exp if scheme == 1 else "{}_scheme2".format(flags.exp)
        return os.path.join(
            CODE_DIR,
            "model",
            "UACFL",
            "Kvasir_{}_{}_labeled".format(experiment_name, flags.labelnum),
        )

    experiment_dir = _experiment_dir(flags.implementation_scheme)

    if flags.auto_detect == 1:
        training_args = _load_training_args(
            os.path.join(experiment_dir, flags.stage_name)
        )
        # 有时用户想测方案 2 但忘了传 --implementation_scheme 2，实验目录会指错。
        # 简单兜底：CLI 目录里没有 args.json 时，回退去试另一 scheme 的目录。
        if training_args is None:
            alt_dir = _experiment_dir(3 - flags.implementation_scheme)
            alt_args = _load_training_args(os.path.join(alt_dir, flags.stage_name))
            if alt_args is not None:
                print(
                    "[auto_detect] No args.json under {} but found one under {}"
                    .format(experiment_dir, alt_dir)
                )
                training_args = alt_args
                experiment_dir = alt_dir
        _reconcile_with_training_args(
            flags, PARSER_DEFAULTS, training_args
        )
        # 修改 implementation_scheme 后重新计算 experiment_dir，防止后面找错 ckpt。
        experiment_dir = _experiment_dir(flags.implementation_scheme)
    else:
        training_args = None

    checkpoint_path = _find_checkpoint(
        os.path.join(experiment_dir, flags.stage_name), flags.model
    )
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError("Model checkpoint not found: {}".format(checkpoint_path))

    net = uacfl_net(
        in_chns=3,
        class_num=2,
        use_wavelet=flags.use_wavelet == 1,
        implementation_scheme=flags.implementation_scheme,
    )
    state_dict = torch.load(checkpoint_path, map_location="cuda")
    if isinstance(state_dict, dict) and "net" in state_dict:
        state_dict = state_dict["net"]
    # strict=True 是默认；starlet_kernel 是 non-persistent buffer，state_dict 里没有，
    # 但不会导致 missing key（因为 register_buffer(persistent=False)）。
    net.load_state_dict(state_dict)
    net.eval()

    print("Loaded model from {}".format(checkpoint_path))
    if flags.implementation_scheme == 1:
        print("Scheme 1 MFSE on RGB channels: kernels=(3, 5, 7)")
    else:
        print(
            "Scheme 2 SSFM on RGB channels: levels=(1, 2, 3), "
            "dilations=(1, 2, 4), filter=cubic B-spline Starlet"
        )
    if training_args is not None:
        tr_info = {
            k: training_args.get(k)
            for k in (
                "implementation_scheme",
                "use_wavelet" if "use_wavelet" in training_args else None,
                "freq_branch_mode",
                "wavelet_weight",
                "cmc_weight",
                "polyp_class_weight",
                "plabel_min_cc",
                "uasr_tau0",
                "uasr_kappa",
                "uasr_temperature",
                "labelnum",
            )
            if k is not None and k in training_args
        }
        print("Training-time config: {}".format(tr_info))
    print("Kvasir inference with 3-way TTA, probability interpolation and 2D LCC")

    all_metrics = []
    for sample_name in tqdm(sample_list):
        all_metrics.append(test_single_image(sample_name, net, flags))
    all_metrics = np.asarray(all_metrics)
    average = np.nanmean(all_metrics, axis=0)

    metric_names = ("Dice", "IoU", "Precision", "Recall", "HD95", "ASD", "MAE")
    suffix = "_tta1_lcc"
    if flags.tag:
        suffix += "_{}".format(flags.tag)
    result_path = os.path.join(experiment_dir, "performance_Kvasir{}.txt".format(suffix))
    with open(result_path, "w", encoding="utf-8") as result_file:
        result_file.write("Dataset: Kvasir-SEG\n")
        result_file.write("Implementation scheme: {}\n".format(
            flags.implementation_scheme
        ))
        result_file.write("Labeled training images: {}\n".format(flags.labelnum))
        result_file.write("Checkpoint: {}\n".format(checkpoint_path))
        result_file.write("2D LCC: True\n")
        result_file.write("TTA: 1\n")
        if training_args is not None:
            result_file.write("Training-time config: {}\n".format(json.dumps(tr_info)))
        result_file.write("\n")
        for sample_name, values in zip(sample_list, all_metrics):
            result_file.write(
                "{}: {}\n".format(
                    sample_name,
                    ", ".join(
                        "{}={:.4f}".format(name, value)
                        for name, value in zip(metric_names, values)
                    ),
                )
            )
        result_file.write(
            "\nAverage: {}\n".format(
                ", ".join(
                    "{}={:.4f}".format(name, value)
                    for name, value in zip(metric_names, average)
                )
            )
        )
    return average, result_path


# 提前 snapshot 一份 CLI 默认值，供 auto_detect 逻辑判断"用户是否显式指定"。
PARSER_DEFAULTS = {a.dest: a.default for a in parser._actions if a.dest != "help"}


if __name__ == "__main__":
    FLAGS = parser.parse_args()
    torch.manual_seed(1337)
    torch.cuda.manual_seed_all(1337)
    cudnn.benchmark = False
    cudnn.deterministic = True

    average_metrics, saved_result_path = inference(FLAGS)
    print("=" * 70)
    print(
        "Kvasir-SEG - Dice={:.4f}, IoU={:.4f}, Precision={:.4f}, "
        "Recall={:.4f}, HD95={:.4f}, ASD={:.4f}, MAE={:.4f}".format(
            *average_metrics
        )
    )
    print("Results saved to {}".format(saved_result_path))
    print("=" * 70)
