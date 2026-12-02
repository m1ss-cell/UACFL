import argparse
import os
import re
import shutil
import h5py
import nibabel as nib
import numpy as np
import SimpleITK as sitk
import torch
import torch.backends.cudnn as cudnn
from medpy import metric
from scipy.ndimage import zoom
from tqdm import tqdm
from networks.net_factory import net_factory, uacfl_net
from utils.inference_postprocessing import keep_largest_components, predict_with_tta

CODE_DIR = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str, default=os.path.join(CODE_DIR, 'data', 'ACDC'),
                    help='ACDC dataset path')
parser.add_argument('--exp', type=str, default='UACFL_scheme2', help='experiment_name')
parser.add_argument('--model', type=str, default='unet', help='model_name')
parser.add_argument('--implementation_scheme', type=int, default=2, choices=[1, 2],
                    help='1: current implementation; 2: paper SSFM and HF-UASR')
parser.add_argument('--num_classes', type=int, default=4, help='output channel of network')
parser.add_argument('--labelnum', type=int, default=7, help='labeled data')
parser.add_argument('--stage_name', type=str, default='self_train', help='self_train or pre_train')
parser.add_argument('--use_wavelet', type=int, default=None, choices=[0, 1],
                    help='兼容旧参数：是否使用 wavelet/MFSE。若同时指定 use_mfse，则优先使用 use_mfse')
parser.add_argument('--use_bcp', '--BCP', dest='use_bcp', type=int, default=None, choices=[0, 1],
                    help='ablation flag for record only: BCP mixed-sample training')
parser.add_argument('--use_mfse', '--MFSE', dest='use_mfse', type=int, default=None, choices=[0, 1],
                    help='MFSE ablation switch: 0 tests plain uacfl_net, 1 tests uacfl_net(use_wavelet=True)')
parser.add_argument('--mfp_kernels', type=str, default='3,5,7',
                    help='comma-separated MFSE/MFP kernel sizes used by the checkpoint, e.g. "3,5,7"')
parser.add_argument('--use_acfc', '--ACFC', dest='use_acfc', type=int, default=None, choices=[0, 1],
                    help='ACFC ablation switch for record only: 0 disable module, 1 enable module')
parser.add_argument('--use_uasr', '--UASR', dest='use_uasr', type=int, default=None, choices=[0, 1],
                    help='UASR ablation switch for record only: 0 disable module, 1 enable module')
parser.add_argument('--gpu', type=str, default='0', help='GPU to use')


def _parse_mfp_kernels(s: str):
    kernels = []
    for item in str(s).replace(" ", "").split(","):
        if not item:
            continue
        k = int(item)
        if k <= 0 or k % 2 == 0:
            raise ValueError(f"--mfp_kernels only supports positive odd kernel sizes, got {k}")
        kernels.append(k)
    if len(kernels) == 0:
        raise ValueError("--mfp_kernels must contain at least one kernel size")
    return tuple(kernels)


def _load_state_dict_any(weight_path):
    state_dict = torch.load(weight_path, map_location='cpu')
    if isinstance(state_dict, dict) and 'net' in state_dict and isinstance(state_dict['net'], dict):
        return state_dict['net']
    if isinstance(state_dict, dict):
        return state_dict
    raise RuntimeError(f'Unknown checkpoint format: {weight_path}')


def _guess_use_mfse_from_state_dict(state_dict):
    return any('afm_gate' in key for key in state_dict.keys())


def _resolve_use_mfse(FLAGS, state_dict):
    if FLAGS.use_mfse is not None:
        return bool(int(FLAGS.use_mfse))
    if FLAGS.use_wavelet is not None:
        return bool(int(FLAGS.use_wavelet))
    return _guess_use_mfse_from_state_dict(state_dict)


def calculate_metric_percase(pred, gt):
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    pred_sum = pred.sum()
    gt_sum = gt.sum()
    if pred_sum == 0 and gt_sum == 0:
        return 1, 1, 0, 0
    if pred_sum == 0 or gt_sum == 0:
        return 0, 0, 0, 0
    dice = metric.binary.dc(pred, gt)
    jc = metric.binary.jc(pred, gt)
    asd = metric.binary.asd(pred, gt)
    hd95 = metric.binary.hd95(pred, gt)
    return dice, jc, hd95, asd


def test_single_volume(case, net, test_save_path, FLAGS):
    h5_path = FLAGS.root_path + "/data/{}.h5".format(case)
    try:
        h5f = h5py.File(h5_path, 'r')
    except OSError as e:
        raise OSError(
            "Failed to open ACDC h5 file for case '{}': {}\n"
            "The file may be corrupted or incompletely copied. "
            "Regenerate it from the original nii.gz file or recopy the dataset.".format(case, h5_path)
        ) from e
    image = h5f['image'][:]
    label = h5f['label'][:]
    prediction = np.zeros_like(label)

    net.eval()
    for ind in range(image.shape[0]):
        slice = image[ind, :, :]
        x, y = slice.shape[0], slice.shape[1]
        slice = zoom(slice, (256 / x, 256 / y), order=3)
        input = torch.from_numpy(slice).unsqueeze(0).unsqueeze(0).float().cuda()

        prediction[ind] = predict_with_tta(net, input, (x, y))[0].cpu().numpy()

    prediction = keep_largest_components(
        prediction, FLAGS.num_classes, connectivity=2
    )

    first_metric = calculate_metric_percase(prediction == 1, label == 1)
    second_metric = calculate_metric_percase(prediction == 2, label == 2)
    third_metric = calculate_metric_percase(prediction == 3, label == 3)
    
    return first_metric, second_metric, third_metric


def Inference_All(FLAGS):
    os.environ['CUDA_VISIBLE_DEVICES'] = FLAGS.gpu

    with open(FLAGS.root_path + '/test.list', 'r') as f:
        image_list = f.readlines()
    image_list = sorted([item.replace('\n', '').split(".")[0] for item in image_list])
    
    # 设定模型文件夹路径
    experiment_name = (
        FLAGS.exp if FLAGS.implementation_scheme == 1
        else "{}_scheme2".format(FLAGS.exp)
    )
    experiment_dir = os.path.join(
        CODE_DIR, "model", "UACFL",
        "ACDC_{}_{}_labeled".format(experiment_name, FLAGS.labelnum),
    )
    snapshot_path = os.path.join(experiment_dir, FLAGS.stage_name)
    test_save_path = os.path.join(experiment_dir, "{}_predictions".format(FLAGS.model))
    if os.path.exists(test_save_path):
        shutil.rmtree(test_save_path)
    os.makedirs(test_save_path)

    # 获取所有 .pth 文件
    if not os.path.exists(snapshot_path):
        print(f"Error: Snapshot path {snapshot_path} does not exist!")
        return

    model_files = [f for f in os.listdir(snapshot_path) if f.endswith('.pth')]
    def _checkpoint_sort_key(filename):
        match = re.search(r'iter_(\d+)', filename)
        if match:
            return (0, int(match.group(1)), filename)
        return (1, 0, filename)

    model_files.sort(key=_checkpoint_sort_key)

    if not model_files:
        print("No .pth files found in {}".format(snapshot_path))
        return

    # 准备记录文件
    result_file = os.path.join(os.path.dirname(test_save_path), 'batch_performance.txt')
    # 清空之前的记录
    with open(result_file, 'w') as f:
        f.write("Batch Test Report\n")
        f.write("Experiment: {}\n".format(FLAGS.exp))
        f.write("Implementation scheme: {}\n".format(FLAGS.implementation_scheme))
        if FLAGS.implementation_scheme == 1:
            f.write("Frequency module: MFSE (current implementation)\n")
            f.write("MFSE kernels: {}\n".format(FLAGS.mfp_kernels))
        else:
            f.write("Frequency module: SSFM (paper implementation)\n")
            f.write("SSFM levels: (1, 2, 3)\n")
            f.write("SSFM dilations: (1, 2, 4)\n")
            f.write("SSFM filter: cubic B-spline Starlet [1, 4, 6, 4, 1] / 16\n")
        f.write("BCP: {} | ACFC: {} | UASR: {}\n".format(
            FLAGS.use_bcp, FLAGS.use_acfc, FLAGS.use_uasr))
        f.write("=" * 50 + "\n")

    print(f"Found {len(model_files)} models. Starting batch testing...")

    # 循环测试每个模型
    for i, model_name in enumerate(model_files):
        print(f"\n[{i + 1}/{len(model_files)}] Testing model: {model_name}")
        save_model_path = os.path.join(snapshot_path, model_name)

        # 加载权重
        try:
            state_dict = _load_state_dict_any(save_model_path)
            use_frequency = _resolve_use_mfse(FLAGS, state_dict)
            if FLAGS.implementation_scheme == 1:
                mfp_kernels = _parse_mfp_kernels(FLAGS.mfp_kernels)
                net = uacfl_net(
                    in_chns=1,
                    class_num=FLAGS.num_classes,
                    use_wavelet=use_frequency,
                    mfp_kernels=mfp_kernels,
                    implementation_scheme=1,
                )
            else:
                net = uacfl_net(
                    in_chns=1,
                    class_num=FLAGS.num_classes,
                    use_wavelet=use_frequency,
                    implementation_scheme=2,
                )
            net = net.cuda()
            missing, unexpected = net.load_state_dict(state_dict, strict=False)
            if len(missing) > 0 or len(unexpected) > 0:
                print(f"[WARN] load_state_dict not strict for {model_name}")
                if len(missing) > 0:
                    print(f"  missing keys: {missing[:10]}{' ...' if len(missing) > 10 else ''}")
                if len(unexpected) > 0:
                    print(f"  unexpected keys: {unexpected[:10]}{' ...' if len(unexpected) > 10 else ''}")
            if FLAGS.implementation_scheme == 1:
                print(
                    "Resolved Scheme 1 MFSE: enabled={}, kernels={}".format(
                        int(use_frequency), mfp_kernels
                    )
                )
            else:
                print(
                    "Resolved Scheme 2 SSFM: enabled={}, levels=(1, 2, 3), "
                    "dilations=(1, 2, 4), filter=cubic B-spline Starlet".format(
                        int(use_frequency)
                    )
                )
        except Exception as e:
            print(f"Failed to load {model_name}: {e}")
            continue

        net.eval()
        
        first_total = 0.0
        second_total = 0.0
        third_total = 0.0
        valid_cases = 0
        skipped_cases = []
        
        # 使用 tqdm 显示进度条
        for case in tqdm(image_list, desc=f"Inference", leave=False):
            try:
                first_metric, second_metric, third_metric = test_single_volume(case, net, test_save_path, FLAGS)
            except OSError as e:
                skipped_cases.append((case, str(e)))
                print(f"[WARN] Skipping corrupted/unreadable case {case}: {e}")
                continue
            first_total += np.asarray(first_metric)
            second_total += np.asarray(second_metric)
            third_total += np.asarray(third_metric)
            valid_cases += 1

        # 计算平均指标
        if valid_cases == 0:
            print(f"[WARN] No valid cases were tested for model {model_name}; skipping metric summary.")
            with open(result_file, 'a') as f:
                f.write(f"\nModel: {model_name}\n")
                f.write("No valid cases were tested.\n")
                if skipped_cases:
                    f.write("Skipped cases:\n")
                    for case, err in skipped_cases:
                        f.write(f"- {case}: {err}\n")
                f.write("=" * 50 + "\n")
            continue

        avg_metric = [first_total / valid_cases, second_total / valid_cases, third_total / valid_cases]
        
        avg_dice = (avg_metric[0][0] + avg_metric[1][0] + avg_metric[2][0]) / 3
        avg_jc = (avg_metric[0][1] + avg_metric[1][1] + avg_metric[2][1]) / 3
        avg_hd95 = (avg_metric[0][2] + avg_metric[1][2] + avg_metric[2][2]) / 3
        avg_asd = (avg_metric[0][3] + avg_metric[1][3] + avg_metric[2][3]) / 3

        # =======================================================
        # 保持与原版 test_ACDC.py 完全一致的输出格式
        # =======================================================
        print("=" * 50)
        print(f"Test Results for Model: {model_name}")
        print("Class 1 (RV) - Dice: {:.4f}, JC: {:.4f}, HD95: {:.4f}, ASD: {:.4f}".format(
            avg_metric[0][0], avg_metric[0][1], avg_metric[0][2], avg_metric[0][3]))
        print("Class 2 (Myo) - Dice: {:.4f}, JC: {:.4f}, HD95: {:.4f}, ASD: {:.4f}".format(
            avg_metric[1][0], avg_metric[1][1], avg_metric[1][2], avg_metric[1][3]))
        print("Class 3 (LV) - Dice: {:.4f}, JC: {:.4f}, HD95: {:.4f}, ASD: {:.4f}".format(
            avg_metric[2][0], avg_metric[2][1], avg_metric[2][2], avg_metric[2][3]))
        print("Average - Dice: {:.4f}, JC: {:.4f}, HD95: {:.4f}, ASD: {:.4f}".format(
            avg_dice, avg_jc, avg_hd95, avg_asd))
        print("Valid cases: {} | Skipped cases: {}".format(valid_cases, len(skipped_cases)))
        print("=" * 50)

        # 写入文件（追加模式）
        with open(result_file, 'a') as f:
            f.write(f"\nModel: {model_name}\n")
            if FLAGS.implementation_scheme == 1:
                f.write(
                    "Frequency module: MFSE | enabled: {} | kernels: {}\n".format(
                        int(use_frequency), mfp_kernels
                    )
                )
            else:
                f.write(
                    "Frequency module: SSFM | enabled: {} | levels: (1, 2, 3) | "
                    "dilations: (1, 2, 4) | filter: cubic B-spline Starlet\n".format(
                        int(use_frequency)
                    )
                )
            f.write("BCP: {} | ACFC: {} | UASR: {}\n".format(
                FLAGS.use_bcp, FLAGS.use_acfc, FLAGS.use_uasr
            ))
            f.write("Class 1 (RV) - Dice: {:.4f}, JC: {:.4f}, HD95: {:.4f}, ASD: {:.4f}\n".format(
                avg_metric[0][0], avg_metric[0][1], avg_metric[0][2], avg_metric[0][3]))
            f.write("Class 2 (Myo) - Dice: {:.4f}, JC: {:.4f}, HD95: {:.4f}, ASD: {:.4f}\n".format(
                avg_metric[1][0], avg_metric[1][1], avg_metric[1][2], avg_metric[1][3]))
            f.write("Class 3 (LV) - Dice: {:.4f}, JC: {:.4f}, HD95: {:.4f}, ASD: {:.4f}\n".format(
                avg_metric[2][0], avg_metric[2][1], avg_metric[2][2], avg_metric[2][3]))
            f.write("Average - Dice: {:.4f}, JC: {:.4f}, HD95: {:.4f}, ASD: {:.4f}\n".format(
                avg_dice, avg_jc, avg_hd95, avg_asd))
            f.write("Valid cases: {} | Skipped cases: {}\n".format(valid_cases, len(skipped_cases)))
            if skipped_cases:
                f.write("Skipped cases:\n")
                for case, err in skipped_cases:
                    f.write(f"- {case}: {err}\n")
            f.write("=" * 50 + "\n")

    print("\nBatch testing finished! Results saved to {}".format(result_file))


if __name__ == '__main__':
    FLAGS = parser.parse_args()

    # 设置随机种子
    torch.manual_seed(1337)
    torch.cuda.manual_seed(1337)
    cudnn.benchmark = False
    cudnn.deterministic = True

    # 运行批量测试
    Inference_All(FLAGS)
