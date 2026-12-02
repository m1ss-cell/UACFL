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
from utils.inference_postprocessing import keep_largest_components_per_slice, predict_with_tta

CODE_DIR = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str, default=os.path.join(CODE_DIR, 'data', 'ACDC'),
                    help='ACDC dataset path')
parser.add_argument('--exp', type=str, default='UACFL', help='experiment_name')
parser.add_argument('--model', type=str, default='unet', help='model_name')
parser.add_argument('--implementation_scheme', type=int, default=1, choices=[1, 2],
                    help='1: current implementation; 2: paper SSFM and HF-UASR')
parser.add_argument('--num_classes', type=int, default=4, help='output channel of network')
parser.add_argument('--labelnum', type=int, default=7, help='labeled data')
parser.add_argument('--stage_name', type=str, default='self_train', help='self_train or pre_train')
parser.add_argument('--use_wavelet', type=int, default=1, help='whether use wavelet (1 for True, 0 for False)')
parser.add_argument('--gpu', type=str, default='0', help='GPU to use')


def calculate_metric_percase(pred, gt):
    pred[pred > 0] = 1
    gt[gt > 0] = 1
    dice = metric.binary.dc(pred, gt)
    jc = metric.binary.jc(pred, gt)
    asd = metric.binary.asd(pred, gt)
    hd95 = metric.binary.hd95(pred, gt)
    return dice, jc, hd95, asd


def test_single_volume(case, net, test_save_path, FLAGS):
    h5f = h5py.File(FLAGS.root_path + "/data/{}.h5".format(case), 'r')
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

    prediction = keep_largest_components_per_slice(
        prediction, FLAGS.num_classes
    )

    if np.sum(prediction == 1) == 0:
        first_metric = 0, 0, 0, 0
    else:
        first_metric = calculate_metric_percase(prediction == 1, label == 1)

    if np.sum(prediction == 2) == 0:
        second_metric = 0, 0, 0, 0
    else:
        second_metric = calculate_metric_percase(prediction == 2, label == 2)

    if np.sum(prediction == 3) == 0:
        third_metric = 0, 0, 0, 0
    else:
        third_metric = calculate_metric_percase(prediction == 3, label == 3)

    # 保存结果部分（可选）
    # img_itk = sitk.GetImageFromArray(image.astype(np.float32))
    # img_itk.SetSpacing((1, 1, 10))
    # prd_itk = sitk.GetImageFromArray(prediction.astype(np.float32))
    # prd_itk.SetSpacing((1, 1, 10))
    # lab_itk = sitk.GetImageFromArray(label.astype(np.float32))
    # lab_itk.SetSpacing((1, 1, 10))
    # sitk.WriteImage(prd_itk, test_save_path + case + "_pred.nii.gz")
    
    return first_metric, second_metric, third_metric


def Inference(FLAGS):
    os.environ['CUDA_VISIBLE_DEVICES'] = FLAGS.gpu

    with open(FLAGS.root_path + '/test.list', 'r') as f:
        image_list = f.readlines()
    image_list = sorted([item.replace('\n', '').split(".")[0] for item in image_list])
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

    # 使用 uacfl_net 创建模型，支持小波功能
    use_wavelet = (FLAGS.use_wavelet == 1)
    net = uacfl_net(
        in_chns=1,
        class_num=FLAGS.num_classes,
        use_wavelet=use_wavelet,
        implementation_scheme=FLAGS.implementation_scheme,
    )

    # 优先加载最佳模型；若不存在，则自动选择迭代次数最大的检查点。
    save_model_path = os.path.join(snapshot_path, '{}_best_model.pth'.format(FLAGS.model))
    if not os.path.exists(save_model_path) and os.path.isdir(snapshot_path):
        checkpoint_files = [
            name for name in os.listdir(snapshot_path) if name.endswith('.pth')
        ]

        def checkpoint_key(filename):
            match = re.search(r'iter_(\d+)', filename)
            return int(match.group(1)) if match else -1

        if checkpoint_files:
            save_model_path = os.path.join(
                snapshot_path, max(checkpoint_files, key=checkpoint_key)
            )

    if not os.path.exists(save_model_path):
        print("Warning: Model file not found at {}".format(save_model_path))
        print("Please check the model path or use --exp, --labelnum, --stage_name to specify the correct path")
        return None, test_save_path

    # 加载模型权重
    state_dict = torch.load(save_model_path)
    if 'net' in state_dict:
        net.load_state_dict(state_dict['net'])
    else:
        net.load_state_dict(state_dict)

    print("Loaded model from {}".format(save_model_path))
    if FLAGS.implementation_scheme == 1:
        print("Using Scheme 1 MFSE: enabled={}, kernels=(3, 5, 7)".format(use_wavelet))
    else:
        print(
            "Using Scheme 2 SSFM: enabled={}, levels=(1, 2, 3), "
            "dilations=(1, 2, 4), filter=cubic B-spline Starlet".format(use_wavelet)
        )
    print("ACDC inference with 3-way TTA, probability interpolation and slice-wise LCC")
    net.eval()

    first_total = 0.0
    second_total = 0.0
    third_total = 0.0
    for case in tqdm(image_list):
        first_metric, second_metric, third_metric = test_single_volume(case, net, test_save_path, FLAGS)
        first_total += np.asarray(first_metric)
        second_total += np.asarray(second_metric)
        third_total += np.asarray(third_metric)
    avg_metric = [first_total / len(image_list), second_total / len(image_list), third_total / len(image_list)]
    return avg_metric, test_save_path


if __name__ == '__main__':
    FLAGS = parser.parse_args()

    # 设置随机种子
    torch.manual_seed(1337)
    torch.cuda.manual_seed(1337)
    cudnn.benchmark = False
    cudnn.deterministic = True

    metric, test_save_path = Inference(FLAGS)

    if metric is not None:
        print("=" * 50)
        print("Test Results:")
        print("Class 1 (RV) - Dice: {:.4f}, JC: {:.4f}, HD95: {:.4f}, ASD: {:.4f}".format(
            metric[0][0], metric[0][1], metric[0][2], metric[0][3]))
        print("Class 2 (Myo) - Dice: {:.4f}, JC: {:.4f}, HD95: {:.4f}, ASD: {:.4f}".format(
            metric[1][0], metric[1][1], metric[1][2], metric[1][3]))
        print("Class 3 (LV) - Dice: {:.4f}, JC: {:.4f}, HD95: {:.4f}, ASD: {:.4f}".format(
            metric[2][0], metric[2][1], metric[2][2], metric[2][3]))
        avg_dice = (metric[0][0] + metric[1][0] + metric[2][0]) / 3
        avg_jc = (metric[0][1] + metric[1][1] + metric[2][1]) / 3
        avg_hd95 = (metric[0][2] + metric[1][2] + metric[2][2]) / 3
        avg_asd = (metric[0][3] + metric[1][3] + metric[2][3]) / 3
        print("Average - Dice: {:.4f}, JC: {:.4f}, HD95: {:.4f}, ASD: {:.4f}".format(
            avg_dice, avg_jc, avg_hd95, avg_asd))
        print("=" * 50)

        # 保存结果到文件
        result_file = os.path.join(os.path.dirname(test_save_path), 'performance.txt')
        with open(result_file, 'w') as f:
            f.write("Test Configuration:\n")
            f.write("Experiment: {}\n".format(FLAGS.exp))
            f.write("Implementation scheme: {}\n".format(FLAGS.implementation_scheme))
            f.write("Labeled samples: {}\n".format(FLAGS.labelnum))
            f.write("Stage: {}\n".format(FLAGS.stage_name))
            if FLAGS.implementation_scheme == 1:
                f.write("Frequency module: MFSE\n")
                f.write("MFSE kernels: (3, 5, 7)\n")
            else:
                f.write("Frequency module: SSFM\n")
                f.write("SSFM levels: (1, 2, 3)\n")
                f.write("SSFM dilations: (1, 2, 4)\n")
                f.write("SSFM filter: cubic B-spline Starlet [1, 4, 6, 4, 1] / 16\n")
            f.write("Frequency module enabled: {}\n".format(FLAGS.use_wavelet == 1))
            f.write("Use TTA: True\n")
            f.write("Use probability interpolation: True\n")
            f.write("Use LCC post-processing: True\n")
            f.write("\nResults:\n")
            f.write("Class 1 (RV) - Dice: {:.4f}, JC: {:.4f}, HD95: {:.4f}, ASD: {:.4f}\n".format(
                metric[0][0], metric[0][1], metric[0][2], metric[0][3]))
            f.write("Class 2 (Myo) - Dice: {:.4f}, JC: {:.4f}, HD95: {:.4f}, ASD: {:.4f}\n".format(
                metric[1][0], metric[1][1], metric[1][2], metric[1][3]))
            f.write("Class 3 (LV) - Dice: {:.4f}, JC: {:.4f}, HD95: {:.4f}, ASD: {:.4f}\n".format(
                metric[2][0], metric[2][1], metric[2][2], metric[2][3]))
            f.write("Average - Dice: {:.4f}, JC: {:.4f}, HD95: {:.4f}, ASD: {:.4f}\n".format(
                avg_dice, avg_jc, avg_hd95, avg_asd))
    else:
        print("Test failed: Model not found")
