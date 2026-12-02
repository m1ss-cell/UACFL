"""
Pancreas-CT (NIH TCIA) 数据预处理脚本
将 DICOM 格式的 CT 图像和对应的 .nii 标注文件转换为 UACFL 模型所需的 .h5 格式

数据来源：
  - CT 图像: <data_root>/Pancreas-CT/Pancreas-CT/PANCREAS_XXXX/.../*.dcm
  - 标注文件: <data_root>/TCIA_pancreas_labels-02-05-2017/label00XX.nii

输出结构（参考 LA 数据格式）：
  <output_dir>/
  ├── PANCREAS_0001.h5
  ├── PANCREAS_0002.h5
  └── ...

  <split_dir>/
  ├── train.list   (61 例)
  └── test.list    (19 例)

H5 文件内部结构（与 LA 格式一致）：
  image: float32 3D array，已归一化至 [0, 1]
  label: uint8  3D array，二值（0/1）

CT 预处理标准：
  - 窗宽裁剪：HU 值截断至 [-125, 275]
  - 归一化：线性归一化至 [0, 1]
  - ROI 裁剪：以胰腺前景 bounding box 为中心，加 padding 后裁剪

使用方法（推荐，显式指定路径）：
  python pancreas_processing.py \\
      --data_root  path/to/data/Pancreas \\
      --output_dir path/to/data/Pancreas \\
      --split_dir  path/to/data_split/Pancreas

  不带参数时，脚本会自动从脚本所在目录向上查找数据。
"""

import os
import sys
import random
import glob
import argparse

import numpy as np
import h5py
import SimpleITK as sitk
import nibabel as nib
from tqdm import tqdm

# ──────────────────────────────────────────────────────────────────────────────
# 默认路径（自动探测）
# ──────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _auto_find_data_root() -> str:
    """
    从脚本所在目录逐级向上搜索，找到包含
    Pancreas-CT/Pancreas-CT/ 和 TCIA_pancreas_labels-02-05-2017/ 的
    Pancreas 数据根目录。最多向上搜索 6 层。
    返回找到的路径，找不到时返回默认的相对路径（供 argparse 提示用）。
    """
    cur = SCRIPT_DIR
    for _ in range(6):
        candidate = os.path.join(cur, 'data', 'Pancreas')
        dicom_ok = os.path.isdir(
            os.path.join(candidate, 'Pancreas-CT', 'Pancreas-CT'))
        label_ok = os.path.isdir(
            os.path.join(candidate, 'TCIA_pancreas_labels-02-05-2017'))
        if dicom_ok and label_ok:
            return os.path.normpath(candidate)
        # 也检查 Pancreas 目录本身就在当前层（无 data/ 前缀）
        candidate2 = os.path.join(cur, 'Pancreas')
        dicom_ok2 = os.path.isdir(
            os.path.join(candidate2, 'Pancreas-CT', 'Pancreas-CT'))
        label_ok2 = os.path.isdir(
            os.path.join(candidate2, 'TCIA_pancreas_labels-02-05-2017'))
        if dicom_ok2 and label_ok2:
            return os.path.normpath(candidate2)
        cur = os.path.dirname(cur)
    # 未找到，返回脚本同级的 ../data/Pancreas 作为默认值
    return os.path.normpath(os.path.join(SCRIPT_DIR, '..', 'data', 'Pancreas'))


def _auto_find_split_dir(data_root: str) -> str:
    """
    在 data_root 的各级祖先目录中寻找已有的 data_split/ 目录，
    找不到时在项目根目录（脚本上两级）创建。
    """
    cur = os.path.dirname(data_root)
    for _ in range(5):
        candidate = os.path.join(cur, 'data_split', 'Pancreas')
        if os.path.isdir(os.path.join(cur, 'data_split')):
            return os.path.normpath(candidate)
        cur = os.path.dirname(cur)
    return os.path.normpath(
        os.path.join(SCRIPT_DIR, '..', '..', 'data_split', 'Pancreas'))


DEFAULT_DATA_ROOT = _auto_find_data_root()
DEFAULT_SPLIT_DIR = _auto_find_split_dir(DEFAULT_DATA_ROOT)

# CT HU 窗宽（胰腺 CT 标准范围）
HU_MIN = -125
HU_MAX =  275

# 随机种子（复现数据集划分）
RANDOM_SEED = 42

# 训练集数量（61/80 ≈ 76%）
TRAIN_RATIO = 61


# ──────────────────────────────────────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────────────────────────────────────

def find_dicom_series_dir(case_dir: str) -> str:
    """
    在 PANCREAS_XXXX 目录中递归查找包含 .dcm 文件的最深级目录。
    目录结构示例：
      PANCREAS_0001/
        11-24-2015-PANCREAS0001-Pancreas-18957/
          Pancreas-99667/
            1-001.dcm  1-002.dcm  ...
    """
    for root, _dirs, files in os.walk(case_dir):
        dcm_files = [f for f in files if f.lower().endswith('.dcm')]
        if dcm_files:
            return root
    raise FileNotFoundError(f"在 {case_dir} 中未找到 .dcm 文件")


def read_dicom_volume(dicom_dir: str) -> np.ndarray:
    """
    使用 SimpleITK 读取 DICOM 系列，返回正确排序的 3D numpy 数组（HU 值）。
    输出形状：(H, W, D)，与标注 .nii 的轴向顺序对齐。
    """
    reader = sitk.ImageSeriesReader()
    dicom_names = reader.GetGDCMSeriesFileNames(dicom_dir)
    if not dicom_names:
        raise RuntimeError(f"SimpleITK 无法读取 DICOM 系列: {dicom_dir}")
    reader.SetFileNames(dicom_names)
    sitk_image = reader.Execute()

    # SimpleITK 读出的顺序为 (x, y, z)，转为 numpy 后变为 (z, y, x)
    # 为与标注 .nii 的轴顺序一致，转置为 (x, y, z) → (H, W, D)
    volume = sitk.GetArrayFromImage(sitk_image)  # shape: (D, H, W)
    volume = volume.transpose(1, 2, 0)           # shape: (H, W, D)
    return volume.astype(np.float32)


def read_nii_label(label_path: str) -> np.ndarray:
    """
    使用 nibabel 读取 .nii 标注文件，返回 3D numpy 数组。
    标注值：0 = 背景，1 = 胰腺。
    """
    nii = nib.load(label_path)
    label = np.array(nii.get_fdata(), dtype=np.uint8)
    return label


def normalize_ct(image: np.ndarray) -> np.ndarray:
    """
    CT 图像标准化：
    1. 截断 HU 值至 [HU_MIN, HU_MAX]
    2. 线性归一化至 [0, 1]
    """
    image = np.clip(image, HU_MIN, HU_MAX)
    image = (image - HU_MIN) / (HU_MAX - HU_MIN)
    return image.astype(np.float32)


def crop_roi(image: np.ndarray, label: np.ndarray,
             margin_xy: int = 20, margin_z: int = 10):
    """
    以标注前景的 bounding box 为中心，外扩 margin 后裁剪图像和标注。
    参考 la_heart_processing.py 中的裁剪策略。

    参数：
        image     : float32 3D array (H, W, D)
        label     : uint8  3D array (H, W, D)
        margin_xy : x/y 方向额外扩展的像素数
        margin_z  : z 方向额外扩展的像素数

    返回：
        (cropped_image, cropped_label)
    """
    foreground = np.nonzero(label)
    if len(foreground[0]) == 0:
        return image, label          # 无前景时不裁剪

    minx, maxx = int(np.min(foreground[0])), int(np.max(foreground[0]))
    miny, maxy = int(np.min(foreground[1])), int(np.max(foreground[1]))
    minz, maxz = int(np.min(foreground[2])), int(np.max(foreground[2]))

    H, W, D = image.shape
    x1 = max(minx - margin_xy, 0)
    x2 = min(maxx + margin_xy, H)
    y1 = max(miny - margin_xy, 0)
    y2 = min(maxy + margin_xy, W)
    z1 = max(minz - margin_z,  0)
    z2 = min(maxz + margin_z,  D)

    return image[x1:x2, y1:y2, z1:z2], label[x1:x2, y1:y2, z1:z2]


def get_available_cases(dicom_root: str, label_root: str) -> list:
    """
    扫描 DICOM 目录，返回所有可用的病例编号（整数列表）。
    跳过缺少 DICOM 数据或标注文件的病例（如 0025、0070）。
    """
    case_dirs = sorted(glob.glob(os.path.join(dicom_root, 'PANCREAS_*')))
    available = []
    for case_dir in case_dirs:
        case_name = os.path.basename(case_dir)
        try:
            case_num = int(case_name.replace('PANCREAS_', ''))
        except ValueError:
            continue
        label_path = os.path.join(label_root, f'label{case_num:04d}.nii')
        if os.path.isdir(case_dir) and os.path.isfile(label_path):
            available.append(case_num)
    return available


# ──────────────────────────────────────────────────────────────────────────────
# 主转换函数
# ──────────────────────────────────────────────────────────────────────────────

def convert_case(case_num: int, output_dir: str,
                 dicom_root: str, label_root: str) -> bool:
    """
    处理单个病例，生成 PANCREAS_XXXX.h5 文件。
    返回 True 表示成功，False 表示跳过（已存在）或失败。
    """
    case_name  = f'PANCREAS_{case_num:04d}'
    h5_path    = os.path.join(output_dir, f'{case_name}.h5')
    case_dir   = os.path.join(dicom_root, case_name)
    label_path = os.path.join(label_root, f'label{case_num:04d}.nii')

    if os.path.isfile(h5_path):
        return False  # 已存在，跳过

    try:
        # ── 读取 DICOM ──────────────────────────────────────────────────────
        dicom_dir = find_dicom_series_dir(case_dir)
        image = read_dicom_volume(dicom_dir)         # (H, W, D) float32

        # ── 读取标注 ────────────────────────────────────────────────────────
        label = read_nii_label(label_path)           # (H, W, D) uint8

        # ── 尺寸对齐检查 ────────────────────────────────────────────────────
        if image.shape != label.shape:
            # 若 z 轴维度相差 ≤1（常见的 off-by-one 问题），自动修剪
            if abs(image.shape[2] - label.shape[2]) <= 1:
                min_d = min(image.shape[2], label.shape[2])
                image = image[:, :, :min_d]
                label = label[:, :, :min_d]
            if image.shape[:2] != label.shape[:2]:
                print(f"  [警告] {case_name}: 图像 {image.shape} 与标注 "
                      f"{label.shape} 形状不匹配，跳过")
                return False

        # ── 标注二值化（确保只有 0/1）─────────────────────────────────────
        label = (label > 0).astype(np.uint8)

        # ── CT 归一化 ───────────────────────────────────────────────────────
        image = normalize_ct(image)

        # ── ROI 裁剪 ────────────────────────────────────────────────────────
        image, label = crop_roi(image, label)

        # ── 写入 H5 文件 ────────────────────────────────────────────────────
        with h5py.File(h5_path, 'w') as f:
            f.create_dataset('image', data=image, compression='gzip')
            f.create_dataset('label', data=label, compression='gzip')

        return True

    except Exception as e:
        print(f"  [错误] {case_name}: {e}")
        return False


def convert_all(output_dir: str, dicom_root: str, label_root: str) -> list:
    """
    转换所有可用病例，返回成功转换的病例名称列表。
    """
    os.makedirs(output_dir, exist_ok=True)

    available = get_available_cases(dicom_root, label_root)
    print(f"找到 {len(available)} 个有效病例（DICOM + 标注均存在）")

    success_cases = []
    skipped = 0
    failed  = 0

    for case_num in tqdm(available, desc='转换进度', ncols=80):
        result = convert_case(case_num, output_dir, dicom_root, label_root)
        case_name = f'PANCREAS_{case_num:04d}'
        if result is True:
            success_cases.append(case_name)
        elif result is False:
            h5_path = os.path.join(output_dir, f'{case_name}.h5')
            if os.path.isfile(h5_path):
                success_cases.append(case_name)  # 已存在也计入成功
                skipped += 1
            else:
                failed += 1

    print(f"\n转换完成：新增 {len(success_cases) - skipped} 例，"
          f"已存在跳过 {skipped} 例，失败 {failed} 例")
    return sorted(success_cases)


# ──────────────────────────────────────────────────────────────────────────────
# 数据集划分
# ──────────────────────────────────────────────────────────────────────────────

def generate_split(case_names: list, split_dir: str = DEFAULT_SPLIT_DIR,
                   n_train: int = TRAIN_RATIO, seed: int = RANDOM_SEED):
    """
    将病例随机划分为训练集和测试集，生成 train.list 与 test.list。

    参数：
        case_names : 病例名称列表（如 ['PANCREAS_0001', ...]）
        split_dir  : 输出目录
        n_train    : 训练集数量（其余为测试集）
        seed       : 随机种子（确保可复现）
    """
    os.makedirs(split_dir, exist_ok=True)

    random.seed(seed)
    shuffled = case_names.copy()
    random.shuffle(shuffled)

    train_cases = shuffled[:n_train]
    test_cases  = shuffled[n_train:]

    train_list_path = os.path.join(split_dir, 'train.list')
    test_list_path  = os.path.join(split_dir, 'test.list')

    with open(train_list_path, 'w') as f:
        f.write('\n'.join(sorted(train_cases)) + '\n')

    with open(test_list_path, 'w') as f:
        f.write('\n'.join(sorted(test_cases)) + '\n')

    print(f"\n数据集划分完成：")
    print(f"  训练集：{len(train_cases)} 例 → {train_list_path}")
    print(f"  测试集：{len(test_cases)} 例 → {test_list_path}")
    return train_cases, test_cases


# ──────────────────────────────────────────────────────────────────────────────
# 辅助：验证生成的 H5 文件
# ──────────────────────────────────────────────────────────────────────────────

def verify_h5_files(output_dir: str = DEFAULT_DATA_ROOT, num_samples: int = 5):
    """
    随机抽查若干 .h5 文件，打印 image/label 的形状和数值范围，用于质量验证。
    """
    h5_files = sorted(glob.glob(os.path.join(output_dir, 'PANCREAS_*.h5')))
    if not h5_files:
        print("未找到 .h5 文件，请先运行转换步骤。")
        return

    sample_files = random.sample(h5_files, min(num_samples, len(h5_files)))
    print(f"\n随机抽查 {len(sample_files)} 个 H5 文件：")
    print(f"{'文件名':<25} {'image 形状':<20} {'image 范围':<20} "
          f"{'label 形状':<20} {'前景体素数'}")
    print('-' * 100)

    for path in sorted(sample_files):
        name = os.path.basename(path)
        with h5py.File(path, 'r') as f:
            img = f['image'][:]
            lbl = f['label'][:]
        print(f"{name:<25} {str(img.shape):<20} "
              f"[{img.min():.3f}, {img.max():.3f}]{'':<5} "
              f"{str(lbl.shape):<20} {int(lbl.sum())}")


# ──────────────────────────────────────────────────────────────────────────────
# 命令行参数解析
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description='Pancreas-CT DICOM + .nii → .h5 预处理脚本',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例（推荐显式指定路径）：
  python pancreas_processing.py \\
      --data_root  path/to/data/Pancreas \\
      --output_dir path/to/data/Pancreas \\
      --split_dir  path/to/data_split/Pancreas

不带参数时，使用脚本所在目录推算的默认路径。
        """
    )
    parser.add_argument(
        '--data_root',
        default=None,
        help=('Pancreas 数据根目录，应包含 Pancreas-CT/ 和 '
              'TCIA_pancreas_labels-02-05-2017/ 两个子目录。'
              f'默认：{DEFAULT_DATA_ROOT}')
    )
    parser.add_argument(
        '--output_dir',
        default=None,
        help=f'.h5 文件输出目录。默认与 --data_root 相同。'
    )
    parser.add_argument(
        '--split_dir',
        default=None,
        help=(f'train.list / test.list 输出目录。'
              f'默认：{DEFAULT_SPLIT_DIR}')
    )
    parser.add_argument(
        '--n_train', type=int, default=TRAIN_RATIO,
        help=f'训练集样本数（其余为测试集），默认 {TRAIN_RATIO}'
    )
    parser.add_argument(
        '--seed', type=int, default=RANDOM_SEED,
        help=f'划分随机种子，默认 {RANDOM_SEED}'
    )
    return parser.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# 入口
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    args = parse_args()

    # ── 解析并验证路径 ───────────────────────────────────────────────────────
    data_root  = os.path.normpath(args.data_root  or DEFAULT_DATA_ROOT)
    output_dir = os.path.normpath(args.output_dir or data_root)
    split_dir  = os.path.normpath(args.split_dir  or DEFAULT_SPLIT_DIR)

    dicom_root = os.path.join(data_root, 'Pancreas-CT', 'Pancreas-CT')
    label_root = os.path.join(
        data_root, 'TCIA_pancreas_labels-02-05-2017',
        'TCIA_pancreas_labels-02-05-2017'
    )

    print("=" * 60)
    print("Pancreas-CT 数据预处理：DICOM + .nii → .h5")
    print("=" * 60)
    print(f"DICOM 根目录  : {dicom_root}")
    print(f"标注根目录    : {label_root}")
    print(f"H5 输出目录   : {output_dir}")
    print(f"划分列表目录  : {split_dir}")
    print(f"HU 裁剪范围   : [{HU_MIN}, {HU_MAX}]")
    print()

    # ── 路径合法性检查 ───────────────────────────────────────────────────────
    errors = []
    if not os.path.isdir(dicom_root):
        errors.append(f"  ✗ DICOM 根目录不存在: {dicom_root}")
    if not os.path.isdir(label_root):
        errors.append(f"  ✗ 标注根目录不存在: {label_root}")

    if errors:
        print("[路径错误] 以下目录未找到：")
        for e in errors:
            print(e)
        print()
        print("请使用 --data_root 参数指定 Pancreas 数据根目录，例如：")
        print("  python pancreas_processing.py "
              "--data_root path/to/data/Pancreas")
        print()
        print("该目录下应包含：")
        print("  Pancreas-CT/Pancreas-CT/PANCREAS_XXXX/  （DICOM 图像）")
        print("  TCIA_pancreas_labels-02-05-2017/         （.nii 标注）")
        sys.exit(1)

    # ── 步骤 1：转换所有病例 ──────────────────────────────────────────────
    print("步骤 1/3  转换 DICOM → H5 ...")
    success_cases = convert_all(output_dir, dicom_root, label_root)

    if not success_cases:
        print("[错误] 没有成功转换的病例，请检查数据路径配置。")
        sys.exit(1)

    # ── 步骤 2：生成数据集划分列表 ────────────────────────────────────────
    print("\n步骤 2/3  生成 train/test 划分列表 ...")
    n_train = min(args.n_train, len(success_cases))
    generate_split(success_cases, split_dir, n_train=n_train, seed=args.seed)

    # ── 步骤 3：验证 H5 文件 ─────────────────────────────────────────────
    print("\n步骤 3/3  验证生成的 H5 文件 ...")
    verify_h5_files(output_dir, num_samples=5)

    print("\n全部完成！")
