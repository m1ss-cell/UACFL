"""
Pancreas 数据集划分脚本
扫描 h5 目录，随机划分为训练集（62 例）和测试集（18 例），
生成 train.list 与 test.list。

使用方法：
  python pancreas_split.py                         # 自动探测路径
  python pancreas_split.py --h5_dir path/to/Pancreas
  python pancreas_split.py --h5_dir path/to/Pancreas --split_dir path/to/data_split/Pancreas
"""

import os
import glob
import random
import argparse


# ──────────────────────────────────────────────────────────────────────────────
# 自动探测路径
# ──────────────────────────────────────────────────────────────────────────────
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _find_h5_dir() -> str:
    """从脚本位置逐级向上找包含 PANCREAS_*.h5 的目录。"""
    cur = SCRIPT_DIR
    for _ in range(6):
        candidate = os.path.join(cur, 'data', 'Pancreas')
        if glob.glob(os.path.join(candidate, 'PANCREAS_*.h5')):
            return os.path.normpath(candidate)
        cur = os.path.dirname(cur)
    return os.path.normpath(os.path.join(SCRIPT_DIR, '..', 'data', 'Pancreas'))


def _find_split_dir(h5_dir: str) -> str:
    """在 h5_dir 的祖先目录中寻找已有的 data_split/ 目录。"""
    cur = os.path.dirname(h5_dir)
    for _ in range(5):
        if os.path.isdir(os.path.join(cur, 'data_split')):
            return os.path.normpath(os.path.join(cur, 'data_split', 'Pancreas'))
        cur = os.path.dirname(cur)
    return os.path.normpath(
        os.path.join(SCRIPT_DIR, '..', '..', 'data_split', 'Pancreas'))


# ──────────────────────────────────────────────────────────────────────────────
# 核心函数
# ──────────────────────────────────────────────────────────────────────────────

def split_dataset(h5_dir: str, split_dir: str,
                  n_train: int = 62, seed: int = 42):
    """
    扫描 h5_dir 中所有 PANCREAS_*.h5，随机划分训练集和测试集。

    参数：
        h5_dir   : .h5 文件所在目录
        split_dir: train.list / test.list 输出目录
        n_train  : 训练集数量（其余为测试集）
        seed     : 随机种子（确保可复现）
    """
    # ── 扫描 h5 文件 ──────────────────────────────────────────────────────────
    h5_files = sorted(glob.glob(os.path.join(h5_dir, 'PANCREAS_*.h5')))
    if not h5_files:
        print(f"[错误] 在 {h5_dir} 中未找到任何 PANCREAS_*.h5 文件。")
        print("请确认 --h5_dir 路径正确，或先运行 pancreas_processing.py 生成 h5 文件。")
        return

    case_names = [os.path.splitext(os.path.basename(f))[0] for f in h5_files]
    total = len(case_names)
    print(f"共找到 {total} 个 h5 文件")

    if n_train >= total:
        print(f"[错误] 训练集数量 ({n_train}) 不能大于等于总数 ({total})。")
        return

    n_test = total - n_train
    print(f"划分方案：训练集 {n_train} 例 + 测试集 {n_test} 例")

    # ── 随机划分 ──────────────────────────────────────────────────────────────
    random.seed(seed)
    shuffled = case_names.copy()
    random.shuffle(shuffled)

    train_cases = sorted(shuffled[:n_train])
    test_cases  = sorted(shuffled[n_train:])

    # ── 写入列表文件 ──────────────────────────────────────────────────────────
    os.makedirs(split_dir, exist_ok=True)
    train_path = os.path.join(split_dir, 'train.list')
    test_path  = os.path.join(split_dir, 'test.list')

    with open(train_path, 'w') as f:
        f.write('\n'.join(train_cases) + '\n')

    with open(test_path, 'w') as f:
        f.write('\n'.join(test_cases) + '\n')

    # ── 打印结果 ──────────────────────────────────────────────────────────────
    print(f"\n训练集（{len(train_cases)} 例）→ {train_path}")
    for name in train_cases:
        print(f"  {name}")

    print(f"\n测试集（{len(test_cases)} 例）→ {test_path}")
    for name in test_cases:
        print(f"  {name}")

    print(f"\n划分完成（随机种子 = {seed}）")


# ──────────────────────────────────────────────────────────────────────────────
# 入口
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description='Pancreas 数据集划分脚本')
    parser.add_argument(
        '--h5_dir', default=None,
        help='PANCREAS_*.h5 文件所在目录（默认自动探测）')
    parser.add_argument(
        '--split_dir', default=None,
        help='train.list / test.list 输出目录（默认自动探测）')
    parser.add_argument(
        '--n_train', type=int, default=62,
        help='训练集数量，默认 62')
    parser.add_argument(
        '--seed', type=int, default=42,
        help='随机种子，默认 42')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()

    h5_dir   = os.path.normpath(args.h5_dir   or _find_h5_dir())
    split_dir = os.path.normpath(args.split_dir or _find_split_dir(h5_dir))

    print("=" * 55)
    print("Pancreas 数据集划分")
    print("=" * 55)
    print(f"H5 目录   : {h5_dir}")
    print(f"输出目录  : {split_dir}")
    print(f"随机种子  : {args.seed}")
    print()

    split_dataset(h5_dir, split_dir, n_train=args.n_train, seed=args.seed)
