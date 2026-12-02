import argparse
import os
from pathlib import Path
from typing import Dict, Tuple, Optional, List

import h5py
import numpy as np


def _repo_root() -> Path:
    """
    返回仓库根目录：
    本脚本位于 code/dataloaders/ 下，因此 parents[2] == repo root
    """
    return Path(__file__).resolve().parents[2]


def _parse_mhd_header(mhd_path: Path) -> Dict[str, str]:
    header: Dict[str, str] = {}
    for line in mhd_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        header[k.strip()] = v.strip()
    return header


def _mhd_dtype(element_type: str) -> np.dtype:
    # 常见的 PROMISE12:
    # - image: MET_SHORT
    # - label: MET_CHAR
    mapping = {
        "MET_CHAR": np.int8,
        "MET_UCHAR": np.uint8,
        "MET_SHORT": np.int16,
        "MET_USHORT": np.uint16,
        "MET_INT": np.int32,
        "MET_UINT": np.uint32,
        "MET_FLOAT": np.float32,
        "MET_DOUBLE": np.float64,
    }
    if element_type not in mapping:
        raise ValueError(f"Unsupported ElementType={element_type}")
    return np.dtype(mapping[element_type])


def read_mhd(mhd_path: str) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    读取 MetaImage (.mhd + .raw) 为 numpy。

    返回:
      - volume: shape = (D, H, W)  (即 z,y,x)
      - meta: dict, 包含 spacing/origin/direction (若存在)
    """
    mhd_p = Path(mhd_path)
    if not mhd_p.exists():
        raise FileNotFoundError(str(mhd_p))

    header = _parse_mhd_header(mhd_p)
    dim_size = np.array([int(x) for x in header["DimSize"].split()], dtype=np.int64)  # x y z
    if dim_size.size != 3:
        raise ValueError(f"Expect 3D volume, got DimSize={header.get('DimSize')}")

    dtype = _mhd_dtype(header["ElementType"])
    raw_name = header["ElementDataFile"]
    raw_path = (mhd_p.parent / raw_name).resolve()
    if not raw_path.exists():
        raise FileNotFoundError(str(raw_path))

    # MetaImage: x fastest, then y, then z. DimSize is x y z.
    x, y, z = (int(dim_size[0]), int(dim_size[1]), int(dim_size[2]))
    vol = np.fromfile(raw_path, dtype=dtype)
    expected = x * y * z
    if vol.size != expected:
        raise ValueError(
            f"Raw size mismatch for {mhd_p.name}: got {vol.size}, expect {expected} (DimSize={x} {y} {z})"
        )
    vol = vol.reshape((z, y, x))  # (D,H,W)

    meta: Dict[str, np.ndarray] = {}
    if "ElementSpacing" in header:
        spacing_xyz = np.array([float(x) for x in header["ElementSpacing"].split()], dtype=np.float32)
        if spacing_xyz.size == 3:
            meta["spacing_xyz"] = spacing_xyz
    if "Offset" in header:
        origin_xyz = np.array([float(x) for x in header["Offset"].split()], dtype=np.float32)
        if origin_xyz.size == 3:
            meta["origin_xyz"] = origin_xyz
    if "TransformMatrix" in header:
        tm = np.array([float(x) for x in header["TransformMatrix"].split()], dtype=np.float32)
        if tm.size == 9:
            meta["direction_3x3"] = tm.reshape(3, 3)
    return vol, meta


def normalize_image(image_zyx: np.ndarray, mode: str) -> np.ndarray:
    image = image_zyx.astype(np.float32)
    if mode == "none":
        return image
    if mode == "minmax":
        mn, mx = float(image.min()), float(image.max())
        if mx > mn:
            return (image - mn) / (mx - mn)
        return image * 0.0
    if mode == "zscore":
        mu, std = float(image.mean()), float(image.std())
        if std > 0:
            return (image - mu) / std
        return image * 0.0
    raise ValueError(f"Unknown normalize mode: {mode}")


def write_case_h5(
    out_h5_path: Path,
    image_zyx: np.ndarray,
    label_zyx: Optional[np.ndarray],
    meta: Dict[str, np.ndarray],
) -> None:
    out_h5_path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(out_h5_path, "w") as f:
        f.create_dataset("image", data=image_zyx, compression="gzip")
        if label_zyx is not None:
            f.create_dataset("label", data=label_zyx, compression="gzip")
        for k, v in meta.items():
            # 元信息不大，直接存 dataset 方便跨语言读取
            f.create_dataset(k, data=v)


def discover_cases(promise12_dir: Path) -> List[str]:
    cases = []
    for p in sorted(promise12_dir.glob("Case*.mhd")):
        name = p.stem  # Case00
        if name.endswith("_segmentation"):
            continue
        cases.append(name)
    return cases


def load_list_if_exists(path: Path) -> List[str]:
    if not path.exists():
        return []
    return [ln.strip() for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]


def main():
    repo_root = _repo_root()
    default_in_dir = repo_root / "code" / "data" / "promise12"
    default_out_dir = default_in_dir / "data"

    parser = argparse.ArgumentParser()
    parser.add_argument("--in_dir", type=str, default=str(default_in_dir), help="PROMISE12目录")
    parser.add_argument(
        "--out_dir",
        type=str,
        default=str(default_out_dir),
        help="输出目录（将生成 data/*.h5 和 data/slices/*.h5）",
    )
    parser.add_argument(
        "--norm",
        type=str,
        default="zscore",
        choices=["zscore", "minmax", "none"],
        help="图像归一化方式",
    )
    parser.add_argument(
        "--write_3d",
        action="store_true",
        help="是否额外生成 3D case 级 h5（data/CaseXX.h5）。默认仅生成 2D 切片。",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="若输出已存在，是否覆盖",
    )
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_slices_dir = out_dir / "slices"

    if not in_dir.exists():
        raise FileNotFoundError(f"in_dir not found: {in_dir}")

    # 使用已有的 val/test 划分（若存在）
    val_list = load_list_if_exists(in_dir / "val.list")
    test_list = load_list_if_exists(in_dir / "test.list")
    all_cases = discover_cases(in_dir)
    val_set, test_set = set(val_list), set(test_list)
    train_cases = [c for c in all_cases if (c not in val_set and c not in test_set)]

    # 默认：只生成 2D 切片 h5（用于 2D 训练 / 验证 / 测试）
    out_slices_dir.mkdir(parents=True, exist_ok=True)

    train_slice_names: List[str] = []
    val_slice_names: List[str] = []
    test_slice_names: List[str] = []

    for case in all_cases:
        img_path = in_dir / f"{case}.mhd"
        seg_path = in_dir / f"{case}_segmentation.mhd"

        image, meta = read_mhd(str(img_path))
        image = normalize_image(image, args.norm)

        label = None
        if seg_path.exists():
            label_raw, _ = read_mhd(str(seg_path))
            # PROMISE12 segmentation 是 0/1（有时可能是 0/255），统一转 0/1
            label = (label_raw > 0).astype(np.uint8)
            if label.shape != image.shape:
                raise ValueError(f"Shape mismatch: {case} image={image.shape}, label={label.shape}")

        # 可选：额外保存 3D case 级 h5（某些测试脚本会用到）
        if args.write_3d:
            out_case_h5 = out_dir / f"{case}.h5"
            if (not out_case_h5.exists()) or args.overwrite:
                write_case_h5(out_case_h5, image, label, meta)

        # 只为“有标签”的 case 生成切片（你当前目录里通常全部都有 *_segmentation.mhd）
        if label is None:
            continue

        for z in range(image.shape[0]):
            slice_name = f"{case}_slice_{z}"
            out_h5 = out_slices_dir / f"{slice_name}.h5"
            if out_h5.exists() and not args.overwrite:
                pass
            else:
                with h5py.File(out_h5, "w") as sf:
                    sf.create_dataset("image", data=image[z].astype(np.float32), compression="gzip")
                    sf.create_dataset("label", data=label[z].astype(np.uint8), compression="gzip")
                    # 额外存一些元信息，后续需要的话可以用
                    # NumPy>=2.0 移除了 np.string_，用 bytes 存到 HDF5 更通用
                    sf.create_dataset("case", data=np.bytes_(case))
                    sf.create_dataset("slice_index", data=np.int32(z))
                    for k, v in meta.items():
                        sf.create_dataset(k, data=v)

            if case in val_set:
                val_slice_names.append(slice_name)
            elif case in test_set:
                test_slice_names.append(slice_name)
            else:
                train_slice_names.append(slice_name)

    # 写 list 文件到 in_dir（不改动你现有的 val.list / test.list）
    # - BaseDataSets 训练默认读 train_slices.list（我们按你工程约定输出）
    (in_dir / "train_slices.list").write_text("\n".join(train_slice_names) + "\n", encoding="utf-8")
    (in_dir / "val_slices.list").write_text("\n".join(val_slice_names) + "\n", encoding="utf-8")
    (in_dir / "test_slices.list").write_text("\n".join(test_slice_names) + "\n", encoding="utf-8")
    # 生成 train.list（若你后续要按 case 级别跑一些东西）
    (in_dir / "train.list").write_text("\n".join(train_cases) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()


