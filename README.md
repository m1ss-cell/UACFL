# UACFL

UACFL 是一个基于 PyTorch 的半监督医学图像分割项目。ACDC、PROMISE12 和 Kvasir-SEG 的训练均包含预训练和自训练两个阶段。仓库也包含 NIH Pancreas-CT 的三维实验代码。

| 数据集 | 分割任务 | 随仓库提供的权重 |
| --- | --- | --- |
| ACDC | 心脏 MRI 多类别分割 | [ACDC_7_model.pth](models/ACDC_7_model.pth) |
| PROMISE12 | 前列腺 MRI 二分类分割 | [PROMISE_7_model.pth](models/PROMISE_7_model.pth) |
| Kvasir-SEG | 内镜息肉二分类分割 | [Kvasir_80_model.pth](models/Kvasir_80_model.pth) |
| NIH Pancreas-CT | CT 胰腺三维分割 | — |

## 安装

建议使用独立的 Python 3.11 环境。训练和评估需要支持 CUDA 的 NVIDIA GPU。本地验证使用 PyTorch 2.8.0 和 torchvision 0.23.0。请先根据 GPU 驱动选择对应的 CUDA 构建，再安装项目依赖。[PyTorch 安装命令](https://pytorch.org/get-started/previous-versions/#v280)

以下命令以 CUDA 12.9 为例。在项目根目录执行。

```bash
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu129
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

最后一条命令应输出 `True`。网络结构的 FLOPs 统计示例需要额外安装 `thop` 或 `ptflops`。

## 数据准备

从各数据集的发布方获取数据。仓库带有 ACDC、PROMISE12 和 Kvasir-SEG 的划分列表。所有 HDF5 样本都应包含 `image` 和 `label` 字段，文件名应与对应列表中的样本标识一致。

| 数据集根目录 | 划分列表 | 样本路径（相对于根目录） |
| --- | --- | --- |
| `code/data/ACDC` | `train_slices.list`、`val.list`、`test.list` | 训练切片 `data/slices/<slice>.h5`，验证和测试体积 `data/<case>.h5` |
| `code/data/PROMISE` | `train_slices.list`、`val.list`、`test.list` | 训练切片 `data/slices/<slice>.h5`，验证和测试体积 `data/<case>.h5` |
| `code/data/Kvasir` | `train.txt`、`val.txt`、`test.txt` | RGB 图像和二值掩码 `data/<image_id>.h5` |

### ACDC

以下命令从 NIfTI 图像和对应的 `*_gt.nii.gz` 标签生成训练切片。用于验证和评估的病例还需要保存为 3D HDF5 体积，图像和标签按 `(Z, H, W)` 排列。

```bash
python code/dataloaders/acdc_data_processing.py --image_dir path/to/images --label_dir path/to/labels --output_dir code/data/ACDC/data/slices
```

### PROMISE12

将 `Case*.mhd`、对应的 `Case*_segmentation.mhd` 及其配套数据文件放在 `code/data/PROMISE`。预处理脚本读取该目录中已有的验证和测试列表。`--write_3d` 会同时生成验证和评估所需的病例体积。

```bash
python code/dataloaders/promise12_data_processing.py --in_dir code/data/PROMISE --out_dir code/data/PROMISE/data --write_3d
```

### NIH Pancreas-CT

预处理和划分参数可通过以下命令查看。

```bash
python code/dataloaders/pancreas_processing.py --help
python code/dataloaders/pancreas_split.py --help
```

三维训练入口位于 `code/pancreas/train_pancreas.py`。可用 `UACFL_PANCREAS_DATA_ROOT`、`UACFL_PANCREAS_SPLIT_ROOT`、`UACFL_PANCREAS_RESULT_DIR` 和 `UACFL_CUDA_DEVICES` 指定数据、划分、输出目录和 GPU。

## 训练

以方案 2 为例，统一使用 `--exp UACFL`，这样后续评估可以使用同一个实验名。

```bash
python code/ACDC_UACFL_train.py --exp UACFL --implementation_scheme 2 --labelnum 7 --gpu 0
python code/PROMISE12_UACFL_train.py --exp UACFL --implementation_scheme 2 --labelnum 7 --gpu 0
python code/Kvasir_UACFL_train.py --exp UACFL --implementation_scheme 2 --labelnum 80 --gpu 0
```

权重和日志保存在 `code/model/UACFL/<DATASET>_UACFL_scheme2_<labelnum>_labeled/`，其中 `pre_train` 和 `self_train` 分别对应预训练和自训练。`<DATASET>` 对应 `ACDC`、`PROMISE12` 或 `Kvasir`。各训练入口支持 `--help`。

## 评估

评估自己训练的模型时，`--exp`、`--implementation_scheme`、`--labelnum` 和 `--stage_name` 应与目标检查点匹配。要评估随仓库提供的方案 2 权重，可按下表复制并重命名。

| 来源 | 目标路径 |
| --- | --- |
| `models/ACDC_7_model.pth` | `code/model/UACFL/ACDC_UACFL_scheme2_7_labeled/self_train/unet_best_model.pth` |
| `models/PROMISE_7_model.pth` | `code/model/UACFL/PROMISE12_UACFL_scheme2_7_labeled/self_train/unet_best_model.pth` |
| `models/Kvasir_80_model.pth` | `code/model/UACFL/Kvasir_UACFL_scheme2_80_labeled/self_train/unet_best_model.pth` |

```bash
python code/test_all_acdc.py --exp UACFL --implementation_scheme 2 --labelnum 7 --gpu 0
python code/test_PROMISE12.py --exp UACFL --implementation_scheme 2 --labelnum 7 --gpu 0
python code/test_Kvasir.py --exp UACFL --implementation_scheme 2 --labelnum 80 --gpu 0
```

`test_all_acdc.py` 会逐个评估阶段目录中的检查点。只评估单个 ACDC 检查点时，可以用 `test_ACDC.py` 并传入相同的实验参数。

四个评估入口均固定使用三路测试时增强（原图、水平翻转和垂直翻转）。平均后的类别概率图先做双线性插值，再取预测类别。最大连通域过滤在 `test_ACDC.py` 中按切片进行，在 `test_all_acdc.py` 和 PROMISE12 中按三维体积进行，在 Kvasir-SEG 中按二维图像进行。共用实现见 [inference_postprocessing.py](code/utils/inference_postprocessing.py)。

## 致谢与许可证

项目参考了 [Bidirectional Copy-Paste](https://arxiv.org/abs/2305.00673)、[SS-Net](https://github.com/HiLab-git/SSL4MIS) 和 [CoraNet](https://github.com/koncle/CoraNet) 的方法或实现。项目采用 [MIT 许可证](LICENSE)。数据及第三方代码适用各自的许可和引用要求。
