# import argparse
# import json
# import logging
# import os
# import random
# import shutil
# import sys
# import time

# import numpy as np
# import torch
# import torch.backends.cudnn as cudnn
# import torch.nn as nn
# import torch.nn.functional as F
# import torch.optim as optim
# from torch.utils.data import DataLoader
# from torch.nn.modules.loss import CrossEntropyLoss
# from tqdm import tqdm
# from skimage.measure import label
# from dataloaders.dataset import TwoStreamBatchSampler
# from dataloaders.kvasir_dataset import KvasirDataset
# from networks.net_factory import uacfl_net
# from utils import losses, ramps

# try:
#     from tensorboardX import SummaryWriter
# except ImportError:
#     try:
#         from torch.utils.tensorboard import SummaryWriter
#     except ImportError:
#         class SummaryWriter:
#             """No-op fallback; training remains available without TensorBoard."""

#             def __init__(self, *args, **kwargs):
#                 logging.warning(
#                     "TensorBoard is unavailable; scalar summaries will not be written."
#                 )

#             def add_scalar(self, *args, **kwargs):
#                 pass

#             def close(self):
#                 pass

# CODE_DIR = os.path.dirname(os.path.abspath(__file__))

# parser = argparse.ArgumentParser()
# parser.add_argument('--root_path', type=str, default=os.path.join(CODE_DIR, 'data', 'Kvasir'),
#                     help='Kvasir-SEG processed H5 dataset path')
# parser.add_argument('--exp', type=str, default='UACFLnew', help='experiment_name')
# parser.add_argument('--model', type=str, default='unet', help='model_name')
# parser.add_argument('--implementation_scheme', type=int, default=2, choices=[1, 2],
#                     help='1: current implementation; 2: paper SSFM and HF-UASR')
# parser.add_argument('--pre_iterations', type=int, default=10000, help='maximum epoch number to train')
# parser.add_argument('--max_iterations', type=int, default=30000, help='maximum epoch number to train')
# parser.add_argument('--batch_size', type=int, default=24, help='batch_size per gpu')
# parser.add_argument('--deterministic', type=int, default=1, help='whether use deterministic training')
# parser.add_argument('--base_lr', type=float, default=0.01, help='segmentation network learning rate')
# parser.add_argument('--patch_size', type=int, nargs=2, default=[256, 256],
#                     metavar=('HEIGHT', 'WIDTH'), help='patch size of network input')
# parser.add_argument('--seed', type=int, default=1337, help='random seed')
# parser.add_argument('--num_classes', type=int, default=2, help='background and polyp')
# # label and unlabel
# parser.add_argument('--labeled_bs', type=int, default=12, help='labeled_batch_size per gpu')
# parser.add_argument('--labelnum', type=int, default=80,
#                     help='number of labeled training images; use 80 for 10%% or 160 for 20%%')
# parser.add_argument('--u_weight', type=float, default=0.5, help='weight of unlabeled pixels')
# # costs
# parser.add_argument('--gpu', type=str, default='0', help='GPU to use')
# parser.add_argument('--consistency', type=float, default=0.2, help='consistency')
# parser.add_argument('--consistency_rampup', type=float, default=200.0, help='consistency_rampup')
# parser.add_argument('--magnitude', type=float, default='6.0', help='magnitude')
# parser.add_argument('--s_param', type=int, default=6, help='multinum of random masks')
# parser.add_argument('--wavelet_weight', type=float, default=0.3,
#                     help='weight for wavelet boundary loss (Kvasir polyp boundary is softer than ACDC)')
# parser.add_argument('--cmc_weight', type=float, default=0.5,
#                     help='weight for cross-modal consistency (lowered for RGB endoscopy)')
# parser.add_argument('--cmc_weight_pre', type=float, default=0.0, help='weight for CMC in pre-train')
# parser.add_argument('--save_code_snapshot', type=int, default=1, help='whether to copy training code')
# parser.add_argument('--freq_branch_mode', type=str, default='low',
#                     choices=['zeros', 'low', 'detach'],
#                     help='CMC frequency branch spatial input: '
#                          "'zeros' (BCP-style, drops color; used by ACDC/PROMISE); "
#                          "'low' (preserves color/intensity via low-pass; recommended for RGB Kvasir); "
#                          "'detach' (keeps full x but stops gradient)")
# parser.add_argument('--polyp_class_weight', type=float, default=2.0,
#                     help='dice/ce weight on the polyp foreground class (background is fixed at 1.0)')
# parser.add_argument('--plabel_min_cc', type=int, default=64,
#                     help='minimum connected-component size (pixels) to keep in pseudo-labels; '
#                          '0 disables filtering; small values preserve multi-polyp cases')
# # Scheme-2-specific UASR hyperparameters (only used when implementation_scheme == 2).
# # Paper defaults are tuned for 4-class ACDC; on binary Kvasir the reliability
# # distribution is more bimodal, so we lower tau0 and slightly widen kappa/T so
# # that mid-confidence boundary pixels are not gated out.
# parser.add_argument('--uasr_tau0', type=float, default=None,
#                     help='UASR base threshold tau0 (scheme 2). '
#                          'Default: 0.55 for Kvasir binary, 0.7 for other cases.')
# parser.add_argument('--uasr_kappa', type=float, default=None,
#                     help='UASR saliency amplitude kappa (scheme 2). '
#                          'Default: 0.25 for Kvasir binary, 0.2 for other cases.')
# parser.add_argument('--uasr_temperature', type=float, default=None,
#                     help='UASR gate temperature T (scheme 2). '
#                          'Default: 0.15 for Kvasir binary, 0.1 for other cases.')

# args = parser.parse_args()

# # 二分类 Kvasir 上 max_entropy=log(2)≈0.693，reliability 分布更两极化，
# # UASR 若沿用 4 类 ACDC 默认阈值会把大量中等置信的边界像素直接门控成 0，
# # 而这些像素恰恰是息肉边缘最需要监督的地方。
# _uasr_defaults_kvasir_binary = {"tau0": 0.55, "kappa": 0.25, "temperature": 0.15}
# _uasr_defaults_generic = {"tau0": 0.7, "kappa": 0.2, "temperature": 0.1}
# _uasr_is_binary_kvasir = args.num_classes == 2
# _uasr_defaults = (
#     _uasr_defaults_kvasir_binary if _uasr_is_binary_kvasir else _uasr_defaults_generic
# )
# _uasr_tau0 = args.uasr_tau0 if args.uasr_tau0 is not None else _uasr_defaults["tau0"]
# _uasr_kappa = args.uasr_kappa if args.uasr_kappa is not None else _uasr_defaults["kappa"]
# _uasr_temp = (
#     args.uasr_temperature if args.uasr_temperature is not None
#     else _uasr_defaults["temperature"]
# )

# dice_loss = losses.DiceLoss(n_classes=args.num_classes)
# wavelet_boundary_loss = losses.WaveletBoundaryLoss(
#     num_classes=args.num_classes,
#     implementation_scheme=args.implementation_scheme,
#     tau0=_uasr_tau0,
#     kappa=_uasr_kappa,
#     temperature=_uasr_temp,
# )
# # 息肉像素少，通过 class weight 让前景在 Dice / CE 中贡献更大，
# # 减轻背景主导现象。ACDC 4 类不需要这个补偿，所以只在 Kvasir 脚本里加。
# # 注意：CE 权重要与 output 同 device，为避免和 CUDA_VISIBLE_DEVICES 交互
# # 引发的设备错配，放到 mix_loss 内部按需构造。
# _polyp_class_weights = [1.0, float(max(args.polyp_class_weight, 1e-3))]


# def create_model(args, ema=False):
#     return uacfl_net(
#         in_chns=3,
#         class_num=args.num_classes,
#         ema=ema,
#         use_wavelet=True,
#         implementation_scheme=args.implementation_scheme,
#         freq_branch_mode=args.freq_branch_mode,
#     )


# def forward_dual(model, x):
#     try:
#         out = model(x, return_dual=True)
#     except TypeError:
#         out = model(x)
#     if isinstance(out, tuple):
#         return out[0], out[1]
#     return out, out


# def cmc_mse_loss(
#         logits_teacher: torch.Tensor,
#         logits_student: torch.Tensor,
#         weight_map: torch.Tensor = None,
#         detach_teacher: bool = True,
# ):
#     if detach_teacher:
#         logits_teacher = logits_teacher.detach()
#     pt = torch.softmax(logits_teacher, dim=1)
#     ps = torch.softmax(logits_student, dim=1)
#     mse = (pt - ps).pow(2).sum(dim=1)
#     if weight_map is not None:
#         mse = mse * weight_map
#         denom = weight_map.sum() + 1e-6
#         return mse.sum() / denom
#     return mse.mean()


# def load_net(net, path):
#     state = torch.load(str(path))
#     net.load_state_dict(state['net'])


# def load_net_opt(net, optimizer, path):
#     state = torch.load(str(path))
#     net.load_state_dict(state['net'])
#     optimizer.load_state_dict(state['opt'])


# def save_net_opt(net, optimizer, path):
#     state = {
#         'net': net.state_dict(),
#         'opt': optimizer.state_dict(),
#     }
#     torch.save(state, str(path))


# def _safe_copy(src_path: str, dst_path: str):
#     try:
#         if src_path is None or (not os.path.exists(src_path)):
#             return False
#         os.makedirs(os.path.dirname(dst_path), exist_ok=True)
#         shutil.copy2(src_path, dst_path)
#         return True
#     except Exception as e:
#         logging.warning(f"[save_code_snapshot] Failed to copy {src_path} -> {dst_path}: {e}")
#         return False


# def save_code_snapshot(snapshot_dir: str, args):
#     if not getattr(args, "save_code_snapshot", 1):
#         return
#     try:
#         os.makedirs(snapshot_dir, exist_ok=True)
#         code_dir = os.path.join(snapshot_dir, "code_snapshot")
#         os.makedirs(code_dir, exist_ok=True)

#         this_file = os.path.abspath(__file__) if "__file__" in globals() else None
#         _safe_copy(this_file, os.path.join(
#             code_dir,
#             os.path.basename(this_file) if this_file else "Kvasir_UACFL_train.py",
#         ))

#         base_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
#         key_files = [
#             os.path.join(base_dir, "networks", "net_factory.py"),
#             os.path.join(base_dir, "utils", "losses.py"),
#             os.path.join(base_dir, "dataloaders", "kvasir_dataset.py"),
#         ]
#         for p in key_files:
#             rel_name = os.path.relpath(p, base_dir).replace("\\", "/")
#             dst = os.path.join(code_dir, rel_name)
#             _safe_copy(p, dst)

#         try:
#             with open(os.path.join(code_dir, "args.json"), "w", encoding="utf-8") as f:
#                 json.dump(vars(args), f, ensure_ascii=False, indent=2)
#         except Exception as e:
#             logging.warning(f"[save_code_snapshot] Failed to write args.json: {e}")
#     except Exception as e:
#         logging.warning(f"[save_code_snapshot] Failed to create code snapshot in {snapshot_dir}: {e}")


# def get_largest_cc(segmentation, num_classes):
#     device = segmentation.device
#     class_list = []
#     for i in range(1, num_classes):
#         temp_prob = segmentation == i * torch.ones_like(segmentation)
#         temp_prob = temp_prob.detach().cpu().numpy()
#         labels = label(temp_prob)
#         if labels.max() != 0:
#             largestCC = labels == np.argmax(np.bincount(labels.flat)[1:]) + 1
#             class_list.append(largestCC * i)
#         else:
#             class_list.append(temp_prob)

#     if not class_list:
#         return segmentation
#     largest_cc = np.sum(class_list, axis=0)
#     return torch.from_numpy(largest_cc).to(device=device)


# def get_2d_largest_cc(segmentation, num_classes):
#     device = segmentation.device
#     batch_list = []
#     N = segmentation.shape[0]
#     for i in range(0, N):
#         class_list = []
#         for c in range(1, num_classes):
#             temp_seg = segmentation[i]
#             temp_prob = torch.zeros_like(temp_seg)
#             temp_prob[temp_seg == c] = 1
#             temp_prob = temp_prob.detach().cpu().numpy()
#             labels = label(temp_prob)
#             if labels.max() != 0:
#                 largestCC = labels == np.argmax(np.bincount(labels.flat)[1:]) + 1
#                 class_list.append(largestCC * c)
#             else:
#                 class_list.append(temp_prob)

#         if class_list:
#             n_batch = np.sum(class_list, axis=0)
#         else:
#             n_batch = np.zeros_like(segmentation[i].detach().cpu().numpy())
#         batch_list.append(n_batch)

#     return torch.as_tensor(np.stack(batch_list), device=device, dtype=segmentation.dtype)


# def filter_small_2d_cc(segmentation, num_classes, min_size):
#     """去掉尺寸小于 min_size 的连通域，但同时保留多个较大的息肉块。

#     比 `get_2d_largest_cc` 更适合 Kvasir：镜面反光会把同一颗息肉打断，
#     图中也可能有多颗息肉，只保留最大 CC 会把这些正确前景抹掉。
#     """
#     if min_size <= 0:
#         return segmentation
#     device = segmentation.device
#     batch_list = []
#     N = segmentation.shape[0]
#     for i in range(0, N):
#         class_list = []
#         for c in range(1, num_classes):
#             temp_seg = segmentation[i]
#             temp_prob = torch.zeros_like(temp_seg)
#             temp_prob[temp_seg == c] = 1
#             temp_prob = temp_prob.detach().cpu().numpy().astype(np.uint8)
#             labels = label(temp_prob)
#             if labels.max() == 0:
#                 class_list.append(temp_prob)
#                 continue
#             component_sizes = np.bincount(labels.flat)
#             component_sizes[0] = 0  # 忽略背景
#             keep_ids = np.where(component_sizes >= int(min_size))[0]
#             if keep_ids.size == 0:
#                 # 若所有前景都比阈值小，退化为"保留最大 CC"，避免整张图零标签。
#                 keep_ids = np.array([int(np.argmax(component_sizes))])
#             keep_mask = np.isin(labels, keep_ids)
#             class_list.append(keep_mask.astype(np.uint8) * c)

#         if class_list:
#             n_batch = np.sum(class_list, axis=0)
#         else:
#             n_batch = np.zeros_like(segmentation[i].detach().cpu().numpy())
#         batch_list.append(n_batch)

#     return torch.as_tensor(np.stack(batch_list), device=device, dtype=segmentation.dtype)


# def get_kvasir_masks(output, nms=0, min_cc_size=0):
#     """把 logits 转成硬标签。

#     - nms=0（默认）：直接 argmax
#     - nms=1：只保留最大连通域（单目标场景，不推荐用于 Kvasir 伪标签）
#     - nms=2：按 min_cc_size 过滤小连通域，保留多个较大目标（推荐用于 Kvasir）
#     """
#     probs = F.softmax(output, dim=1)
#     _, probs = torch.max(probs, dim=1)
#     if nms == 1:
#         probs = get_2d_largest_cc(probs, num_classes=output.shape[1])
#     elif nms == 2:
#         probs = filter_small_2d_cc(
#             probs, num_classes=output.shape[1], min_size=int(min_cc_size)
#         )
#     return probs


# def get_current_consistency_weight(epoch):
#     return 5 * args.consistency * ramps.sigmoid_rampup(epoch, args.consistency_rampup)


# @torch.no_grad()
# def update_model_ema(model, ema_model, alpha):
#     for ema_param, param in zip(ema_model.parameters(), model.parameters()):
#         ema_param.data.mul_(alpha).add_((1 - alpha) * param.data)


# def generate_mask(img):
#     batch_size, channel, img_x, img_y = img.shape[0], img.shape[1], img.shape[2], img.shape[3]
#     loss_mask = torch.ones(batch_size, img_x, img_y, device=img.device)
#     mask = torch.ones(img_x, img_y, device=img.device)
#     patch_x, patch_y = int(img_x * 2 / 3), int(img_y * 2 / 3)
#     w = np.random.randint(0, img_x - patch_x)
#     h = np.random.randint(0, img_y - patch_y)
#     mask[w:w + patch_x, h:h + patch_y] = 0
#     loss_mask[:, w:w + patch_x, h:h + patch_y] = 0
#     return mask.long(), loss_mask.long()


# def random_mask(img, shrink_param=3):
#     batch_size, channel, img_x, img_y = img.shape[0], img.shape[1], img.shape[2], img.shape[3]
#     loss_mask = torch.ones(batch_size, img_x, img_y, device=img.device)
#     x_split, y_split = int(img_x / shrink_param), int(img_y / shrink_param)
#     patch_x, patch_y = int(img_x * 2 / (3 * shrink_param)), int(img_y * 2 / (3 * shrink_param))
#     mask = torch.ones(img_x, img_y, device=img.device)
#     for x_s in range(shrink_param):
#         for y_s in range(shrink_param):
#             w = np.random.randint(x_s * x_split, (x_s + 1) * x_split - patch_x)
#             h = np.random.randint(y_s * y_split, (y_s + 1) * y_split - patch_y)
#             mask[w:w + patch_x, h:h + patch_y] = 0
#             loss_mask[:, w:w + patch_x, h:h + patch_y] = 0
#     return mask.long(), loss_mask.long()


# def contact_mask(img):
#     batch_size, channel, img_x, img_y = img.shape[0], img.shape[1], img.shape[2], img.shape[3]
#     loss_mask = torch.ones(batch_size, img_x, img_y, device=img.device)
#     mask = torch.ones(img_x, img_y, device=img.device)
#     patch_y = int(img_y * 4 / 9)
#     h = np.random.randint(0, img_y - patch_y)
#     mask[h:h + patch_y, :] = 0
#     loss_mask[:, h:h + patch_y, :] = 0
#     return mask.long(), loss_mask.long()


# def mix_loss(output, img_l, patch_l, mask, l_weight=1.0, u_weight=0.5, unlab=False):
#     # Kvasir 是二分类且前景 (息肉) 占比很小，用 polyp_class_weight 显式放大前景类。
#     ce_weight = torch.tensor(
#         _polyp_class_weights, dtype=output.dtype, device=output.device
#     )
#     CE = nn.CrossEntropyLoss(reduction='none', weight=ce_weight)
#     img_l, patch_l = img_l.type(torch.int64), patch_l.type(torch.int64)
#     output_soft = F.softmax(output, dim=1)
#     image_weight, patch_weight = l_weight, u_weight
#     if unlab:
#         image_weight, patch_weight = u_weight, l_weight
#     patch_mask = 1 - mask
#     dice_weight = _polyp_class_weights  # 传给 DiceLoss 的 per-class 权重
#     loss_dice = dice_loss(
#         output_soft, img_l.unsqueeze(1), mask.unsqueeze(1), weight=dice_weight
#     ) * image_weight
#     loss_dice += dice_loss(
#         output_soft, patch_l.unsqueeze(1), patch_mask.unsqueeze(1), weight=dice_weight
#     ) * patch_weight
#     loss_ce = image_weight * (CE(output, img_l) * mask).sum() / (mask.sum() + 1e-16)
#     loss_ce += patch_weight * (CE(output, patch_l) * patch_mask).sum() / (patch_mask.sum() + 1e-16)
#     return loss_dice, loss_ce


# def kvasir_labeled_indices(dataset, labeled_image_count):
#     """Use a deterministic image-level labeled subset from train.txt."""
#     if not 0 < labeled_image_count < len(dataset):
#         raise ValueError(
#             "labelnum must be between 1 and {} for the Kvasir train split, got {}".format(
#                 len(dataset) - 1, labeled_image_count
#             )
#         )
#     labeled_indices = list(range(labeled_image_count))
#     unlabeled_indices = list(range(labeled_image_count, len(dataset)))
#     return labeled_indices, unlabeled_indices


# def worker_init_fn(worker_id):
#     random.seed(args.seed + worker_id)


# def validate_training_args(args):
#     if args.num_classes != 2:
#         raise ValueError("Kvasir polyp segmentation is binary: --num_classes must be 2.")
#     if args.batch_size <= args.labeled_bs or args.labeled_bs <= 0:
#         raise ValueError("--batch_size must be larger than --labeled_bs > 0.")
#     if args.labeled_bs % 2 != 0 or (args.batch_size - args.labeled_bs) % 2 != 0:
#         raise ValueError(
#             "The labeled and unlabeled batch sizes must both be even for paired mixing."
#         )


# @torch.no_grad()
# def validate_kvasir(model, data_loader):
#     model.eval()
#     dice_scores = []
#     for sampled_batch in data_loader:
#         image = sampled_batch["image"].cuda(non_blocking=True)
#         target = sampled_batch["label"].cuda(non_blocking=True)
#         output = model(image)
#         if isinstance(output, tuple):
#             output = output[0]
#         prediction = torch.argmax(torch.softmax(output, dim=1), dim=1)
#         for pred_item, target_item in zip(prediction, target):
#             pred_fg = pred_item == 1
#             target_fg = target_item == 1
#             denominator = pred_fg.sum() + target_fg.sum()
#             if denominator == 0:
#                 dice_scores.append(1.0)
#             else:
#                 intersection = torch.logical_and(pred_fg, target_fg).sum()
#                 dice_scores.append(
#                     float((2.0 * intersection.float() / denominator.float()).item())
#                 )
#     return float(np.mean(dice_scores))


# def pre_train(args, snapshot_path):
#     base_lr = args.base_lr
#     num_classes = args.num_classes
#     max_iterations = args.pre_iterations
#     os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
#     pre_trained_model = os.path.join(pre_snapshot_path, '{}_best_model.pth'.format(args.model))
#     labeled_sub_bs, unlabeled_sub_bs = int(args.labeled_bs / 2), int((args.batch_size - args.labeled_bs) / 2)

#     model = create_model(args)

#     db_train = KvasirDataset(
#         base_dir=args.root_path, split="train",
#         output_size=args.patch_size, augment=True,
#     )
#     db_val = KvasirDataset(
#         base_dir=args.root_path, split="val",
#         output_size=args.patch_size, augment=False,
#     )
#     total_images = len(db_train)
#     labeled_idxs, unlabeled_idxs = kvasir_labeled_indices(
#         db_train, args.labelnum
#     )
#     print(
#         "Total training images: {}, labeled images: {}, unlabeled images: {}".format(
#             total_images, len(labeled_idxs), len(unlabeled_idxs)
#         )
#     )
#     batch_sampler = TwoStreamBatchSampler(labeled_idxs, unlabeled_idxs, args.batch_size,
#                                           args.batch_size - args.labeled_bs)

#     # =============================================================
#     # [针对 Windows 优化 2] 增加 persistent_workers=True 和 prefetch_factor
#     # =============================================================
#     trainloader = DataLoader(db_train,
#                              batch_sampler=batch_sampler,
#                              num_workers=4,
#                              pin_memory=True,
#                              worker_init_fn=worker_init_fn,
#                              persistent_workers=True,  # 核心修改：保持进程存活
#                              prefetch_factor=2)  # 提前预取数据排队

#     valloader = DataLoader(
#         db_val, batch_size=8, shuffle=False, num_workers=1, pin_memory=True
#     )

#     optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001, nesterov=True)

#     writer = SummaryWriter(snapshot_path + '/log')
#     logging.info("Start pre_training")
#     logging.info("{} iterations per epoch".format(len(trainloader)))

#     model.train()

#     iter_num = 0
#     max_epoch = max_iterations // len(trainloader) + 1
#     best_performance = 0.0
#     iterator = tqdm(range(max_epoch), ncols=70)
#     for _ in iterator:
#         for _, sampled_batch in enumerate(trainloader):
#             volume_batch, label_batch = sampled_batch['image'], sampled_batch['label']
#             volume_batch, label_batch = volume_batch.cuda(), label_batch.cuda()

#             img_a, img_b = volume_batch[:labeled_sub_bs], volume_batch[labeled_sub_bs:args.labeled_bs]
#             lab_a, lab_b = label_batch[:labeled_sub_bs], label_batch[labeled_sub_bs:args.labeled_bs]

#             if random.random() > 0.5:
#                 img_mask, loss_mask = generate_mask(img_a)
#             else:
#                 img_mask, loss_mask = random_mask(img_a)

#             gt_mixl = lab_a * img_mask + lab_b * (1 - img_mask)
#             net_input = img_a * img_mask + img_b * (1 - img_mask)
#             out_int, out_freq = forward_dual(model, net_input)
#             loss_dice, loss_ce = mix_loss(out_int, lab_a, lab_b, loss_mask, u_weight=1.0, unlab=True)

#             wavelet_loss = wavelet_boundary_loss(out_int, gt_mixl)
#             cmc_loss = cmc_mse_loss(out_int, out_freq, detach_teacher=True)
#             consistency_weight = get_current_consistency_weight(iter_num // 150)
#             loss = (loss_dice + loss_ce) / 2
#             loss = loss + args.wavelet_weight * wavelet_loss
#             loss = loss + args.cmc_weight_pre * consistency_weight * cmc_loss

#             optimizer.zero_grad()
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             optimizer.step()

#             lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
#             for param_group in optimizer.param_groups:
#                 param_group['lr'] = lr_

#             iter_num += 1

#             writer.add_scalar('info/total_loss', loss, iter_num)
#             writer.add_scalar('info/mix_dice', loss_dice, iter_num)
#             writer.add_scalar('info/mix_ce', loss_ce, iter_num)
#             writer.add_scalar('info/wavelet_loss', wavelet_loss, iter_num)
#             writer.add_scalar('info/cmc_loss', cmc_loss, iter_num)
#             writer.add_scalar('info/lr', lr_, iter_num)

#             if iter_num % 20 == 0:
#                 logging.info('iteration %d: loss: %f, mix_dice: %f, mix_ce: %f, wavelet: %f, lr: %f' % (iter_num, loss,
#                                                                                                         loss_dice,
#                                                                                                         loss_ce,
#                                                                                                         wavelet_loss,
#                                                                                                         lr_))

#             if iter_num > 0 and iter_num % 200 == 0:
#                 model.eval()
#                 performance = validate_kvasir(model, valloader)
#                 writer.add_scalar('info/val_mean_dice', performance, iter_num)

#                 if performance > best_performance:
#                     best_performance = performance
#                     save_best_path = os.path.join(snapshot_path, '{}_best_model.pth'.format(args.model))
#                     save_net_opt(model, optimizer, save_best_path)

#                 if performance > 0.9:
#                     save_mode_path = os.path.join(snapshot_path,
#                                                   'iter_{}_dice_{}.pth'.format(iter_num, round(performance, 4)))
#                     save_net_opt(model, optimizer, save_mode_path)

#                 logging.info(
#                     'iteration %d : mean_dice : %f | best_dice : %f' % (iter_num, performance, best_performance))
#                 model.train()

#             if iter_num >= max_iterations:
#                 break
#         if iter_num >= max_iterations:
#             iterator.close()
#             break
#     writer.close()


# def self_train(args, pre_snapshot_path, snapshot_path):
#     base_lr = args.base_lr
#     num_classes = args.num_classes
#     max_iterations = args.max_iterations
#     os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
#     pre_trained_model = os.path.join(pre_snapshot_path, '{}_best_model.pth'.format(args.model))
#     labeled_sub_bs, unlabeled_sub_bs = int(args.labeled_bs / 2), int((args.batch_size - args.labeled_bs) / 2)

#     model = create_model(args)
#     ema_model = create_model(args, ema=True)

#     db_train = KvasirDataset(
#         base_dir=args.root_path, split="train",
#         output_size=args.patch_size, augment=True,
#     )
#     db_val = KvasirDataset(
#         base_dir=args.root_path, split="val",
#         output_size=args.patch_size, augment=False,
#     )
#     total_images = len(db_train)
#     labeled_idxs, unlabeled_idxs = kvasir_labeled_indices(
#         db_train, args.labelnum
#     )
#     print(
#         "Total training images: {}, labeled images: {}, unlabeled images: {}".format(
#             total_images, len(labeled_idxs), len(unlabeled_idxs)
#         )
#     )
#     batch_sampler = TwoStreamBatchSampler(labeled_idxs, unlabeled_idxs, args.batch_size,
#                                           args.batch_size - args.labeled_bs)

#     # =============================================================
#     # [针对 Windows 优化 2] 同上，self_train 也要修改 DataLoader
#     # =============================================================
#     trainloader = DataLoader(db_train,
#                              batch_sampler=batch_sampler,
#                              num_workers=4,
#                              pin_memory=True,
#                              worker_init_fn=worker_init_fn,
#                              persistent_workers=True,
#                              prefetch_factor=2)

#     valloader = DataLoader(
#         db_val, batch_size=8, shuffle=False, num_workers=1, pin_memory=True
#     )

#     optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001, nesterov=True)
#     load_net(ema_model, pre_trained_model)
#     load_net_opt(model, optimizer, pre_trained_model)
#     logging.info("Loaded from {}".format(pre_trained_model))

#     writer = SummaryWriter(snapshot_path + '/log')
#     logging.info("Start self_training")
#     logging.info("{} iterations per epoch".format(len(trainloader)))

#     model.train()
#     ema_model.train()

#     iter_num = 0
#     max_epoch = max_iterations // len(trainloader) + 1
#     best_performance = 0.0
#     iterator = tqdm(range(max_epoch), ncols=70)
#     for _ in iterator:
#         for _, sampled_batch in enumerate(trainloader):
#             volume_batch, label_batch = sampled_batch['image'], sampled_batch['label']
#             volume_batch, label_batch = volume_batch.cuda(), label_batch.cuda()

#             img_a, img_b = volume_batch[:labeled_sub_bs], volume_batch[labeled_sub_bs:args.labeled_bs]
#             uimg_a, uimg_b = volume_batch[args.labeled_bs:args.labeled_bs + unlabeled_sub_bs], volume_batch[
#                 args.labeled_bs + unlabeled_sub_bs:]
#             ulab_a, ulab_b = label_batch[args.labeled_bs:args.labeled_bs + unlabeled_sub_bs], label_batch[
#                 args.labeled_bs + unlabeled_sub_bs:]
#             lab_a, lab_b = label_batch[:labeled_sub_bs], label_batch[labeled_sub_bs:args.labeled_bs]

#             with torch.no_grad():
#                 pre_a = ema_model(uimg_a)
#                 pre_b = ema_model(uimg_b)

#                 if isinstance(pre_a, tuple):
#                     pre_a, pre_b = pre_a[0], pre_b[0]

#                 prob_a = F.softmax(pre_a, dim=1)
#                 prob_b = F.softmax(pre_b, dim=1)

#                 max_entropy = np.log(num_classes)
#                 entropy_a = -torch.sum(prob_a * torch.log(prob_a + 1e-6), dim=1)
#                 entropy_b = -torch.sum(prob_b * torch.log(prob_b + 1e-6), dim=1)

#                 weight_a = 1.0 - entropy_a / max_entropy
#                 weight_b = 1.0 - entropy_b / max_entropy

#                 # 用"过滤小 CC"代替"最大 CC"，避免多息肉/镜面反光断裂被误删。
#                 plab_a = get_kvasir_masks(pre_a, nms=2, min_cc_size=args.plabel_min_cc)
#                 plab_b = get_kvasir_masks(pre_b, nms=2, min_cc_size=args.plabel_min_cc)

#                 if random.random() > 0.5:
#                     img_mask, loss_mask = generate_mask(img_a)
#                 else:
#                     img_mask, loss_mask = random_mask(img_a, shrink_param=3)

#                 mask_expanded = img_mask.unsqueeze(0).repeat(unlabeled_sub_bs, 1, 1).float()
#                 weight_map_unl = weight_a * mask_expanded + torch.ones_like(weight_a) * (1 - mask_expanded)
#                 weight_map_l = torch.ones_like(weight_b) * mask_expanded + weight_b * (1 - mask_expanded)

#             consistency_weight = get_current_consistency_weight(iter_num // 150)

#             net_input_unl = uimg_a * img_mask + img_a * (1 - img_mask)
#             net_input_l = img_b * img_mask + uimg_b * (1 - img_mask)

#             out_unl_int, out_unl_freq = forward_dual(model, net_input_unl)
#             out_l_int, out_l_freq = forward_dual(model, net_input_l)

#             unl_dice, unl_ce = mix_loss(
#                 out_unl_int, plab_a, lab_a, loss_mask,
#                 u_weight=args.u_weight, unlab=True,
#             )
#             l_dice, l_ce = mix_loss(
#                 out_l_int, lab_b, plab_b, loss_mask,
#                 u_weight=args.u_weight,
#             )

#             loss_ce = unl_ce + l_ce
#             loss_dice = unl_dice + l_dice

#             wavelet_target_unl = plab_a * img_mask + lab_a * (1 - img_mask)
#             wavelet_target_l = lab_b * img_mask + plab_b * (1 - img_mask)

#             wavelet_loss_unl = wavelet_boundary_loss(
#                 out_unl_int, wavelet_target_unl, weight_map=weight_map_unl,
#             )
#             wavelet_loss_l = wavelet_boundary_loss(
#                 out_l_int, wavelet_target_l, weight_map=weight_map_l,
#             )
#             wavelet_loss = 0.5 * (wavelet_loss_unl + wavelet_loss_l)

#             cmc_unl = cmc_mse_loss(
#                 out_unl_int, out_unl_freq,
#                 weight_map=weight_map_unl, detach_teacher=True,
#             )
#             cmc_l = cmc_mse_loss(
#                 out_l_int, out_l_freq,
#                 weight_map=weight_map_l, detach_teacher=True,
#             )
#             cmc_loss = 0.5 * (cmc_unl + cmc_l)

#             loss = (loss_dice + loss_ce) / 2
#             loss = loss + args.wavelet_weight * wavelet_loss
#             loss = loss + args.cmc_weight * consistency_weight * cmc_loss

#             optimizer.zero_grad()
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
#             optimizer.step()

#             lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
#             for param_group in optimizer.param_groups:
#                 param_group['lr'] = lr_

#             iter_num += 1
#             update_model_ema(model, ema_model, 0.999)

#             writer.add_scalar('info/total_loss', loss, iter_num)
#             writer.add_scalar('info/mix_dice', loss_dice, iter_num)
#             writer.add_scalar('info/mix_ce', loss_ce, iter_num)
#             writer.add_scalar('info/consistency_weight', consistency_weight, iter_num)
#             writer.add_scalar('info/wavelet_loss', wavelet_loss, iter_num)
#             writer.add_scalar('info/cmc_loss', cmc_loss, iter_num)
#             writer.add_scalar('info/lr', lr_, iter_num)

#             if iter_num % 20 == 0:
#                 logging.info('iteration %d: loss: %f, mix_dice: %f, mix_ce: %f, wavelet: %f, lr: %f' % (iter_num, loss,
#                                                                                                         loss_dice,
#                                                                                                         loss_ce,
#                                                                                                         wavelet_loss,
#                                                                                                         lr_))

#             if iter_num > 0 and iter_num % 500 == 0:
#                 ema_model.eval()
#                 model.eval()
#                 performance = validate_kvasir(ema_model, valloader)
#                 writer.add_scalar('info/val_mean_dice', performance, iter_num)

#                 if performance > best_performance:
#                     best_performance = performance
#                     save_best_path = os.path.join(snapshot_path, '{}_best_model.pth'.format(args.model))
#                     save_net_opt(ema_model, optimizer, save_best_path)

#                 if performance > 0.9:
#                     save_mode_path = os.path.join(snapshot_path,
#                                                   'iter_{}_dice_{}.pth'.format(iter_num, round(performance, 4)))
#                     save_net_opt(ema_model, optimizer, save_mode_path)

#                 logging.info(
#                     'iteration %d : mean_dice : %f | best_dice : %f' % (iter_num, performance, best_performance))
#                 model.train()
#                 ema_model.train()

#             if iter_num >= max_iterations:
#                 break
#         if iter_num >= max_iterations:
#             iterator.close()
#             break
#     writer.close()


# if __name__ == "__main__":
#     validate_training_args(args)
#     if args.deterministic:
#         # 补充建议：如果你不在乎复现的绝对精度，想要更快的卷积速度
#         # 建议你在运行时加上参数 --deterministic 0
#         cudnn.benchmark = False
#         cudnn.deterministic = True
#         random.seed(args.seed)
#         np.random.seed(args.seed)
#         torch.manual_seed(args.seed)
#         torch.cuda.manual_seed(args.seed)

#     experiment_name = (
#         args.exp if args.implementation_scheme == 1
#         else "{}_scheme2".format(args.exp)
#     )
#     experiment_dir = os.path.join(
#         CODE_DIR, "model", "UACFL",
#         "Kvasir_{}_{}_labeled".format(experiment_name, args.labelnum),
#     )
#     pre_snapshot_path = os.path.join(experiment_dir, "pre_train")
#     self_snapshot_path = os.path.join(experiment_dir, "self_train")
#     for snapshot_path in [pre_snapshot_path, self_snapshot_path]:
#         if not os.path.exists(snapshot_path):
#             os.makedirs(snapshot_path)

#     save_code_snapshot(pre_snapshot_path, args)
#     save_code_snapshot(self_snapshot_path, args)

#     logging.basicConfig(filename=pre_snapshot_path + "/log.txt", level=logging.INFO,
#                         format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
#     logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
#     logging.info(str(args))
#     logging.info(
#         "Implementation scheme %d: %s",
#         args.implementation_scheme,
#         "current MFP + reliability-weighted boundary Dice"
#         if args.implementation_scheme == 1
#         else "paper SSFM + HF-adaptive UASR",
#     )
#     pre_train(args, pre_snapshot_path)

#     logging.basicConfig(filename=self_snapshot_path + "/log.txt", level=logging.INFO,
#                         format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
#     logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
#     logging.info(str(args))
#     self_train(args, pre_snapshot_path, self_snapshot_path)
import argparse
import json
import logging
import os
import random
import shutil
import sys
import time

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.nn.modules.loss import CrossEntropyLoss
from tqdm import tqdm
from skimage.measure import label
from dataloaders.dataset import TwoStreamBatchSampler
from dataloaders.kvasir_dataset import KvasirDataset
from networks.net_factory import uacfl_net
from utils import losses, ramps

try:
    from tensorboardX import SummaryWriter
except ImportError:
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        class SummaryWriter:
            """No-op fallback; training remains available without TensorBoard."""

            def __init__(self, *args, **kwargs):
                logging.warning(
                    "TensorBoard is unavailable; scalar summaries will not be written."
                )

            def add_scalar(self, *args, **kwargs):
                pass

            def close(self):
                pass

CODE_DIR = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser()
parser.add_argument('--root_path', type=str, default=os.path.join(CODE_DIR, 'data', 'Kvasir'),
                    help='Kvasir-SEG processed H5 dataset path')
parser.add_argument('--exp', type=str, default='UACFLnew2', help='experiment_name')
parser.add_argument('--model', type=str, default='unet', help='model_name')
parser.add_argument('--implementation_scheme', type=int, default=2, choices=[1, 2],
                    help='1: current implementation; 2: paper SSFM and HF-UASR')
parser.add_argument('--pre_iterations', type=int, default=10000, help='maximum epoch number to train')
parser.add_argument('--max_iterations', type=int, default=30000, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=24, help='batch_size per gpu')
parser.add_argument('--deterministic', type=int, default=1, help='whether use deterministic training')
parser.add_argument('--base_lr', type=float, default=0.01, help='segmentation network learning rate')
parser.add_argument('--patch_size', type=int, nargs=2, default=[256, 256],
                    metavar=('HEIGHT', 'WIDTH'), help='patch size of network input')
parser.add_argument('--seed', type=int, default=1337, help='random seed')
parser.add_argument('--num_classes', type=int, default=2, help='background and polyp')
# label and unlabel
parser.add_argument('--labeled_bs', type=int, default=12, help='labeled_batch_size per gpu')
parser.add_argument('--labelnum', type=int, default=80,
                    help='number of labeled training images; use 80 for 10%% or 160 for 20%%')
parser.add_argument('--u_weight', type=float, default=0.5, help='weight of unlabeled pixels')
# costs
parser.add_argument('--gpu', type=str, default='0', help='GPU to use')
parser.add_argument('--consistency', type=float, default=0.2, help='consistency')
parser.add_argument('--consistency_rampup', type=float, default=100.0,
                    help='consistency_rampup (Kvasir has only 30k iters vs ACDC 60k, '
                         'so faster ramp gives CMC more full-strength updates)')
parser.add_argument('--magnitude', type=float, default='6.0', help='magnitude')
parser.add_argument('--s_param', type=int, default=6, help='multinum of random masks')
# 与 ACDC 保持一致：这两个是 UACFL 相对 BCP 的核心增量，不要降。
parser.add_argument('--wavelet_weight', type=float, default=0.5,
                    help='weight for wavelet boundary loss (kept at ACDC value)')
parser.add_argument('--cmc_weight', type=float, default=1.0,
                    help='weight for cross-modal consistency (kept at ACDC value)')
parser.add_argument('--cmc_weight_pre', type=float, default=0.0, help='weight for CMC in pre-train')
parser.add_argument('--save_code_snapshot', type=int, default=1, help='whether to copy training code')
parser.add_argument('--freq_branch_mode', type=str, default='noise',
                    choices=['zeros', 'low', 'detach', 'noise'],
                    help='CMC frequency branch spatial input:\n'
                         "  'noise' (RECOMMENDED for RGB Kvasir): x + sigma*N(0,1). "
                         "Preserves color AND keeps the CMC gradient signal alive.\n"
                         "  'zeros' (original, ACDC/PROMISE default): drops color, "
                         "harmful on RGB.\n"
                         "  'low' (deprecated for Kvasir): low-pass. Because "
                         "low + Σ highs ≈ x, the network trivially reconstructs x "
                         "from the high-freq channels and CMC MSE collapses to ~0.\n"
                         "  'detach': stop gradient on x; barely perturbs output.")
parser.add_argument('--freq_branch_noise_sigma', type=float, default=0.5,
                    help="sigma for 'noise' freq_branch_mode; images are RGB-normalised "
                         '(mean/std across dataset), so a value around 0.3~0.7 is a moderate '
                         'perturbation that preserves polyp color while giving CMC real signal.')
# 前景加权和 CC 过滤默认关掉，保持和 ACDC 版本行为一致；确认 UACFL 核心
# 增量能拉到 +2 pt 之后再按需打开做进一步增益尝试。
parser.add_argument('--polyp_class_weight', type=float, default=1.0,
                    help='dice/ce weight on the polyp foreground class '
                         '(1.0 == ACDC-parity; try 1.5~2.0 only if the model is under-predicting)')
parser.add_argument('--plabel_min_cc', type=int, default=0,
                    help='minimum connected-component size (pixels) to keep in pseudo-labels; '
                         '0 disables filtering (recommended default: multi-polyp friendly, '
                         'because we skip the largest-CC step entirely). '
                         'Set to 32~64 only if you see many small false-positive components.')
# Scheme-2-specific UASR hyperparameters (only used when implementation_scheme == 2).
# Paper defaults are tuned for 4-class ACDC; on binary Kvasir the reliability
# distribution is more bimodal, so we lower tau0 and slightly widen kappa/T so
# that mid-confidence boundary pixels are not gated out.
parser.add_argument('--uasr_tau0', type=float, default=None,
                    help='UASR base threshold tau0 (scheme 2). '
                         'Default: 0.55 for Kvasir binary, 0.7 for other cases.')
parser.add_argument('--uasr_kappa', type=float, default=None,
                    help='UASR saliency amplitude kappa (scheme 2). '
                         'Default: 0.25 for Kvasir binary, 0.2 for other cases.')
parser.add_argument('--uasr_temperature', type=float, default=None,
                    help='UASR gate temperature T (scheme 2). '
                         'Default: 0.15 for Kvasir binary, 0.1 for other cases.')

args = parser.parse_args()

# 二分类 Kvasir 上 max_entropy=log(2)≈0.693，reliability 分布更两极化，
# UASR 若沿用 4 类 ACDC 默认阈值会把大量中等置信的边界像素直接门控成 0，
# 而这些像素恰恰是息肉边缘最需要监督的地方。
_uasr_defaults_kvasir_binary = {"tau0": 0.55, "kappa": 0.25, "temperature": 0.15}
_uasr_defaults_generic = {"tau0": 0.7, "kappa": 0.2, "temperature": 0.1}
_uasr_is_binary_kvasir = args.num_classes == 2
_uasr_defaults = (
    _uasr_defaults_kvasir_binary if _uasr_is_binary_kvasir else _uasr_defaults_generic
)
_uasr_tau0 = args.uasr_tau0 if args.uasr_tau0 is not None else _uasr_defaults["tau0"]
_uasr_kappa = args.uasr_kappa if args.uasr_kappa is not None else _uasr_defaults["kappa"]
_uasr_temp = (
    args.uasr_temperature if args.uasr_temperature is not None
    else _uasr_defaults["temperature"]
)

dice_loss = losses.DiceLoss(n_classes=args.num_classes)
wavelet_boundary_loss = losses.WaveletBoundaryLoss(
    num_classes=args.num_classes,
    implementation_scheme=args.implementation_scheme,
    tau0=_uasr_tau0,
    kappa=_uasr_kappa,
    temperature=_uasr_temp,
)
# 息肉像素少，通过 class weight 让前景在 Dice / CE 中贡献更大，
# 减轻背景主导现象。ACDC 4 类不需要这个补偿，所以只在 Kvasir 脚本里加。
# 注意：CE 权重要与 output 同 device，为避免和 CUDA_VISIBLE_DEVICES 交互
# 引发的设备错配，放到 mix_loss 内部按需构造。
_polyp_class_weights = [1.0, float(max(args.polyp_class_weight, 1e-3))]


def create_model(args, ema=False):
    return uacfl_net(
        in_chns=3,
        class_num=args.num_classes,
        ema=ema,
        use_wavelet=True,
        implementation_scheme=args.implementation_scheme,
        freq_branch_mode=args.freq_branch_mode,
        freq_branch_noise_sigma=args.freq_branch_noise_sigma,
    )


def forward_dual(model, x):
    try:
        out = model(x, return_dual=True)
    except TypeError:
        out = model(x)
    if isinstance(out, tuple):
        return out[0], out[1]
    return out, out


def cmc_mse_loss(
        logits_teacher: torch.Tensor,
        logits_student: torch.Tensor,
        weight_map: torch.Tensor = None,
        detach_teacher: bool = True,
):
    if detach_teacher:
        logits_teacher = logits_teacher.detach()
    pt = torch.softmax(logits_teacher, dim=1)
    ps = torch.softmax(logits_student, dim=1)
    mse = (pt - ps).pow(2).sum(dim=1)
    if weight_map is not None:
        mse = mse * weight_map
        denom = weight_map.sum() + 1e-6
        return mse.sum() / denom
    return mse.mean()


def load_net(net, path):
    state = torch.load(str(path))
    net.load_state_dict(state['net'])


def load_net_opt(net, optimizer, path):
    state = torch.load(str(path))
    net.load_state_dict(state['net'])
    optimizer.load_state_dict(state['opt'])


def save_net_opt(net, optimizer, path):
    state = {
        'net': net.state_dict(),
        'opt': optimizer.state_dict(),
    }
    torch.save(state, str(path))


def _safe_copy(src_path: str, dst_path: str):
    try:
        if src_path is None or (not os.path.exists(src_path)):
            return False
        os.makedirs(os.path.dirname(dst_path), exist_ok=True)
        shutil.copy2(src_path, dst_path)
        return True
    except Exception as e:
        logging.warning(f"[save_code_snapshot] Failed to copy {src_path} -> {dst_path}: {e}")
        return False


def save_code_snapshot(snapshot_dir: str, args):
    if not getattr(args, "save_code_snapshot", 1):
        return
    try:
        os.makedirs(snapshot_dir, exist_ok=True)
        code_dir = os.path.join(snapshot_dir, "code_snapshot")
        os.makedirs(code_dir, exist_ok=True)

        this_file = os.path.abspath(__file__) if "__file__" in globals() else None
        _safe_copy(this_file, os.path.join(
            code_dir,
            os.path.basename(this_file) if this_file else "Kvasir_UACFL_train.py",
        ))

        base_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
        key_files = [
            os.path.join(base_dir, "networks", "net_factory.py"),
            os.path.join(base_dir, "utils", "losses.py"),
            os.path.join(base_dir, "dataloaders", "kvasir_dataset.py"),
        ]
        for p in key_files:
            rel_name = os.path.relpath(p, base_dir).replace("\\", "/")
            dst = os.path.join(code_dir, rel_name)
            _safe_copy(p, dst)

        try:
            with open(os.path.join(code_dir, "args.json"), "w", encoding="utf-8") as f:
                json.dump(vars(args), f, ensure_ascii=False, indent=2)
        except Exception as e:
            logging.warning(f"[save_code_snapshot] Failed to write args.json: {e}")
    except Exception as e:
        logging.warning(f"[save_code_snapshot] Failed to create code snapshot in {snapshot_dir}: {e}")


def get_largest_cc(segmentation, num_classes):
    device = segmentation.device
    class_list = []
    for i in range(1, num_classes):
        temp_prob = segmentation == i * torch.ones_like(segmentation)
        temp_prob = temp_prob.detach().cpu().numpy()
        labels = label(temp_prob)
        if labels.max() != 0:
            largestCC = labels == np.argmax(np.bincount(labels.flat)[1:]) + 1
            class_list.append(largestCC * i)
        else:
            class_list.append(temp_prob)

    if not class_list:
        return segmentation
    largest_cc = np.sum(class_list, axis=0)
    return torch.from_numpy(largest_cc).to(device=device)


def get_2d_largest_cc(segmentation, num_classes):
    device = segmentation.device
    batch_list = []
    N = segmentation.shape[0]
    for i in range(0, N):
        class_list = []
        for c in range(1, num_classes):
            temp_seg = segmentation[i]
            temp_prob = torch.zeros_like(temp_seg)
            temp_prob[temp_seg == c] = 1
            temp_prob = temp_prob.detach().cpu().numpy()
            labels = label(temp_prob)
            if labels.max() != 0:
                largestCC = labels == np.argmax(np.bincount(labels.flat)[1:]) + 1
                class_list.append(largestCC * c)
            else:
                class_list.append(temp_prob)

        if class_list:
            n_batch = np.sum(class_list, axis=0)
        else:
            n_batch = np.zeros_like(segmentation[i].detach().cpu().numpy())
        batch_list.append(n_batch)

    return torch.as_tensor(np.stack(batch_list), device=device, dtype=segmentation.dtype)


def filter_small_2d_cc(segmentation, num_classes, min_size):
    """去掉尺寸小于 min_size 的连通域，但同时保留多个较大的息肉块。

    比 `get_2d_largest_cc` 更适合 Kvasir：镜面反光会把同一颗息肉打断，
    图中也可能有多颗息肉，只保留最大 CC 会把这些正确前景抹掉。
    """
    if min_size <= 0:
        return segmentation
    device = segmentation.device
    batch_list = []
    N = segmentation.shape[0]
    for i in range(0, N):
        class_list = []
        for c in range(1, num_classes):
            temp_seg = segmentation[i]
            temp_prob = torch.zeros_like(temp_seg)
            temp_prob[temp_seg == c] = 1
            temp_prob = temp_prob.detach().cpu().numpy().astype(np.uint8)
            labels = label(temp_prob)
            if labels.max() == 0:
                class_list.append(temp_prob)
                continue
            component_sizes = np.bincount(labels.flat)
            component_sizes[0] = 0  # 忽略背景
            keep_ids = np.where(component_sizes >= int(min_size))[0]
            if keep_ids.size == 0:
                # 若所有前景都比阈值小，退化为"保留最大 CC"，避免整张图零标签。
                keep_ids = np.array([int(np.argmax(component_sizes))])
            keep_mask = np.isin(labels, keep_ids)
            class_list.append(keep_mask.astype(np.uint8) * c)

        if class_list:
            n_batch = np.sum(class_list, axis=0)
        else:
            n_batch = np.zeros_like(segmentation[i].detach().cpu().numpy())
        batch_list.append(n_batch)

    return torch.as_tensor(np.stack(batch_list), device=device, dtype=segmentation.dtype)


def get_kvasir_masks(output, nms=0, min_cc_size=0):
    """把 logits 转成硬标签。

    - nms=0（默认）：直接 argmax
    - nms=1：只保留最大连通域（单目标场景，不推荐用于 Kvasir 伪标签）
    - nms=2：按 min_cc_size 过滤小连通域，保留多个较大目标（推荐用于 Kvasir）
    """
    probs = F.softmax(output, dim=1)
    _, probs = torch.max(probs, dim=1)
    if nms == 1:
        probs = get_2d_largest_cc(probs, num_classes=output.shape[1])
    elif nms == 2:
        probs = filter_small_2d_cc(
            probs, num_classes=output.shape[1], min_size=int(min_cc_size)
        )
    return probs


def get_current_consistency_weight(epoch):
    return 5 * args.consistency * ramps.sigmoid_rampup(epoch, args.consistency_rampup)


@torch.no_grad()
def update_model_ema(model, ema_model, alpha):
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_((1 - alpha) * param.data)


def generate_mask(img):
    batch_size, channel, img_x, img_y = img.shape[0], img.shape[1], img.shape[2], img.shape[3]
    loss_mask = torch.ones(batch_size, img_x, img_y, device=img.device)
    mask = torch.ones(img_x, img_y, device=img.device)
    patch_x, patch_y = int(img_x * 2 / 3), int(img_y * 2 / 3)
    w = np.random.randint(0, img_x - patch_x)
    h = np.random.randint(0, img_y - patch_y)
    mask[w:w + patch_x, h:h + patch_y] = 0
    loss_mask[:, w:w + patch_x, h:h + patch_y] = 0
    return mask.long(), loss_mask.long()


def random_mask(img, shrink_param=3):
    batch_size, channel, img_x, img_y = img.shape[0], img.shape[1], img.shape[2], img.shape[3]
    loss_mask = torch.ones(batch_size, img_x, img_y, device=img.device)
    x_split, y_split = int(img_x / shrink_param), int(img_y / shrink_param)
    patch_x, patch_y = int(img_x * 2 / (3 * shrink_param)), int(img_y * 2 / (3 * shrink_param))
    mask = torch.ones(img_x, img_y, device=img.device)
    for x_s in range(shrink_param):
        for y_s in range(shrink_param):
            w = np.random.randint(x_s * x_split, (x_s + 1) * x_split - patch_x)
            h = np.random.randint(y_s * y_split, (y_s + 1) * y_split - patch_y)
            mask[w:w + patch_x, h:h + patch_y] = 0
            loss_mask[:, w:w + patch_x, h:h + patch_y] = 0
    return mask.long(), loss_mask.long()


def contact_mask(img):
    batch_size, channel, img_x, img_y = img.shape[0], img.shape[1], img.shape[2], img.shape[3]
    loss_mask = torch.ones(batch_size, img_x, img_y, device=img.device)
    mask = torch.ones(img_x, img_y, device=img.device)
    patch_y = int(img_y * 4 / 9)
    h = np.random.randint(0, img_y - patch_y)
    mask[h:h + patch_y, :] = 0
    loss_mask[:, h:h + patch_y, :] = 0
    return mask.long(), loss_mask.long()


def mix_loss(output, img_l, patch_l, mask, l_weight=1.0, u_weight=0.5, unlab=False):
    # Kvasir 是二分类且前景 (息肉) 占比很小，用 polyp_class_weight 显式放大前景类。
    ce_weight = torch.tensor(
        _polyp_class_weights, dtype=output.dtype, device=output.device
    )
    CE = nn.CrossEntropyLoss(reduction='none', weight=ce_weight)
    img_l, patch_l = img_l.type(torch.int64), patch_l.type(torch.int64)
    output_soft = F.softmax(output, dim=1)
    image_weight, patch_weight = l_weight, u_weight
    if unlab:
        image_weight, patch_weight = u_weight, l_weight
    patch_mask = 1 - mask
    dice_weight = _polyp_class_weights  # 传给 DiceLoss 的 per-class 权重
    loss_dice = dice_loss(
        output_soft, img_l.unsqueeze(1), mask.unsqueeze(1), weight=dice_weight
    ) * image_weight
    loss_dice += dice_loss(
        output_soft, patch_l.unsqueeze(1), patch_mask.unsqueeze(1), weight=dice_weight
    ) * patch_weight
    loss_ce = image_weight * (CE(output, img_l) * mask).sum() / (mask.sum() + 1e-16)
    loss_ce += patch_weight * (CE(output, patch_l) * patch_mask).sum() / (patch_mask.sum() + 1e-16)
    return loss_dice, loss_ce


def kvasir_labeled_indices(dataset, labeled_image_count):
    """Use a deterministic image-level labeled subset from train.txt."""
    if not 0 < labeled_image_count < len(dataset):
        raise ValueError(
            "labelnum must be between 1 and {} for the Kvasir train split, got {}".format(
                len(dataset) - 1, labeled_image_count
            )
        )
    labeled_indices = list(range(labeled_image_count))
    unlabeled_indices = list(range(labeled_image_count, len(dataset)))
    return labeled_indices, unlabeled_indices


def worker_init_fn(worker_id):
    random.seed(args.seed + worker_id)


def validate_training_args(args):
    if args.num_classes != 2:
        raise ValueError("Kvasir polyp segmentation is binary: --num_classes must be 2.")
    if args.batch_size <= args.labeled_bs or args.labeled_bs <= 0:
        raise ValueError("--batch_size must be larger than --labeled_bs > 0.")
    if args.labeled_bs % 2 != 0 or (args.batch_size - args.labeled_bs) % 2 != 0:
        raise ValueError(
            "The labeled and unlabeled batch sizes must both be even for paired mixing."
        )


@torch.no_grad()
def validate_kvasir(model, data_loader):
    model.eval()
    dice_scores = []
    for sampled_batch in data_loader:
        image = sampled_batch["image"].cuda(non_blocking=True)
        target = sampled_batch["label"].cuda(non_blocking=True)
        output = model(image)
        if isinstance(output, tuple):
            output = output[0]
        prediction = torch.argmax(torch.softmax(output, dim=1), dim=1)
        for pred_item, target_item in zip(prediction, target):
            pred_fg = pred_item == 1
            target_fg = target_item == 1
            denominator = pred_fg.sum() + target_fg.sum()
            if denominator == 0:
                dice_scores.append(1.0)
            else:
                intersection = torch.logical_and(pred_fg, target_fg).sum()
                dice_scores.append(
                    float((2.0 * intersection.float() / denominator.float()).item())
                )
    return float(np.mean(dice_scores))


def pre_train(args, snapshot_path):
    base_lr = args.base_lr
    num_classes = args.num_classes
    max_iterations = args.pre_iterations
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    pre_trained_model = os.path.join(pre_snapshot_path, '{}_best_model.pth'.format(args.model))
    labeled_sub_bs, unlabeled_sub_bs = int(args.labeled_bs / 2), int((args.batch_size - args.labeled_bs) / 2)

    model = create_model(args)

    db_train = KvasirDataset(
        base_dir=args.root_path, split="train",
        output_size=args.patch_size, augment=True,
    )
    db_val = KvasirDataset(
        base_dir=args.root_path, split="val",
        output_size=args.patch_size, augment=False,
    )
    total_images = len(db_train)
    labeled_idxs, unlabeled_idxs = kvasir_labeled_indices(
        db_train, args.labelnum
    )
    print(
        "Total training images: {}, labeled images: {}, unlabeled images: {}".format(
            total_images, len(labeled_idxs), len(unlabeled_idxs)
        )
    )
    batch_sampler = TwoStreamBatchSampler(labeled_idxs, unlabeled_idxs, args.batch_size,
                                          args.batch_size - args.labeled_bs)

    # =============================================================
    # [针对 Windows 优化 2] 增加 persistent_workers=True 和 prefetch_factor
    # =============================================================
    trainloader = DataLoader(db_train,
                             batch_sampler=batch_sampler,
                             num_workers=4,
                             pin_memory=True,
                             worker_init_fn=worker_init_fn,
                             persistent_workers=True,  # 核心修改：保持进程存活
                             prefetch_factor=2)  # 提前预取数据排队

    valloader = DataLoader(
        db_val, batch_size=8, shuffle=False, num_workers=1, pin_memory=True
    )

    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001, nesterov=True)

    writer = SummaryWriter(snapshot_path + '/log')
    logging.info("Start pre_training")
    logging.info("{} iterations per epoch".format(len(trainloader)))

    model.train()

    iter_num = 0
    max_epoch = max_iterations // len(trainloader) + 1
    best_performance = 0.0
    iterator = tqdm(range(max_epoch), ncols=70)
    for _ in iterator:
        for _, sampled_batch in enumerate(trainloader):
            volume_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            volume_batch, label_batch = volume_batch.cuda(), label_batch.cuda()

            img_a, img_b = volume_batch[:labeled_sub_bs], volume_batch[labeled_sub_bs:args.labeled_bs]
            lab_a, lab_b = label_batch[:labeled_sub_bs], label_batch[labeled_sub_bs:args.labeled_bs]

            if random.random() > 0.5:
                img_mask, loss_mask = generate_mask(img_a)
            else:
                img_mask, loss_mask = random_mask(img_a)

            gt_mixl = lab_a * img_mask + lab_b * (1 - img_mask)
            net_input = img_a * img_mask + img_b * (1 - img_mask)
            out_int, out_freq = forward_dual(model, net_input)
            loss_dice, loss_ce = mix_loss(out_int, lab_a, lab_b, loss_mask, u_weight=1.0, unlab=True)

            wavelet_loss = wavelet_boundary_loss(out_int, gt_mixl)
            cmc_loss = cmc_mse_loss(out_int, out_freq, detach_teacher=True)
            consistency_weight = get_current_consistency_weight(iter_num // 150)
            loss = (loss_dice + loss_ce) / 2
            loss = loss + args.wavelet_weight * wavelet_loss
            loss = loss + args.cmc_weight_pre * consistency_weight * cmc_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_

            iter_num += 1

            writer.add_scalar('info/total_loss', loss, iter_num)
            writer.add_scalar('info/mix_dice', loss_dice, iter_num)
            writer.add_scalar('info/mix_ce', loss_ce, iter_num)
            writer.add_scalar('info/wavelet_loss', wavelet_loss, iter_num)
            writer.add_scalar('info/cmc_loss', cmc_loss, iter_num)
            writer.add_scalar('info/lr', lr_, iter_num)

            if iter_num % 20 == 0:
                logging.info('iteration %d: loss: %f, mix_dice: %f, mix_ce: %f, wavelet: %f, lr: %f' % (iter_num, loss,
                                                                                                        loss_dice,
                                                                                                        loss_ce,
                                                                                                        wavelet_loss,
                                                                                                        lr_))

            if iter_num > 0 and iter_num % 200 == 0:
                model.eval()
                performance = validate_kvasir(model, valloader)
                writer.add_scalar('info/val_mean_dice', performance, iter_num)

                if performance > best_performance:
                    best_performance = performance
                    save_best_path = os.path.join(snapshot_path, '{}_best_model.pth'.format(args.model))
                    save_net_opt(model, optimizer, save_best_path)

                if performance > 0.9:
                    save_mode_path = os.path.join(snapshot_path,
                                                  'iter_{}_dice_{}.pth'.format(iter_num, round(performance, 4)))
                    save_net_opt(model, optimizer, save_mode_path)

                logging.info(
                    'iteration %d : mean_dice : %f | best_dice : %f' % (iter_num, performance, best_performance))
                model.train()

            if iter_num >= max_iterations:
                break
        if iter_num >= max_iterations:
            iterator.close()
            break
    writer.close()


def self_train(args, pre_snapshot_path, snapshot_path):
    base_lr = args.base_lr
    num_classes = args.num_classes
    max_iterations = args.max_iterations
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    pre_trained_model = os.path.join(pre_snapshot_path, '{}_best_model.pth'.format(args.model))
    labeled_sub_bs, unlabeled_sub_bs = int(args.labeled_bs / 2), int((args.batch_size - args.labeled_bs) / 2)

    model = create_model(args)
    ema_model = create_model(args, ema=True)

    db_train = KvasirDataset(
        base_dir=args.root_path, split="train",
        output_size=args.patch_size, augment=True,
    )
    db_val = KvasirDataset(
        base_dir=args.root_path, split="val",
        output_size=args.patch_size, augment=False,
    )
    total_images = len(db_train)
    labeled_idxs, unlabeled_idxs = kvasir_labeled_indices(
        db_train, args.labelnum
    )
    print(
        "Total training images: {}, labeled images: {}, unlabeled images: {}".format(
            total_images, len(labeled_idxs), len(unlabeled_idxs)
        )
    )
    batch_sampler = TwoStreamBatchSampler(labeled_idxs, unlabeled_idxs, args.batch_size,
                                          args.batch_size - args.labeled_bs)

    # =============================================================
    # [针对 Windows 优化 2] 同上，self_train 也要修改 DataLoader
    # =============================================================
    trainloader = DataLoader(db_train,
                             batch_sampler=batch_sampler,
                             num_workers=4,
                             pin_memory=True,
                             worker_init_fn=worker_init_fn,
                             persistent_workers=True,
                             prefetch_factor=2)

    valloader = DataLoader(
        db_val, batch_size=8, shuffle=False, num_workers=1, pin_memory=True
    )

    optimizer = optim.SGD(model.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.0001, nesterov=True)
    load_net(ema_model, pre_trained_model)
    load_net_opt(model, optimizer, pre_trained_model)
    logging.info("Loaded from {}".format(pre_trained_model))

    writer = SummaryWriter(snapshot_path + '/log')
    logging.info("Start self_training")
    logging.info("{} iterations per epoch".format(len(trainloader)))

    model.train()
    ema_model.train()

    iter_num = 0
    max_epoch = max_iterations // len(trainloader) + 1
    best_performance = 0.0
    iterator = tqdm(range(max_epoch), ncols=70)
    for _ in iterator:
        for _, sampled_batch in enumerate(trainloader):
            volume_batch, label_batch = sampled_batch['image'], sampled_batch['label']
            volume_batch, label_batch = volume_batch.cuda(), label_batch.cuda()

            img_a, img_b = volume_batch[:labeled_sub_bs], volume_batch[labeled_sub_bs:args.labeled_bs]
            uimg_a, uimg_b = volume_batch[args.labeled_bs:args.labeled_bs + unlabeled_sub_bs], volume_batch[
                args.labeled_bs + unlabeled_sub_bs:]
            ulab_a, ulab_b = label_batch[args.labeled_bs:args.labeled_bs + unlabeled_sub_bs], label_batch[
                args.labeled_bs + unlabeled_sub_bs:]
            lab_a, lab_b = label_batch[:labeled_sub_bs], label_batch[labeled_sub_bs:args.labeled_bs]

            with torch.no_grad():
                pre_a = ema_model(uimg_a)
                pre_b = ema_model(uimg_b)

                if isinstance(pre_a, tuple):
                    pre_a, pre_b = pre_a[0], pre_b[0]

                prob_a = F.softmax(pre_a, dim=1)
                prob_b = F.softmax(pre_b, dim=1)

                max_entropy = np.log(num_classes)
                entropy_a = -torch.sum(prob_a * torch.log(prob_a + 1e-6), dim=1)
                entropy_b = -torch.sum(prob_b * torch.log(prob_b + 1e-6), dim=1)

                weight_a = 1.0 - entropy_a / max_entropy
                weight_b = 1.0 - entropy_b / max_entropy

                # 用"过滤小 CC"代替"最大 CC"，避免多息肉/镜面反光断裂被误删。
                plab_a = get_kvasir_masks(pre_a, nms=2, min_cc_size=args.plabel_min_cc)
                plab_b = get_kvasir_masks(pre_b, nms=2, min_cc_size=args.plabel_min_cc)

                if random.random() > 0.5:
                    img_mask, loss_mask = generate_mask(img_a)
                else:
                    img_mask, loss_mask = random_mask(img_a, shrink_param=3)

                mask_expanded = img_mask.unsqueeze(0).repeat(unlabeled_sub_bs, 1, 1).float()
                weight_map_unl = weight_a * mask_expanded + torch.ones_like(weight_a) * (1 - mask_expanded)
                weight_map_l = torch.ones_like(weight_b) * mask_expanded + weight_b * (1 - mask_expanded)

            consistency_weight = get_current_consistency_weight(iter_num // 150)

            net_input_unl = uimg_a * img_mask + img_a * (1 - img_mask)
            net_input_l = img_b * img_mask + uimg_b * (1 - img_mask)

            out_unl_int, out_unl_freq = forward_dual(model, net_input_unl)
            out_l_int, out_l_freq = forward_dual(model, net_input_l)

            unl_dice, unl_ce = mix_loss(
                out_unl_int, plab_a, lab_a, loss_mask,
                u_weight=args.u_weight, unlab=True,
            )
            l_dice, l_ce = mix_loss(
                out_l_int, lab_b, plab_b, loss_mask,
                u_weight=args.u_weight,
            )

            loss_ce = unl_ce + l_ce
            loss_dice = unl_dice + l_dice

            wavelet_target_unl = plab_a * img_mask + lab_a * (1 - img_mask)
            wavelet_target_l = lab_b * img_mask + plab_b * (1 - img_mask)

            wavelet_loss_unl = wavelet_boundary_loss(
                out_unl_int, wavelet_target_unl, weight_map=weight_map_unl,
            )
            wavelet_loss_l = wavelet_boundary_loss(
                out_l_int, wavelet_target_l, weight_map=weight_map_l,
            )
            wavelet_loss = 0.5 * (wavelet_loss_unl + wavelet_loss_l)

            cmc_unl = cmc_mse_loss(
                out_unl_int, out_unl_freq,
                weight_map=weight_map_unl, detach_teacher=True,
            )
            cmc_l = cmc_mse_loss(
                out_l_int, out_l_freq,
                weight_map=weight_map_l, detach_teacher=True,
            )
            cmc_loss = 0.5 * (cmc_unl + cmc_l)

            loss = (loss_dice + loss_ce) / 2
            loss = loss + args.wavelet_weight * wavelet_loss
            loss = loss + args.cmc_weight * consistency_weight * cmc_loss

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_

            iter_num += 1
            update_model_ema(model, ema_model, 0.999)

            writer.add_scalar('info/total_loss', loss, iter_num)
            writer.add_scalar('info/mix_dice', loss_dice, iter_num)
            writer.add_scalar('info/mix_ce', loss_ce, iter_num)
            writer.add_scalar('info/consistency_weight', consistency_weight, iter_num)
            writer.add_scalar('info/wavelet_loss', wavelet_loss, iter_num)
            writer.add_scalar('info/cmc_loss', cmc_loss, iter_num)
            writer.add_scalar('info/lr', lr_, iter_num)

            if iter_num % 20 == 0:
                logging.info('iteration %d: loss: %f, mix_dice: %f, mix_ce: %f, wavelet: %f, lr: %f' % (iter_num, loss,
                                                                                                        loss_dice,
                                                                                                        loss_ce,
                                                                                                        wavelet_loss,
                                                                                                        lr_))

            if iter_num > 0 and iter_num % 500 == 0:
                ema_model.eval()
                model.eval()
                performance = validate_kvasir(ema_model, valloader)
                writer.add_scalar('info/val_mean_dice', performance, iter_num)

                if performance > best_performance:
                    best_performance = performance
                    save_best_path = os.path.join(snapshot_path, '{}_best_model.pth'.format(args.model))
                    save_net_opt(ema_model, optimizer, save_best_path)

                if performance > 0.9:
                    save_mode_path = os.path.join(snapshot_path,
                                                  'iter_{}_dice_{}.pth'.format(iter_num, round(performance, 4)))
                    save_net_opt(ema_model, optimizer, save_mode_path)

                logging.info(
                    'iteration %d : mean_dice : %f | best_dice : %f' % (iter_num, performance, best_performance))
                model.train()
                ema_model.train()

            if iter_num >= max_iterations:
                break
        if iter_num >= max_iterations:
            iterator.close()
            break
    writer.close()


if __name__ == "__main__":
    validate_training_args(args)
    if args.deterministic:
        # 补充建议：如果你不在乎复现的绝对精度，想要更快的卷积速度
        # 建议你在运行时加上参数 --deterministic 0
        cudnn.benchmark = False
        cudnn.deterministic = True
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed(args.seed)

    experiment_name = (
        args.exp if args.implementation_scheme == 1
        else "{}_scheme2".format(args.exp)
    )
    experiment_dir = os.path.join(
        CODE_DIR, "model", "UACFL",
        "Kvasir_{}_{}_labeled".format(experiment_name, args.labelnum),
    )
    pre_snapshot_path = os.path.join(experiment_dir, "pre_train")
    self_snapshot_path = os.path.join(experiment_dir, "self_train")
    for snapshot_path in [pre_snapshot_path, self_snapshot_path]:
        if not os.path.exists(snapshot_path):
            os.makedirs(snapshot_path)

    save_code_snapshot(pre_snapshot_path, args)
    save_code_snapshot(self_snapshot_path, args)

    logging.basicConfig(filename=pre_snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    logging.info(
        "Implementation scheme %d: %s",
        args.implementation_scheme,
        "current MFP + reliability-weighted boundary Dice"
        if args.implementation_scheme == 1
        else "paper SSFM + HF-adaptive UASR",
    )
    pre_train(args, pre_snapshot_path)

    logging.basicConfig(filename=self_snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))
    self_train(args, pre_snapshot_path, self_snapshot_path)
