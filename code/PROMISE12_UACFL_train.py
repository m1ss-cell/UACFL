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
from torchvision import transforms
from tqdm import tqdm
from skimage.measure import label
from dataloaders.dataset import BaseDataSets, RandomGenerator, TwoStreamBatchSampler
from networks.net_factory import uacfl_net
from utils import losses, ramps, val_2d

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
parser.add_argument('--root_path', type=str, default=os.path.join(CODE_DIR, 'data', 'PROMISE'),
                    help='PROMISE12 dataset path')
parser.add_argument('--exp', type=str, default='UACFL', help='experiment_name')
parser.add_argument('--model', type=str, default='unet', help='model_name')
parser.add_argument('--implementation_scheme', type=int, default=2, choices=[1, 2],
                    help='1: current implementation; 2: paper SSFM and HF-UASR')
parser.add_argument('--pre_iterations', type=int, default=6000, help='maximum epoch number to train')
parser.add_argument('--max_iterations', type=int, default=40000, help='maximum epoch number to train')
parser.add_argument('--batch_size', type=int, default=24, help='batch_size per gpu')
parser.add_argument('--deterministic', type=int, default=1, help='whether use deterministic training')
parser.add_argument('--base_lr', type=float, default=0.01, help='segmentation network learning rate')
parser.add_argument('--patch_size', type=int, nargs=2, default=[256, 256],
                    metavar=('HEIGHT', 'WIDTH'), help='patch size of network input')
parser.add_argument('--seed', type=int, default=1337, help='random seed')
parser.add_argument('--num_classes', type=int, default=2, help='background and prostate')
# label and unlabel
parser.add_argument('--labeled_bs', type=int, default=12, help='labeled_batch_size per gpu')
parser.add_argument('--labelnum', type=int, default=7,
                    help='number of labeled training cases; use 4 for about 10%% or 7 for 20%%')
parser.add_argument('--u_weight', type=float, default=0.5, help='weight of unlabeled pixels')
# costs
parser.add_argument('--gpu', type=str, default='0', help='GPU to use')
parser.add_argument('--consistency', type=float, default=0.2, help='consistency')
parser.add_argument('--consistency_rampup', type=float, default=200.0, help='consistency_rampup')
parser.add_argument('--magnitude', type=float, default='6.0', help='magnitude')
parser.add_argument('--s_param', type=int, default=6, help='multinum of random masks')
parser.add_argument('--wavelet_weight', type=float, default=0.5, help='weight for wavelet boundary loss')
parser.add_argument('--cmc_weight', type=float, default=1.0, help='weight for cross-modal consistency')
parser.add_argument('--cmc_weight_pre', type=float, default=0.0, help='weight for CMC in pre-train')
parser.add_argument('--save_code_snapshot', type=int, default=1, help='whether to copy training code')

args = parser.parse_args()

dice_loss = losses.DiceLoss(n_classes=args.num_classes)
wavelet_boundary_loss = losses.WaveletBoundaryLoss(
    num_classes=args.num_classes,
    implementation_scheme=args.implementation_scheme,
)


def create_model(args, ema=False):
    return uacfl_net(
        in_chns=1,
        class_num=args.num_classes,
        ema=ema,
        use_wavelet=True,
        implementation_scheme=args.implementation_scheme,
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
            os.path.basename(this_file) if this_file else "PROMISE12_UACFL_train.py",
        ))

        base_dir = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
        key_files = [
            os.path.join(base_dir, "networks", "net_factory.py"),
            os.path.join(base_dir, "utils", "losses.py"),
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


def get_promise_masks(output, nms=0):
    probs = F.softmax(output, dim=1)
    _, probs = torch.max(probs, dim=1)
    if nms == 1:
        probs = get_2d_largest_cc(probs, num_classes=output.shape[1])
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
    CE = nn.CrossEntropyLoss(reduction='none')
    img_l, patch_l = img_l.type(torch.int64), patch_l.type(torch.int64)
    output_soft = F.softmax(output, dim=1)
    image_weight, patch_weight = l_weight, u_weight
    if unlab:
        image_weight, patch_weight = u_weight, l_weight
    patch_mask = 1 - mask
    loss_dice = dice_loss(output_soft, img_l.unsqueeze(1), mask.unsqueeze(1)) * image_weight
    loss_dice += dice_loss(output_soft, patch_l.unsqueeze(1), patch_mask.unsqueeze(1)) * patch_weight
    loss_ce = image_weight * (CE(output, img_l) * mask).sum() / (mask.sum() + 1e-16)
    loss_ce += patch_weight * (CE(output, patch_l) * patch_mask).sum() / (patch_mask.sum() + 1e-16)
    return loss_dice, loss_ce


def promise_labeled_indices(dataset, labeled_case_count):
    """Select labeled data by case, never by a hard-coded slice count."""
    case_names = [name.split("_slice_")[0] for name in dataset.sample_list]
    ordered_cases = sorted(set(case_names))
    if not 0 < labeled_case_count < len(ordered_cases):
        raise ValueError(
            "labelnum must be between 1 and {} for the current PROMISE12 split, got {}".format(
                len(ordered_cases) - 1, labeled_case_count
            )
        )
    labeled_cases = set(ordered_cases[:labeled_case_count])
    labeled_indices = [
        idx for idx, case_name in enumerate(case_names) if case_name in labeled_cases
    ]
    unlabeled_indices = [
        idx for idx, case_name in enumerate(case_names) if case_name not in labeled_cases
    ]
    return labeled_indices, unlabeled_indices, sorted(labeled_cases)


def worker_init_fn(worker_id):
    random.seed(args.seed + worker_id)


def validate_training_args(args):
    if args.num_classes != 2:
        raise ValueError("PROMISE12 is binary: --num_classes must be 2.")
    if args.batch_size <= args.labeled_bs or args.labeled_bs <= 0:
        raise ValueError("--batch_size must be larger than --labeled_bs > 0.")
    if args.labeled_bs % 2 != 0 or (args.batch_size - args.labeled_bs) % 2 != 0:
        raise ValueError(
            "The labeled and unlabeled batch sizes must both be even for paired mixing."
        )


def pre_train(args, snapshot_path):
    base_lr = args.base_lr
    num_classes = args.num_classes
    max_iterations = args.pre_iterations
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    pre_trained_model = os.path.join(pre_snapshot_path, '{}_best_model.pth'.format(args.model))
    labeled_sub_bs, unlabeled_sub_bs = int(args.labeled_bs / 2), int((args.batch_size - args.labeled_bs) / 2)

    model = create_model(args)

    db_train = BaseDataSets(base_dir=args.root_path,
                            split="train",
                            num=None,
                            transform=transforms.Compose([
                                RandomGenerator(args.patch_size)
                            ]))
    db_val = BaseDataSets(base_dir=args.root_path, split="val")
    total_slices = len(db_train)
    labeled_idxs, unlabeled_idxs, labeled_cases = promise_labeled_indices(
        db_train, args.labelnum
    )
    print(
        "Total slices: {}, labeled slices: {}, labeled cases: {}".format(
            total_slices, len(labeled_idxs), ",".join(labeled_cases)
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

    valloader = DataLoader(db_val, batch_size=1, shuffle=False, num_workers=1)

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
                metric_list = 0.0
                for _, sampled_batch in enumerate(valloader):
                    metric_i = val_2d.test_single_volume(sampled_batch["image"], sampled_batch["label"], model,
                                                         classes=num_classes)
                    metric_list += np.array(metric_i)
                metric_list = metric_list / len(db_val)
                performance = np.mean(metric_list, axis=0)[0]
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

    db_train = BaseDataSets(base_dir=args.root_path,
                            split="train",
                            num=None,
                            transform=transforms.Compose([
                                RandomGenerator(args.patch_size)
                            ]))
    db_val = BaseDataSets(base_dir=args.root_path, split="val")
    total_slices = len(db_train)
    labeled_idxs, unlabeled_idxs, labeled_cases = promise_labeled_indices(
        db_train, args.labelnum
    )
    print(
        "Total slices: {}, labeled slices: {}, labeled cases: {}".format(
            total_slices, len(labeled_idxs), ",".join(labeled_cases)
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

    valloader = DataLoader(db_val, batch_size=1, shuffle=False, num_workers=1)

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

                plab_a = get_promise_masks(pre_a, nms=1)
                plab_b = get_promise_masks(pre_b, nms=1)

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
                metric_list = 0.0
                for _, sampled_batch in enumerate(valloader):
                    metric_i = val_2d.test_single_volume(sampled_batch["image"], sampled_batch["label"], ema_model,
                                                         classes=num_classes)
                    metric_list += np.array(metric_i)
                metric_list = metric_list / len(db_val)
                performance = np.mean(metric_list, axis=0)[0]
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
        "PROMISE12_{}_{}_labeled".format(experiment_name, args.labelnum),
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
