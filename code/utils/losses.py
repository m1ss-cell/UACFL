import torch
from torch.nn import functional as F
import torch.nn as nn
import contextlib
import pdb
import numpy as np

class mask_DiceLoss(nn.Module):
    def __init__(self, nclass, class_weights=None, smooth=1e-5):
        super(mask_DiceLoss, self).__init__()
        self.smooth = smooth
        if class_weights is None:
            # default weight is all 1
            self.class_weights = nn.Parameter(torch.ones((1, nclass)).type(torch.float32), requires_grad=False)
        else:
            class_weights = np.array(class_weights)
            assert nclass == class_weights.shape[0]
            self.class_weights = nn.Parameter(torch.tensor(class_weights, dtype=torch.float32), requires_grad=False)

    def prob_forward(self, pred, target, mask=None):
        size = pred.size()
        N, nclass = size[0], size[1]
        # N x C x H x W
        pred_one_hot = pred.view(N, nclass, -1)
        target = target.view(N, 1, -1)
        target_one_hot = to_one_hot(target.type(torch.long), nclass).type(torch.float32)

        # N x C x H x W
        inter = pred_one_hot * target_one_hot
        union = pred_one_hot + target_one_hot

        if mask is not None:
            mask = mask.view(N, 1, -1)
            inter = (inter.view(N, nclass, -1) * mask).sum(2)
            union = (union.view(N, nclass, -1) * mask).sum(2)
        else:
            # N x C
            inter = inter.view(N, nclass, -1).sum(2)
            union = union.view(N, nclass, -1).sum(2)

        # smooth to prevent overfitting
        # [https://github.com/pytorch/pytorch/issues/1249]
        # NxC
        dice = (2 * inter + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()

    def forward(self, logits, target, mask=None):
        size = logits.size()
        N, nclass = size[0], size[1]

        logits = logits.view(N, nclass, -1)
        target = target.view(N, 1, -1)

        pred, nclass = get_probability(logits)

        # N x C x H x W
        pred_one_hot = pred
        target_one_hot = to_one_hot(target.type(torch.long), nclass).type(torch.float32)

        # N x C x H x W
        inter = pred_one_hot * target_one_hot
        union = pred_one_hot + target_one_hot

        if mask is not None:
            mask = mask.view(N, 1, -1)
            inter = (inter.view(N, nclass, -1) * mask).sum(2)
            union = (union.view(N, nclass, -1) * mask).sum(2)
        else:
            # N x C
            inter = inter.view(N, nclass, -1).sum(2)
            union = union.view(N, nclass, -1).sum(2)

        # smooth to prevent overfitting
        # [https://github.com/pytorch/pytorch/issues/1249]
        # NxC
        dice = (2 * inter + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()

class DiceLoss(nn.Module):
    def __init__(self, n_classes):
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes

    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor == i * torch.ones_like(input_tensor)
            tensor_list.append(temp_prob)
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def _dice_loss(self, score, target):
        target = target.float()
        smooth = 1e-10
        intersect = torch.sum(score * target)
        y_sum = torch.sum(target * target)
        z_sum = torch.sum(score * score)
        loss = (2 * intersect + smooth ) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss
    
    def _dice_mask_loss(self, score, target, mask):
        target = target.float()
        mask = mask.float()
        smooth = 1e-10
        intersect = torch.sum(score * target * mask)
        y_sum = torch.sum(target * target * mask)
        z_sum = torch.sum(score * score * mask)
        loss = (2 * intersect + smooth ) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss

    def forward(self, inputs, target, mask=None, weight=None, softmax=False):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        target = self._one_hot_encoder(target)
        if weight is None:
            weight = [1] * self.n_classes
        assert inputs.size() == target.size(), 'predict & target shape do not match'
        class_wise_dice = []
        loss = 0.0
        if mask is not None:
            # bug found by @CamillerFerros at github issue#25
            mask = mask.repeat(1, self.n_classes, 1, 1).type(torch.float32)
            for i in range(0, self.n_classes): 
                dice = self._dice_mask_loss(inputs[:, i], target[:, i], mask[:, i])
                class_wise_dice.append(1.0 - dice.item())
                loss += dice * weight[i]
        else:
            for i in range(0, self.n_classes):
                dice = self._dice_loss(inputs[:, i], target[:, i])
                class_wise_dice.append(1.0 - dice.item())
                loss += dice * weight[i]
        return loss / self.n_classes


class CrossEntropyLoss(nn.Module):
    def __init__(self, n_classes):
        super(CrossEntropyLoss, self).__init__()
        self.class_num = n_classes

    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.class_num):
            temp_prob = input_tensor == i * torch.ones_like(input_tensor)
            tensor_list.append(temp_prob)
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()
    
    def _one_hot_mask_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.class_num):
            temp_prob = input_tensor * i == i * torch.ones_like(input_tensor)
            tensor_list.append(temp_prob)
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def _ce_loss(slef, score, target, mask):
        target = target.float()
        loss = (-target * torch.log(score) * mask.float()).sum() / (mask.sum() + 1e-16)
        return loss

    def forward(self, inputs, target, mask):
        inputs = torch.softmax(inputs, dim=1)
        target = self._one_hot_encoder(target)
        mask = self._one_hot_mask_encoder(mask)
        loss = 0.0
        for i in range(0, self.class_num):
            loss += self._ce_loss(inputs[:,i], target[:, i], mask[:, i])
        return loss / self.class_num 


def to_one_hot(tensor, nClasses):
    """ Input tensor : Nx1xHxW
    :param tensor:
    :param nClasses:
    :return:
    """
    assert tensor.max().item() < nClasses, 'one hot tensor.max() = {} < {}'.format(torch.max(tensor), nClasses)
    assert tensor.min().item() >= 0, 'one hot tensor.min() = {} < {}'.format(tensor.min(), 0)

    size = list(tensor.size())
    assert size[1] == 1
    size[1] = nClasses
    one_hot = torch.zeros(*size)
    if tensor.is_cuda:
        one_hot = one_hot.cuda(tensor.device)
    one_hot = one_hot.scatter_(1, tensor, 1)
    return one_hot


def get_probability(logits):
    """ Get probability from logits, if the channel of logits is 1 then use sigmoid else use softmax.
    :param logits: [N, C, H, W] or [N, C, D, H, W]
    :return: prediction and class num
    """
    size = logits.size()
    # N x 1 x H x W
    if size[1] > 1:
        pred = F.softmax(logits, dim=1)
        nclass = size[1]
    else:
        pred = F.sigmoid(logits)
        pred = torch.cat([1 - pred, pred], 1)
        nclass = 2
    return pred, nclass

class Dice_Loss(nn.Module):
    def __init__(self, nclass, class_weights=None, smooth=1e-5):
        super(Dice_Loss, self).__init__()
        self.smooth = smooth
        if class_weights is None:
            # default weight is all 1
            self.class_weights = nn.Parameter(torch.ones((1, nclass)).type(torch.float32), requires_grad=False)
        else:
            class_weights = np.array(class_weights)
            assert nclass == class_weights.shape[0]
            self.class_weights = nn.Parameter(torch.tensor(class_weights, dtype=torch.float32), requires_grad=False)

    def prob_forward(self, pred, target, mask=None):
        size = pred.size()
        N, nclass = size[0], size[1]
        # N x C x H x W
        pred_one_hot = pred.view(N, nclass, -1)
        target = target.view(N, 1, -1)
        target_one_hot = to_one_hot(target.type(torch.long), nclass).type(torch.float32)

        # N x C x H x W
        inter = pred_one_hot * target_one_hot
        union = pred_one_hot + target_one_hot

        if mask is not None:
            mask = mask.view(N, 1, -1)
            inter = (inter.view(N, nclass, -1) * mask).sum(2)
            union = (union.view(N, nclass, -1) * mask).sum(2)
        else:
            # N x C
            inter = inter.view(N, nclass, -1).sum(2)
            union = union.view(N, nclass, -1).sum(2)

        # smooth to prevent overfitting
        # [https://github.com/pytorch/pytorch/issues/1249]
        # NxC
        dice = (2 * inter + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()

    def forward(self, logits, target, mask=None):
        size = logits.size()
        N, nclass = size[0], size[1]

        logits = logits.view(N, nclass, -1)
        target = target.view(N, 1, -1)

        pred, nclass = get_probability(logits)

        # N x C x H x W
        pred_one_hot = pred
        target_one_hot = to_one_hot(target.type(torch.long), nclass).type(torch.float32)

        # N x C x H x W
        inter = pred_one_hot * target_one_hot
        union = pred_one_hot + target_one_hot

        if mask is not None:
            mask = mask.view(N, 1, -1)
            inter = (inter.view(N, nclass, -1) * mask).sum(2)
            union = (union.view(N, nclass, -1) * mask).sum(2)
        else:
            # N x C
            inter = inter.view(N, nclass, -1).sum(2)
            union = union.view(N, nclass, -1).sum(2)

        # smooth to prevent overfitting
        # [https://github.com/pytorch/pytorch/issues/1249]
        # NxC
        dice = (2 * inter + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()

def Binary_dice_loss(predictive, target, ep=1e-8):
    intersection = 2 * torch.sum(predictive * target) + ep
    union = torch.sum(predictive) + torch.sum(target) + ep
    loss = 1 - intersection / union
    return loss

class softDiceLoss(nn.Module):
    def __init__(self, n_classes):
        super(softDiceLoss, self).__init__()
        self.n_classes = n_classes

    def _dice_loss(self, score, target):
        target = target.float()
        smooth = 1e-10
        intersect = torch.sum(score * target)
        y_sum = torch.sum(target * target)
        z_sum = torch.sum(score * score)
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss

    def forward(self, inputs, target):
        assert inputs.size() == target.size(), 'predict & target shape do not match'
        class_wise_dice = []
        loss = 0.0
        for i in range(0, self.n_classes):
            dice = self._dice_loss(inputs[:, i], target[:, i])
            class_wise_dice.append(1.0 - dice.item())
            loss += dice
        return loss / self.n_classes
        
@contextlib.contextmanager
def _disable_tracking_bn_stats(model):

    def switch_attr(m):
        if hasattr(m, 'track_running_stats'):
            m.track_running_stats ^= True
            
    model.apply(switch_attr)
    yield
    model.apply(switch_attr)

def _l2_normalize(d):
    # pdb.set_trace()
    d_reshaped = d.view(d.shape[0], -1, *(1 for _ in range(d.dim() - 2)))
    d /= torch.norm(d_reshaped, dim=1, keepdim=True) + 1e-8  ###2-p length of vector
    return d

class VAT2d(nn.Module):

    def __init__(self, xi=10.0, epi=6.0, ip=1):
        super(VAT2d, self).__init__()
        self.xi = xi
        self.epi = epi
        self.ip = ip
        self.loss = softDiceLoss(4)

    def forward(self, model, x):
        with torch.no_grad():
            pred= F.softmax(model(x)[0], dim=1)

        d = torch.rand(x.shape).sub(0.5).to(x.device)
        d = _l2_normalize(d) 
        with _disable_tracking_bn_stats(model):
            # calc adversarial direction
            for _ in range(self.ip):
                d.requires_grad_(True)
                pred_hat = model(x + self.xi * d)[0]
                logp_hat = F.softmax(pred_hat, dim=1)
                adv_distance = self.loss(logp_hat, pred)
                adv_distance.backward()
                d = _l2_normalize(d.grad)
                model.zero_grad()

            r_adv = d * self.epi
            pred_hat = model(x + r_adv)[0]
            logp_hat = F.softmax(pred_hat, dim=1)
            lds = self.loss(logp_hat, pred)
        return lds

class VAT3d(nn.Module):

    def __init__(self, xi=10.0, epi=6.0, ip=1):
        super(VAT3d, self).__init__()
        self.xi = xi
        self.epi = epi
        self.ip = ip
        self.loss = Binary_dice_loss
        
    def forward(self, model, x):
        with torch.no_grad():
            pred= F.softmax(model(x)[0], dim=1)

        # prepare random unit tensor
        d = torch.rand(x.shape).sub(0.5).to(x.device) ### initialize a random tensor between [-0.5, 0.5]
        d = _l2_normalize(d) ### an unit vector
        with _disable_tracking_bn_stats(model):
            # calc adversarial direction
            for _ in range(self.ip):
                d.requires_grad_(True)
                pred_hat = model(x + self.xi * d)[0]
                p_hat = F.softmax(pred_hat, dim=1)
                adv_distance = self.loss(p_hat, pred)
                adv_distance.backward()
                d = _l2_normalize(d.grad)
                model.zero_grad()
            pred_hat = model(x + self.epi * d)[0]
            p_hat = F.softmax(pred_hat, dim=1)
            lds = self.loss(p_hat, pred)
        return lds


class WaveletBoundaryLoss(nn.Module):
    """
    Two selectable implementations:
    - scheme 1: the original reliability-weighted Haar boundary Dice;
    - scheme 2: the paper's HF-adaptive UASR, including structural
      saliency, a bounded HF-adaptive reliability threshold, sigmoid
      gating, and weighted boundary Dice.
    """
    def __init__(
        self,
        num_classes: int,
        reduction: str = "mean",
        implementation_scheme: int = 1,
        tau0: float = 0.7,
        kappa: float = 0.2,
        temperature: float = 0.1,
    ):
        super(WaveletBoundaryLoss, self).__init__()
        if implementation_scheme not in (1, 2):
            raise ValueError("implementation_scheme must be 1 (current) or 2 (paper)")
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        if not (0.0 <= kappa <= tau0 <= 1.0):
            raise ValueError("expected 0 <= kappa <= tau0 <= 1")
        self.num_classes = num_classes
        assert reduction in ("none", "mean", "sum")
        self.reduction = reduction
        self.implementation_scheme = int(implementation_scheme)

        # The paper defines tau0, kappa and T but does not report their
        # numerical values. These centralized defaults are therefore an
        # explicit implementation choice for scheme 2.
        self.tau0 = float(tau0)
        self.kappa = float(kappa)
        self.temperature = float(temperature)
        
        # 不降采样低通滤波器，保持常量区域的 DC 响应不变。
        h = torch.tensor([0.5, 0.5], dtype=torch.float32).view(1, 1, 1, 2)
        # 注册为buffer，不参与梯度更新
        self.register_buffer('h_filter', h)

    def _one_hot(self, target: torch.Tensor) -> torch.Tensor:
        # target: [B, H, W] 或 [B, 1, H, W]
        if target.dim() == 4:
            target = target.squeeze(1)
        b, h, w = target.shape
        one_hot = torch.zeros(b, self.num_classes, h, w, device=target.device, dtype=torch.float32)
        one_hot = one_hot.scatter_(1, target.unsqueeze(1).long(), 1.0)
        return one_hot

    def _haar_decompose(self, x: torch.Tensor):
        """
        使用 Haar 小波进行不降采样分解
        """
        # x: [B, C, H, W]
        B, C, H, W = x.shape
        
        # 确保滤波器在正确的设备上
        h_filter = self.h_filter.to(x.device)
        
        # 扩展滤波器以匹配输入通道数
        h_filter_expanded = h_filter.repeat(C, 1, 1, 1)  # [C, 1, 1, 2]
        
        # 先对列（宽度方向）进行低通滤波，使用 replicate padding 避免边界被误认为高频。
        x_pad_w = F.pad(x, (0, 1, 0, 0), mode="replicate")
        x_low_col = F.conv2d(x_pad_w, h_filter_expanded, groups=C)  # [B, C, H, W]
        
        # 再对行（高度方向）进行 Haar 低通滤波
        h_filter_t = h_filter.transpose(2, 3).repeat(C, 1, 1, 1)  # [C, 1, 2, 1]
        x_pad_h = F.pad(x_low_col, (0, 0, 0, 1), mode="replicate")
        low = F.conv2d(x_pad_h, h_filter_t, groups=C)  # [B, C, H, W]
        
        # 高频：原图减去低频
        high = x - low
        
        return low, high

    def _dice_loss(self, pred: torch.Tensor, target: torch.Tensor, weight_map: torch.Tensor = None, eps: float = 1e-6):
        """
        按类别分别计算加权 Dice Loss 再取均值（macro Dice），避免背景类主导。
        pred, target: [B, C, H, W]
        weight_map: [B, H, W] 或 None
        """
        b, c = pred.size(0), pred.size(1)
        class_loss = torch.zeros(c, device=pred.device)

        for i in range(c):
            p = pred[:, i]   # [B, H, W]
            t = target[:, i] # [B, H, W]
            if weight_map is not None:
                w = weight_map  # [B, H, W]
                p_flat = p.reshape(b, -1)
                t_flat = t.reshape(b, -1)
                w_flat = w.reshape(b, -1)
                inter = (p_flat * t_flat * w_flat).sum(dim=1)
                union = (p_flat * w_flat).sum(dim=1) + (t_flat * w_flat).sum(dim=1)
            else:
                p_flat = p.reshape(b, -1)
                t_flat = t.reshape(b, -1)
                inter = (p_flat * t_flat).sum(dim=1)
                union = p_flat.sum(dim=1) + t_flat.sum(dim=1)
            dice = (2.0 * inter + eps) / (union + eps)
            class_loss[i] = (1.0 - dice).mean()

        if self.reduction == "mean":
            return class_loss.mean()
        if self.reduction == "sum":
            return class_loss.sum()
        return class_loss

    def _paper_weighted_boundary_dice(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        weight_map: torch.Tensor,
        eps: float = 1e-6,
    ):
        """Equation (13): weighted boundary Dice averaged over classes."""
        weight = weight_map.unsqueeze(1)
        reduce_dims = (0, 2, 3)
        intersection = (weight * pred * target).sum(dim=reduce_dims)
        denominator = (weight * (pred + target)).sum(dim=reduce_dims)
        class_loss = 1.0 - (2.0 * intersection + eps) / (denominator + eps)
        if self.reduction == "sum":
            return class_loss.sum()
        if self.reduction == "none":
            return class_loss
        return class_loss.mean()

    def forward(self, logits: torch.Tensor, target: torch.Tensor, weight_map: torch.Tensor = None):
        """
        logits: [B, C, H, W]（网络输出）
        target: [B, H, W] 或 [B, 1, H, W]（整型标签）
        weight_map: [B, H, W]（不确定性权重图，值越接近1表示越确定/可信，越接近0表示越不确定）
        """
        # 概率图
        prob = torch.softmax(logits, dim=1)
        # GT one-hot
        gt = self._one_hot(target)

        # 高频部分（主要用于边界约束）
        _, high_pred = self._haar_decompose(prob)
        _, high_gt = self._haar_decompose(gt)

        # 只使用高频部分计算 Dice，突出边界
        # 取绝对值，避免高频带来的负值干扰
        high_pred = high_pred.abs()
        high_gt = high_gt.abs()

        if self.implementation_scheme == 1:
            return self._dice_loss(high_pred, high_gt, weight_map=weight_map)

        # Paper scheme, Eq. (10): class-agnostic structural saliency from
        # the stronger response of prediction and target boundaries.
        structural_saliency = torch.maximum(high_pred, high_gt).amax(dim=1)
        flat_saliency = structural_saliency.flatten(1)
        saliency_min = flat_saliency.amin(dim=1).view(-1, 1, 1)
        saliency_max = flat_saliency.amax(dim=1).view(-1, 1, 1)
        structural_saliency = (
            (structural_saliency - saliency_min)
            / (saliency_max - saliency_min + 1e-6)
        )

        # Ground-truth pixels have reliability one. For pseudo-labeled
        # pixels, weight_map contains the entropy-derived EMA reliability.
        if weight_map is None:
            reliability = torch.ones_like(structural_saliency)
        else:
            reliability = weight_map
            if reliability.dim() == 4 and reliability.size(1) == 1:
                reliability = reliability.squeeze(1)
            reliability = reliability.to(
                device=structural_saliency.device,
                dtype=structural_saliency.dtype,
            ).clamp(0.0, 1.0)

        # Paper scheme, Eq. (11): tau_i = tau0 - kappa*S_i,
        # G_i = sigmoid((R_i - tau_i) / T), W_i = S_i*G_i.
        adaptive_threshold = self.tau0 - self.kappa * structural_saliency
        reliability_gate = torch.sigmoid(
            (reliability - adaptive_threshold) / self.temperature
        )
        structural_weight = structural_saliency * reliability_gate

        return self._paper_weighted_boundary_dice(
            high_pred,
            high_gt,
            weight_map=structural_weight,
        )


class WaveletBoundaryLoss3D(nn.Module):
    """
    3D 版“高频/边界”损失（支持不确定性加权）。
    说明：为避免复杂的 3D Haar 实现，这里采用与 2D 版一致的思想：
      - 低频：3D 平均池化 (avg_pool3d) 近似低通
      - 高频：x - low 近似高通残差
    在概率图与 GT one-hot 的“高频残差”上做 Dice，并支持 weight_map 进行 voxel-wise 加权。
    """
    def __init__(self, num_classes: int, reduction: str = "mean", lowpass_kernel: int = 3):
        super().__init__()
        self.num_classes = num_classes
        assert reduction in ("none", "mean", "sum")
        self.reduction = reduction
        self.lowpass_kernel = int(lowpass_kernel)

    def _one_hot(self, target: torch.Tensor) -> torch.Tensor:
        # target: [B, X, Y, Z] 或 [B, 1, X, Y, Z]
        if target.dim() == 5:
            target = target.squeeze(1)
        b, x, y, z = target.shape
        one_hot = torch.zeros(b, self.num_classes, x, y, z, device=target.device, dtype=torch.float32)
        one_hot = one_hot.scatter_(1, target.unsqueeze(1).long(), 1.0)
        return one_hot

    def _low_high(self, x: torch.Tensor):
        k = self.lowpass_kernel
        pad = k // 2
        low = F.avg_pool3d(x, kernel_size=k, stride=1, padding=pad)
        high = x - low
        return low, high

    def _dice_loss(self, pred: torch.Tensor, target: torch.Tensor, weight_map: torch.Tensor = None, eps: float = 1e-6):
        # pred/target: [B, C, X, Y, Z]
        b = pred.size(0)
        if weight_map is not None:
            # weight_map: [B, X, Y, Z]
            w = weight_map.unsqueeze(1)  # [B, 1, X, Y, Z]
            w_flat = w.repeat(1, pred.size(1), 1, 1, 1).view(b, -1)
            pred_flat = pred.view(b, -1)
            target_flat = target.view(b, -1)
            inter = (pred_flat * target_flat * w_flat).sum(dim=1)
            union = (pred_flat * w_flat).sum(dim=1) + (target_flat * w_flat).sum(dim=1)
        else:
            pred_flat = pred.view(b, -1)
            target_flat = target.view(b, -1)
            inter = (pred_flat * target_flat).sum(dim=1)
            union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)

        dice = (2.0 * inter + eps) / (union + eps)
        loss = 1.0 - dice
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss

    def forward(self, logits: torch.Tensor, target: torch.Tensor, weight_map: torch.Tensor = None):
        # logits: [B, C, X, Y, Z]
        prob = torch.softmax(logits, dim=1)
        gt = self._one_hot(target)

        _, high_pred = self._low_high(prob)
        _, high_gt = self._low_high(gt)

        high_pred = high_pred.abs()
        high_gt = high_gt.abs()
        return self._dice_loss(high_pred, high_gt, weight_map=weight_map)


class BoundaryHighFreqLoss3D(nn.Module):
    """
    3D 边界/高频损失（轻量，适合做“是否引入高频信息有用”的最小增量实验）。

    思路：
    - 对预测概率 prob 与 GT one-hot 做 3D 低通（avg_pool3d）得到 low
    - 用残差 high = x - low 近似高频/边界响应
    - 在 |high| 上做 Dice 损失，突出边界一致性

    logits: [B, C, X, Y, Z]
    target: [B, X, Y, Z] 或 [B, 1, X, Y, Z]
    """
    def __init__(self, num_classes: int, lowpass_kernel: int = 3, reduction: str = "mean"):
        super().__init__()
        self.num_classes = int(num_classes)
        self.lowpass_kernel = int(lowpass_kernel)
        assert reduction in ("none", "mean", "sum")
        self.reduction = reduction

    def _one_hot(self, target: torch.Tensor) -> torch.Tensor:
        if target.dim() == 5:
            target = target.squeeze(1)
        b, x, y, z = target.shape
        one_hot = torch.zeros(b, self.num_classes, x, y, z, device=target.device, dtype=torch.float32)
        return one_hot.scatter_(1, target.unsqueeze(1).long(), 1.0)

    def _low_high(self, x: torch.Tensor):
        k = self.lowpass_kernel
        pad = k // 2
        low = F.avg_pool3d(x, kernel_size=k, stride=1, padding=pad)
        high = x - low
        return low, high

    def _dice_loss(self, pred: torch.Tensor, target: torch.Tensor, eps: float = 1e-6):
        # pred/target: [B, C, X, Y, Z] continuous
        b = pred.size(0)
        pred_flat = pred.view(b, -1)
        target_flat = target.view(b, -1)
        inter = (pred_flat * target_flat).sum(dim=1)
        union = pred_flat.sum(dim=1) + target_flat.sum(dim=1)
        dice = (2.0 * inter + eps) / (union + eps)
        loss = 1.0 - dice
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        prob = torch.softmax(logits, dim=1)
        gt = self._one_hot(target)

        _, high_pred = self._low_high(prob)
        _, high_gt = self._low_high(gt)

        high_pred = high_pred.abs()
        high_gt = high_gt.abs()
        return self._dice_loss(high_pred, high_gt)


class HFBoundaryWeightedLoss3D(nn.Module):
    """
    [新增] 利用“输入图像的高频强度”对边界损失进行加权的 3D 损失。

    目标：让模型在 GT 边界附近更关注高频结构（通常对应器官边缘、纹理变化明显区域）。

    做法：
    - 从 logits 得到 prob，与 GT one-hot 各自做 low/high 分解得到 high_pred/high_gt（与 WaveletBoundaryLoss3D 一致的高频边界表示）
    - 从输入图像的高频（abs(x - avg_pool3d(x))) 构造 weight_map（归一化到 [0,1]）
    - 用 weight_map 对 Dice 的 intersection/union 做 voxel-wise 加权（只在边界一致性上加权）

    logits: [B, C, X, Y, Z]
    target: [B, X, Y, Z] 或 [B,1,X,Y,Z]
    image_high: [B,1,X,Y,Z] 或 [B,X,Y,Z]  (输入图像的高频强度图)
    """

    def __init__(self, num_classes: int, lowpass_kernel: int = 3, reduction: str = "mean"):
        super().__init__()
        self.num_classes = int(num_classes)
        self.lowpass_kernel = int(lowpass_kernel)
        assert reduction in ("none", "mean", "sum")
        self.reduction = reduction

    def _one_hot(self, target: torch.Tensor) -> torch.Tensor:
        if target.dim() == 5:
            target = target.squeeze(1)
        b, x, y, z = target.shape
        one_hot = torch.zeros(b, self.num_classes, x, y, z, device=target.device, dtype=torch.float32)
        return one_hot.scatter_(1, target.unsqueeze(1).long(), 1.0)

    def _low_high(self, x: torch.Tensor):
        k = self.lowpass_kernel
        pad = k // 2
        low = F.avg_pool3d(x, kernel_size=k, stride=1, padding=pad)
        high = x - low
        return low, high

    def _normalize_weight(self, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        # w: [B, X, Y, Z]
        b = w.shape[0]
        w_flat = w.view(b, -1)
        w_min = w_flat.min(dim=1, keepdim=True).values
        w_max = w_flat.max(dim=1, keepdim=True).values
        w_norm = (w_flat - w_min) / (w_max - w_min + eps)
        return w_norm.view_as(w).clamp(0.0, 1.0)

    def _dice_loss(self, pred: torch.Tensor, target: torch.Tensor, weight_map: torch.Tensor, eps: float = 1e-6):
        # pred/target: [B, C, X, Y, Z], weight_map: [B, X, Y, Z]
        b = pred.size(0)
        w = weight_map.unsqueeze(1)  # [B,1,X,Y,Z]
        w_flat = w.repeat(1, pred.size(1), 1, 1, 1).view(b, -1)
        pred_flat = pred.view(b, -1)
        target_flat = target.view(b, -1)
        inter = (pred_flat * target_flat * w_flat).sum(dim=1)
        union = (pred_flat * w_flat).sum(dim=1) + (target_flat * w_flat).sum(dim=1)
        dice = (2.0 * inter + eps) / (union + eps)
        loss = 1.0 - dice
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss

    def forward(self, logits: torch.Tensor, target: torch.Tensor, image_high: torch.Tensor):
        prob = torch.softmax(logits, dim=1)
        gt = self._one_hot(target)

        # 高频边界表示
        _, high_pred = self._low_high(prob)
        _, high_gt = self._low_high(gt)
        high_pred = high_pred.abs()
        high_gt = high_gt.abs()

        # 输入高频权重图
        if image_high.dim() == 5:
            image_high = image_high.squeeze(1)
        weight_map = self._normalize_weight(image_high.abs())

        return self._dice_loss(high_pred, high_gt, weight_map=weight_map)

@torch.no_grad()
def update_ema_variables(model, ema_model, alpha):
    for ema_param, param in zip(ema_model.parameters(), model.parameters()):
        ema_param.data.mul_(alpha).add_((1 - alpha) * param.data)
