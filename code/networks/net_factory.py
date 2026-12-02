# from networks.unet import UNet, UNet_2d
# from networks.VNet import VNet
# import torch
# import torch.nn as nn
# import torch.nn.functional as F

# def net_factory(net_type="unet", in_chns=1, class_num=2, mode = "train", tsne=0):
#     if net_type == "unet" and mode == "train":
#         net = UNet(in_chns=in_chns, class_num=class_num).cuda()
#     if net_type == "VNet" and mode == "train" and tsne==0:
#         net = VNet(n_channels=in_chns, n_classes=class_num, normalization='batchnorm', has_dropout=True).cuda()
#     if net_type == "VNet" and mode == "test" and tsne==0:
#         net = VNet(n_channels=in_chns, n_classes=class_num, normalization='batchnorm', has_dropout=False).cuda()
#     return net

# class UACFLNet(nn.Module):
#     """
#     UACFL 网络封装：
#     - 当 use_wavelet=False 时，行为与原来的 UNet_2d 完全一致；
#     - 当 use_wavelet=True 时，在输入端显式构造多尺度高频信息并作为多通道输入（Multi-Scale Frequency Pyramid, MFP）。

#     这样可以与你在 ACDC_UACFL_train.py 中的"在线小波层 / 高频信息"描述对应起来，
#     同时保证对原有代码的兼容性。
#     """
#     def __init__(
#         self,
#         in_chns: int = 1,
#         class_num: int = 2,
#         use_wavelet: bool = False,
#         mfp_kernels: tuple[int, ...] = (3, 5, 7),
#         use_afm: bool = True,
#         implementation_scheme: int = 1,
#         freq_branch_mode: str = "zeros",
#     ):
#         super().__init__()
#         if implementation_scheme not in (1, 2):
#             raise ValueError("implementation_scheme must be 1 (current) or 2 (paper)")
#         if freq_branch_mode not in ("zeros", "low", "detach"):
#             raise ValueError(
#                 "freq_branch_mode must be 'zeros' (original), 'low' (preserve"
#                 " color/intensity via low-pass) or 'detach' (detach original x)"
#             )
#         self.use_wavelet = use_wavelet
#         self.mfp_kernels = mfp_kernels
#         self.use_afm = use_afm
#         self.implementation_scheme = int(implementation_scheme)
#         # 'low' 模式在 RGB / 高纹理数据上很关键：把频率分支的空间通道从
#         # 全零换成低通图，保留颜色/亮度信息，避免共享 backbone 被逼学成
#         # 颜色不敏感（对 Kvasir 息肉-黏膜的颜色差异尤其致命）。
#         self.freq_branch_mode = freq_branch_mode
#         self.num_frequency_bands = 3 if self.implementation_scheme == 2 else len(mfp_kernels)

#         # Paper scheme: cubic B-spline Starlet kernel phi = h^T h,
#         # h = [1, 4, 6, 4, 1] / 16. The non-persistent buffer moves
#         # with the model but does not change checkpoint compatibility.
#         h = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], dtype=torch.float32) / 16.0
#         starlet_kernel = torch.outer(h, h).view(1, 1, 5, 5)
#         self.register_buffer("starlet_kernel", starlet_kernel, persistent=False)

#         # 如果使用多尺度高频信息，则把原始通道 + 多尺度高频 组合成 (1 + S) * in_chns 个通道
#         inner_in_chns = in_chns * ((1 + self.num_frequency_bands) if use_wavelet else 1)
#         self.backbone = UNet_2d(in_chns=inner_in_chns, class_num=class_num)

#         # Adaptive Frequency Fusion Module (AFM): 1x1 conv + sigmoid，对不同尺度高频做像素级加权
#         # 输入：concat([high_k], dim=1) -> [B, C*S, H, W]
#         # 输出：weights -> [B, S, H, W]
#         if self.use_wavelet and self.use_afm:
#             self.afm_gate = nn.Conv2d(
#                 in_channels=in_chns * self.num_frequency_bands,
#                 out_channels=self.num_frequency_bands,
#                 kernel_size=1,
#                 bias=True,
#             )
#         else:
#             self.afm_gate = None

#     def _split_low_high(self, x: torch.Tensor, kernel_size: int):
#         """
#         简单的高/低频分解：
#         - 低频：kxk 均值池化 (近似低通)
#         - 高频：原图减去低频 (近似小波高通)
#         保持空间尺寸不变。
#         """
#         # x: [B, C, H, W]
#         pad = kernel_size // 2
#         low = F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=pad)
#         high = x - low
#         return low, high

#     def _compute_mfp_highs(self, x: torch.Tensor):
#         """
#         Scheme 1: independent average-pooling residuals at 3/5/7.
#         Scheme 2: recursive scale-separated Starlet bands with
#         dilations 1/2/4, as described in the paper.

#         Both schemes use the same Adaptive Fusion Module (AFM).
#         返回：
#           - highs: list[Tensor], len=S, 每个元素形状 [B, C, H, W]（已AFM加权后）
#           - weights: Tensor | None, 形状 [B, S, H, W]
#           - low: Tensor, [B, C, H, W]，与当前 scheme 匹配的最粗低通近似。
#             方案 1 使用最大平均池化窗口 (max(mfp_kernels))；
#             方案 2 使用递归 Starlet 后的最终近似 (物理意义上的 c_J)。
#         """
#         low = None
#         if self.implementation_scheme == 1:
#             highs = []
#             for k in self.mfp_kernels:
#                 low_k, high_k = self._split_low_high(x, kernel_size=int(k))
#                 highs.append(high_k)
#                 # 记录最平滑的一层（最大 kernel）作为频率分支 'low' 模式的空间输入
#                 if int(k) == int(max(self.mfp_kernels)):
#                     low = low_k
#         else:
#             highs = []
#             approximation = x
#             channels = x.shape[1]
#             kernel = self.starlet_kernel.to(dtype=x.dtype).repeat(channels, 1, 1, 1)
#             for scale in range(self.num_frequency_bands):
#                 dilation = 2 ** scale
#                 pad = 2 * dilation
#                 padded = F.pad(
#                     approximation,
#                     (pad, pad, pad, pad),
#                     mode="reflect",
#                 )
#                 next_approximation = F.conv2d(
#                     padded,
#                     kernel,
#                     stride=1,
#                     dilation=dilation,
#                     groups=channels,
#                 )
#                 highs.append(approximation - next_approximation)
#                 approximation = next_approximation
#             # 方案 2：递归收敛后的最终 approximation 就是最粗低通 (c_J)
#             low = approximation

#         w = None
#         if self.afm_gate is not None:
#             high_cat = torch.cat(highs, dim=1)  # [B, C*S, H, W]
#             w = torch.sigmoid(self.afm_gate(high_cat))  # [B, S, H, W]
#             # 归一化，避免权重尺度漂移（仍保留sigmoid门控属性）
#             w = w / (w.sum(dim=1, keepdim=True) + 1e-6)

#             weighted_highs = []
#             for i, high_k in enumerate(highs):
#                 wk = w[:, i:i+1, :, :]  # [B, 1, H, W] -> broadcast to C
#                 weighted_highs.append(high_k * wk)
#             highs = weighted_highs

#         return highs, w, low

#     def forward(self, x: torch.Tensor, return_dual: bool = False):
#         """
#         默认：与原逻辑一致，返回单路输出。
#         return_dual=True：返回 (out_intensity, out_frequency) 两路输出（共享backbone权重）。
#           - intensity branch 输入：concat([x] + highs(x))
#           - frequency  branch 输入：concat([0] + highs(x))（将“高频”视为独立模态，保持通道维一致）
#         """
#         # x: [B, in_chns, H, W]
#         if not self.use_wavelet:
#             out = self.backbone(x)
#             return (out, out) if return_dual else out

#         highs, _, low = self._compute_mfp_highs(x)

#         x_int = torch.cat([x] + highs, dim=1)
#         out_int = self.backbone(x_int)

#         if not return_dual:
#             return out_int

#         x_freq_spatial = self._build_freq_branch_spatial(x, low)
#         x_freq = torch.cat([x_freq_spatial] + highs, dim=1)
#         out_freq = self.backbone(x_freq)
#         return out_int, out_freq

#     def _build_freq_branch_spatial(
#         self, x: torch.Tensor, low: torch.Tensor = None
#     ) -> torch.Tensor:
#         """频率分支的"空间通道"，用来控制 CMC 一致性想强制模型无关于哪种输入。

#         - 'zeros'（原始）：置零，会连颜色都一起丢，对 RGB Kvasir 不友好。
#         - 'low'：使用当前 scheme 的最粗低通近似（方案 1 = avg_pool max_k；
#           方案 2 = 递归 Starlet 收敛后的 c_J）。这样 x = low + Σ highs 是同一分解
#           族内的分量，CMC 的一致性物理含义更清晰，同时保留颜色 / 亮度。
#         - 'detach'：切断 x 上的梯度，但保留完整像素值。
#         """
#         if self.freq_branch_mode == "zeros":
#             return torch.zeros_like(x)
#         if self.freq_branch_mode == "detach":
#             return x.detach()
#         # 'low' 模式
#         if low is not None:
#             return low
#         # low 缺失时的兜底：直接用最大 kernel 平均池化
#         k = int(max(self.mfp_kernels)) if len(self.mfp_kernels) > 0 else 3
#         if k < 1:
#             k = 1
#         pad = k // 2
#         return F.avg_pool2d(x, kernel_size=k, stride=1, padding=pad)


# def uacfl_net(
#     in_chns=1,
#     class_num=2,
#     ema: bool = False,
#     use_wavelet: bool = False,
#     mfp_kernels: tuple[int, ...] = (3, 5, 7),
#     use_afm: bool = True,
#     implementation_scheme: int = 1,
#     freq_branch_mode: str = "zeros",
# ):
#     """
#     UACFL 网络工厂接口
#     与 ACDC_UACFL_train.py 中的调用保持一致：
#         uacfl_net(in_chns=1, class_num=num_classes, use_wavelet=True)
#         uacfl_net(in_chns=1, class_num=num_classes, ema=True, use_wavelet=True)

#     freq_branch_mode:
#       - 'zeros'（默认，向后兼容 ACDC/PROMISE）
#       - 'low'（推荐用于 Kvasir 等 RGB / 高纹理数据，保留颜色信息）
#       - 'detach'（仅切断 x 上的梯度，保留完整像素值）
#     """
#     # 默认启用多尺度频率金字塔（3/5/7）+ AFM 门控融合
#     net = UACFLNet(
#         in_chns=in_chns,
#         class_num=class_num,
#         use_wavelet=use_wavelet,
#         mfp_kernels=mfp_kernels,
#         use_afm=use_afm,
#         implementation_scheme=implementation_scheme,
#         freq_branch_mode=freq_branch_mode,
#     ).cuda()
#     if ema:
#         for param in net.parameters():
#             param.detach_()
#     return net


# class UACFLNet3D(nn.Module):
#     """
#     3D 版 UACFL 双流封装（用于 LA/VNet）：
#     - intensity branch 输入：concat([x] + highs(x))  -> 走 VNet
#     - frequency  branch 输入：concat([0] + highs(x)) -> 走同一个 VNet（共享权重）

#     默认 forward(x) 与原 VNet 保持一致：返回 (out_seg, features)
#     return_dual=True 时返回 (out_int_logits, out_freq_logits) 两路 logits。
#     """
#     def __init__(
#         self,
#         in_chns: int = 1,
#         class_num: int = 2,
#         use_wavelet: bool = False,
#         # [新增] 三通道低/高频输入模式：concat([x, low(x), high(x)]) -> 3*in_chns 通道
#         # 优先级高于 use_wavelet（两者同时开时，以 use_lh3 为准）
#         use_lh3: bool = False,
#         lh_kernel: int = 3,
#         lh_low_weight: float = 1.0,
#         lh_high_weight: float = 1.0,
#         mfp_kernels: tuple[int, ...] = (3, 5, 7),
#         use_afm: bool = True,
#         normalization: str = "batchnorm",
#         has_dropout: bool = True,
#     ):
#         super().__init__()
#         self.use_wavelet = use_wavelet
#         self.use_lh3 = use_lh3
#         self.lh_kernel = int(lh_kernel)
#         self.lh_low_weight = float(lh_low_weight)
#         self.lh_high_weight = float(lh_high_weight)
#         self.mfp_kernels = mfp_kernels
#         self.use_afm = use_afm

#         if self.use_lh3:
#             inner_in_chns = in_chns * 3
#         else:
#             inner_in_chns = in_chns * ((1 + len(mfp_kernels)) if use_wavelet else 1)
#         self.backbone = VNet(
#             n_channels=inner_in_chns,
#             n_classes=class_num,
#             normalization=normalization,
#             has_dropout=has_dropout,
#         )

#         if (not self.use_lh3) and self.use_wavelet and self.use_afm:
#             self.afm_gate = nn.Conv3d(
#                 in_channels=in_chns * len(mfp_kernels),
#                 out_channels=len(mfp_kernels),
#                 kernel_size=1,
#                 bias=True,
#             )
#         else:
#             self.afm_gate = None

#     def _split_low_high(self, x: torch.Tensor, kernel_size: int):
#         # x: [B, C, X, Y, Z]
#         pad = kernel_size // 2
#         low = F.avg_pool3d(x, kernel_size=kernel_size, stride=1, padding=pad)
#         high = x - low
#         return low, high

#     def _compute_mfp_highs(self, x: torch.Tensor):
#         highs = []
#         for k in self.mfp_kernels:
#             _, high_k = self._split_low_high(x, kernel_size=int(k))
#             highs.append(high_k)

#         w = None
#         if self.afm_gate is not None:
#             high_cat = torch.cat(highs, dim=1)  # [B, C*S, X, Y, Z]
#             w = torch.sigmoid(self.afm_gate(high_cat))  # [B, S, X, Y, Z]
#             w = w / (w.sum(dim=1, keepdim=True) + 1e-6)

#             weighted_highs = []
#             for i, high_k in enumerate(highs):
#                 wk = w[:, i:i+1, ...]  # [B, 1, X, Y, Z]
#                 weighted_highs.append(high_k * wk)
#             highs = weighted_highs

#         return highs, w

#     def forward(self, x: torch.Tensor, return_dual: bool = False):
#         # [新增] 三通道模式：原图 + 低频 + 高频
#         if self.use_lh3:
#             low, high = self._split_low_high(x, kernel_size=max(1, int(self.lh_kernel)))
#             low = low * self.lh_low_weight
#             high = high * self.lh_high_weight
#             x_int = torch.cat([x, low, high], dim=1)
#             out_int, feat_int = self.backbone(x_int)
#             if not return_dual:
#                 return out_int, feat_int
#             # 频率分支：保留低频/高频，原图置零，保持 3 通道输入形式
#             x_freq = torch.cat([torch.zeros_like(x), low, high], dim=1)
#             out_freq, _ = self.backbone(x_freq)
#             return out_int, out_freq

#         if not self.use_wavelet:
#             out_seg, features = self.backbone(x)
#             return (out_seg, out_seg) if return_dual else (out_seg, features)

#         highs, _ = self._compute_mfp_highs(x)

#         x_int = torch.cat([x] + highs, dim=1)
#         out_int, feat_int = self.backbone(x_int)

#         if not return_dual:
#             return out_int, feat_int

#         x_freq = torch.cat([torch.zeros_like(x)] + highs, dim=1)
#         out_freq, _ = self.backbone(x_freq)
#         return out_int, out_freq


# def uacfl_net_3d(
#     in_chns: int = 1,
#     class_num: int = 2,
#     ema: bool = False,
#     use_wavelet: bool = False,
#     use_lh3: bool = False,
#     lh_kernel: int = 3,
#     lh_low_weight: float = 1.0,
#     lh_high_weight: float = 1.0,
#     mfp_kernels: tuple[int, ...] = (3, 5, 7),
#     use_afm: bool = True,
#     normalization: str = "batchnorm",
#     has_dropout: bool = True,
# ):
#     """
#     3D UACFL 网络工厂接口（用于 LA/VNet）。
#     """
#     net = UACFLNet3D(
#         in_chns=in_chns,
#         class_num=class_num,
#         use_wavelet=use_wavelet,
#         use_lh3=use_lh3,
#         lh_kernel=lh_kernel,
#         lh_low_weight=lh_low_weight,
#         lh_high_weight=lh_high_weight,
#         mfp_kernels=mfp_kernels,
#         use_afm=use_afm,
#         normalization=normalization,
#         has_dropout=has_dropout,
#     ).cuda()
#     if ema:
#         for p in net.parameters():
#             p.detach_()
#     return net
from networks.unet import UNet, UNet_2d
from networks.VNet import VNet
import torch
import torch.nn as nn
import torch.nn.functional as F

def net_factory(net_type="unet", in_chns=1, class_num=2, mode = "train", tsne=0):
    if net_type == "unet" and mode == "train":
        net = UNet(in_chns=in_chns, class_num=class_num).cuda()
    if net_type == "VNet" and mode == "train" and tsne==0:
        net = VNet(n_channels=in_chns, n_classes=class_num, normalization='batchnorm', has_dropout=True).cuda()
    if net_type == "VNet" and mode == "test" and tsne==0:
        net = VNet(n_channels=in_chns, n_classes=class_num, normalization='batchnorm', has_dropout=False).cuda()
    return net

class UACFLNet(nn.Module):
    """
    UACFL 网络封装：
    - 当 use_wavelet=False 时，行为与原来的 UNet_2d 完全一致；
    - 当 use_wavelet=True 时，在输入端显式构造多尺度高频信息并作为多通道输入（Multi-Scale Frequency Pyramid, MFP）。

    这样可以与你在 ACDC_UACFL_train.py 中的"在线小波层 / 高频信息"描述对应起来，
    同时保证对原有代码的兼容性。
    """
    def __init__(
        self,
        in_chns: int = 1,
        class_num: int = 2,
        use_wavelet: bool = False,
        mfp_kernels: tuple[int, ...] = (3, 5, 7),
        use_afm: bool = True,
        implementation_scheme: int = 1,
        freq_branch_mode: str = "zeros",
        freq_branch_noise_sigma: float = 0.5,
    ):
        super().__init__()
        if implementation_scheme not in (1, 2):
            raise ValueError("implementation_scheme must be 1 (current) or 2 (paper)")
        if freq_branch_mode not in ("zeros", "low", "detach", "noise"):
            raise ValueError(
                "freq_branch_mode must be one of: "
                "'zeros' (original, drops color; use for grayscale), "
                "'low' (low-pass; preserves color but CMC signal is weak — the network "
                "  can trivially reconstruct x from the high-freq channels), "
                "'detach' (stop gradient on x; almost identical to intensity branch), "
                "'noise' (x + sigma*N(0,1); preserves color AND keeps a strong "
                "  input-consistency signal for CMC; recommended for RGB Kvasir)"
            )
        self.use_wavelet = use_wavelet
        self.mfp_kernels = mfp_kernels
        self.use_afm = use_afm
        self.implementation_scheme = int(implementation_scheme)
        # 'noise' 模式设计上是取代 'low' 作为 RGB 数据的推荐方案。'low' 虽然
        # 保留颜色，但因为 low + Σhighs ≈ x，网络可以用后续 high 通道 trivially
        # 重建 x，导致 CMC MSE 直接归零（一致性正则等于关掉）。'noise' 通过
        # 对 x 加高斯扰动强制真正的一致性梯度信号，同时保留颜色语义。
        self.freq_branch_mode = freq_branch_mode
        self.freq_branch_noise_sigma = float(max(freq_branch_noise_sigma, 0.0))
        self.num_frequency_bands = 3 if self.implementation_scheme == 2 else len(mfp_kernels)

        # Paper scheme: cubic B-spline Starlet kernel phi = h^T h,
        # h = [1, 4, 6, 4, 1] / 16. The non-persistent buffer moves
        # with the model but does not change checkpoint compatibility.
        h = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], dtype=torch.float32) / 16.0
        starlet_kernel = torch.outer(h, h).view(1, 1, 5, 5)
        self.register_buffer("starlet_kernel", starlet_kernel, persistent=False)

        # 如果使用多尺度高频信息，则把原始通道 + 多尺度高频 组合成 (1 + S) * in_chns 个通道
        inner_in_chns = in_chns * ((1 + self.num_frequency_bands) if use_wavelet else 1)
        self.backbone = UNet_2d(in_chns=inner_in_chns, class_num=class_num)

        # Adaptive Frequency Fusion Module (AFM): 1x1 conv + sigmoid，对不同尺度高频做像素级加权
        # 输入：concat([high_k], dim=1) -> [B, C*S, H, W]
        # 输出：weights -> [B, S, H, W]
        if self.use_wavelet and self.use_afm:
            self.afm_gate = nn.Conv2d(
                in_channels=in_chns * self.num_frequency_bands,
                out_channels=self.num_frequency_bands,
                kernel_size=1,
                bias=True,
            )
        else:
            self.afm_gate = None

    def _split_low_high(self, x: torch.Tensor, kernel_size: int):
        """
        简单的高/低频分解：
        - 低频：kxk 均值池化 (近似低通)
        - 高频：原图减去低频 (近似小波高通)
        保持空间尺寸不变。
        """
        # x: [B, C, H, W]
        pad = kernel_size // 2
        low = F.avg_pool2d(x, kernel_size=kernel_size, stride=1, padding=pad)
        high = x - low
        return low, high

    def _compute_mfp_highs(self, x: torch.Tensor):
        """
        Scheme 1: independent average-pooling residuals at 3/5/7.
        Scheme 2: recursive scale-separated Starlet bands with
        dilations 1/2/4, as described in the paper.

        Both schemes use the same Adaptive Fusion Module (AFM).
        返回：
          - highs: list[Tensor], len=S, 每个元素形状 [B, C, H, W]（已AFM加权后）
          - weights: Tensor | None, 形状 [B, S, H, W]
          - low: Tensor, [B, C, H, W]，与当前 scheme 匹配的最粗低通近似。
            方案 1 使用最大平均池化窗口 (max(mfp_kernels))；
            方案 2 使用递归 Starlet 后的最终近似 (物理意义上的 c_J)。
        """
        low = None
        if self.implementation_scheme == 1:
            highs = []
            for k in self.mfp_kernels:
                low_k, high_k = self._split_low_high(x, kernel_size=int(k))
                highs.append(high_k)
                # 记录最平滑的一层（最大 kernel）作为频率分支 'low' 模式的空间输入
                if int(k) == int(max(self.mfp_kernels)):
                    low = low_k
        else:
            highs = []
            approximation = x
            channels = x.shape[1]
            kernel = self.starlet_kernel.to(dtype=x.dtype).repeat(channels, 1, 1, 1)
            for scale in range(self.num_frequency_bands):
                dilation = 2 ** scale
                pad = 2 * dilation
                padded = F.pad(
                    approximation,
                    (pad, pad, pad, pad),
                    mode="reflect",
                )
                next_approximation = F.conv2d(
                    padded,
                    kernel,
                    stride=1,
                    dilation=dilation,
                    groups=channels,
                )
                highs.append(approximation - next_approximation)
                approximation = next_approximation
            # 方案 2：递归收敛后的最终 approximation 就是最粗低通 (c_J)
            low = approximation

        w = None
        if self.afm_gate is not None:
            high_cat = torch.cat(highs, dim=1)  # [B, C*S, H, W]
            w = torch.sigmoid(self.afm_gate(high_cat))  # [B, S, H, W]
            # 归一化，避免权重尺度漂移（仍保留sigmoid门控属性）
            w = w / (w.sum(dim=1, keepdim=True) + 1e-6)

            weighted_highs = []
            for i, high_k in enumerate(highs):
                wk = w[:, i:i+1, :, :]  # [B, 1, H, W] -> broadcast to C
                weighted_highs.append(high_k * wk)
            highs = weighted_highs

        return highs, w, low

    def forward(self, x: torch.Tensor, return_dual: bool = False):
        """
        默认：与原逻辑一致，返回单路输出。
        return_dual=True：返回 (out_intensity, out_frequency) 两路输出（共享backbone权重）。
          - intensity branch 输入：concat([x] + highs(x))
          - frequency  branch 输入：concat([0] + highs(x))（将“高频”视为独立模态，保持通道维一致）
        """
        # x: [B, in_chns, H, W]
        if not self.use_wavelet:
            out = self.backbone(x)
            return (out, out) if return_dual else out

        highs, _, low = self._compute_mfp_highs(x)

        x_int = torch.cat([x] + highs, dim=1)
        out_int = self.backbone(x_int)

        if not return_dual:
            return out_int

        x_freq_spatial = self._build_freq_branch_spatial(x, low)
        x_freq = torch.cat([x_freq_spatial] + highs, dim=1)
        out_freq = self.backbone(x_freq)
        return out_int, out_freq

    def _build_freq_branch_spatial(
        self, x: torch.Tensor, low: torch.Tensor = None
    ) -> torch.Tensor:
        """频率分支的"空间通道"，控制 CMC 一致性任务的难度和语义。

        - 'zeros'（原始）：置零，扰动最强但会丢颜色，对 RGB Kvasir 有害。
        - 'noise'（RGB 推荐）：x + σ·N(0,1)。保留颜色语义 + 保留 CMC 一致性梯度。
          σ 由 freq_branch_noise_sigma 控制。推理 (self.training=False) 时不加噪。
        - 'low'：使用最粗低通近似 (方案 1 = avg_pool max_k；方案 2 = Starlet c_J)。
          注意：由于 low + Σ highs ≈ x，网络容易通过 high 通道 trivially 重建 x
          从而让 CMC 归零；建议只在特殊需求下使用。
        - 'detach'：仅切断 x 上的梯度，等价于把 out_freq 的 x 反传贡献置零，扰动很弱。
        """
        mode = self.freq_branch_mode
        if mode == "zeros":
            return torch.zeros_like(x)
        if mode == "detach":
            return x.detach()
        if mode == "noise":
            # 只有训练阶段加噪；测试时 self.training=False，双支路本就一致。
            sigma = self.freq_branch_noise_sigma
            if self.training and sigma > 0.0:
                noise = torch.randn_like(x) * sigma
                return x + noise
            return x
        # 'low' 模式
        if low is not None:
            return low
        # low 缺失时的兜底：直接用最大 kernel 平均池化
        k = int(max(self.mfp_kernels)) if len(self.mfp_kernels) > 0 else 3
        if k < 1:
            k = 1
        pad = k // 2
        return F.avg_pool2d(x, kernel_size=k, stride=1, padding=pad)


def uacfl_net(
    in_chns=1,
    class_num=2,
    ema: bool = False,
    use_wavelet: bool = False,
    mfp_kernels: tuple[int, ...] = (3, 5, 7),
    use_afm: bool = True,
    implementation_scheme: int = 1,
    freq_branch_mode: str = "zeros",
    freq_branch_noise_sigma: float = 0.5,
):
    """
    UACFL 网络工厂接口
    与 ACDC_UACFL_train.py 中的调用保持一致：
        uacfl_net(in_chns=1, class_num=num_classes, use_wavelet=True)
        uacfl_net(in_chns=1, class_num=num_classes, ema=True, use_wavelet=True)

    freq_branch_mode:
      - 'zeros'（默认，向后兼容 ACDC/PROMISE 灰度图）
      - 'noise'（**推荐 RGB Kvasir**）：x + σ·N(0,1)，保色 + 保 CMC 信号
      - 'low'（不推荐）：低通近似，会让 CMC 归零
      - 'detach'（仅切梯度，扰动微弱）
    freq_branch_noise_sigma: 仅当 freq_branch_mode='noise' 时生效
    """
    # 默认启用多尺度频率金字塔（3/5/7）+ AFM 门控融合
    net = UACFLNet(
        in_chns=in_chns,
        class_num=class_num,
        use_wavelet=use_wavelet,
        mfp_kernels=mfp_kernels,
        use_afm=use_afm,
        implementation_scheme=implementation_scheme,
        freq_branch_mode=freq_branch_mode,
        freq_branch_noise_sigma=freq_branch_noise_sigma,
    ).cuda()
    if ema:
        for param in net.parameters():
            param.detach_()
    return net


class UACFLNet3D(nn.Module):
    """
    3D 版 UACFL 双流封装（用于 LA/VNet）：
    - intensity branch 输入：concat([x] + highs(x))  -> 走 VNet
    - frequency  branch 输入：concat([0] + highs(x)) -> 走同一个 VNet（共享权重）

    默认 forward(x) 与原 VNet 保持一致：返回 (out_seg, features)
    return_dual=True 时返回 (out_int_logits, out_freq_logits) 两路 logits。
    """
    def __init__(
        self,
        in_chns: int = 1,
        class_num: int = 2,
        use_wavelet: bool = False,
        # [新增] 三通道低/高频输入模式：concat([x, low(x), high(x)]) -> 3*in_chns 通道
        # 优先级高于 use_wavelet（两者同时开时，以 use_lh3 为准）
        use_lh3: bool = False,
        lh_kernel: int = 3,
        lh_low_weight: float = 1.0,
        lh_high_weight: float = 1.0,
        mfp_kernels: tuple[int, ...] = (3, 5, 7),
        use_afm: bool = True,
        normalization: str = "batchnorm",
        has_dropout: bool = True,
    ):
        super().__init__()
        self.use_wavelet = use_wavelet
        self.use_lh3 = use_lh3
        self.lh_kernel = int(lh_kernel)
        self.lh_low_weight = float(lh_low_weight)
        self.lh_high_weight = float(lh_high_weight)
        self.mfp_kernels = mfp_kernels
        self.use_afm = use_afm

        if self.use_lh3:
            inner_in_chns = in_chns * 3
        else:
            inner_in_chns = in_chns * ((1 + len(mfp_kernels)) if use_wavelet else 1)
        self.backbone = VNet(
            n_channels=inner_in_chns,
            n_classes=class_num,
            normalization=normalization,
            has_dropout=has_dropout,
        )

        if (not self.use_lh3) and self.use_wavelet and self.use_afm:
            self.afm_gate = nn.Conv3d(
                in_channels=in_chns * len(mfp_kernels),
                out_channels=len(mfp_kernels),
                kernel_size=1,
                bias=True,
            )
        else:
            self.afm_gate = None

    def _split_low_high(self, x: torch.Tensor, kernel_size: int):
        # x: [B, C, X, Y, Z]
        pad = kernel_size // 2
        low = F.avg_pool3d(x, kernel_size=kernel_size, stride=1, padding=pad)
        high = x - low
        return low, high

    def _compute_mfp_highs(self, x: torch.Tensor):
        highs = []
        for k in self.mfp_kernels:
            _, high_k = self._split_low_high(x, kernel_size=int(k))
            highs.append(high_k)

        w = None
        if self.afm_gate is not None:
            high_cat = torch.cat(highs, dim=1)  # [B, C*S, X, Y, Z]
            w = torch.sigmoid(self.afm_gate(high_cat))  # [B, S, X, Y, Z]
            w = w / (w.sum(dim=1, keepdim=True) + 1e-6)

            weighted_highs = []
            for i, high_k in enumerate(highs):
                wk = w[:, i:i+1, ...]  # [B, 1, X, Y, Z]
                weighted_highs.append(high_k * wk)
            highs = weighted_highs

        return highs, w

    def forward(self, x: torch.Tensor, return_dual: bool = False):
        # [新增] 三通道模式：原图 + 低频 + 高频
        if self.use_lh3:
            low, high = self._split_low_high(x, kernel_size=max(1, int(self.lh_kernel)))
            low = low * self.lh_low_weight
            high = high * self.lh_high_weight
            x_int = torch.cat([x, low, high], dim=1)
            out_int, feat_int = self.backbone(x_int)
            if not return_dual:
                return out_int, feat_int
            # 频率分支：保留低频/高频，原图置零，保持 3 通道输入形式
            x_freq = torch.cat([torch.zeros_like(x), low, high], dim=1)
            out_freq, _ = self.backbone(x_freq)
            return out_int, out_freq

        if not self.use_wavelet:
            out_seg, features = self.backbone(x)
            return (out_seg, out_seg) if return_dual else (out_seg, features)

        highs, _ = self._compute_mfp_highs(x)

        x_int = torch.cat([x] + highs, dim=1)
        out_int, feat_int = self.backbone(x_int)

        if not return_dual:
            return out_int, feat_int

        x_freq = torch.cat([torch.zeros_like(x)] + highs, dim=1)
        out_freq, _ = self.backbone(x_freq)
        return out_int, out_freq


def uacfl_net_3d(
    in_chns: int = 1,
    class_num: int = 2,
    ema: bool = False,
    use_wavelet: bool = False,
    use_lh3: bool = False,
    lh_kernel: int = 3,
    lh_low_weight: float = 1.0,
    lh_high_weight: float = 1.0,
    mfp_kernels: tuple[int, ...] = (3, 5, 7),
    use_afm: bool = True,
    normalization: str = "batchnorm",
    has_dropout: bool = True,
):
    """
    3D UACFL 网络工厂接口（用于 LA/VNet）。
    """
    net = UACFLNet3D(
        in_chns=in_chns,
        class_num=class_num,
        use_wavelet=use_wavelet,
        use_lh3=use_lh3,
        lh_kernel=lh_kernel,
        lh_low_weight=lh_low_weight,
        lh_high_weight=lh_high_weight,
        mfp_kernels=mfp_kernels,
        use_afm=use_afm,
        normalization=normalization,
        has_dropout=has_dropout,
    ).cuda()
    if ema:
        for p in net.parameters():
            p.detach_()
    return net
