import numpy as np
import torch
import torch.nn as nn
from ultralytics.nn.modules.conv import Conv


class CoordinateAttention(nn.Module):
    """Coordinate Attention feature enhancer (Section 3.3.2.C, Fig. 4).

    Parameters
    ----------
    in_channels : int
        Number of input channels C_in.
    reduction : int, default=32
        Channel reduction ratio (Hou et al., CVPR 2021), clamped to at least 8 channels.
    """

    def __init__(self, in_channels: int, reduction: int = 32):
        super().__init__()
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        mid_channels = max(8, in_channels // reduction)
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid_channels)
        self.act = nn.SiLU()
        self.conv_h = nn.Conv2d(mid_channels, in_channels, kernel_size=1, bias=False)
        self.conv_w = nn.Conv2d(mid_channels, in_channels, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        _, _, h, w = x.size()
        x_h = self.pool_h(x)
        x_w = self.pool_w(x).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.bn1(self.conv1(y)))
        x_h, x_w = torch.split(y, [h, w], dim=2)
        x_w = x_w.permute(0, 1, 3, 2)
        a_h = self.conv_h(x_h).sigmoid()
        a_w = self.conv_w(x_w).sigmoid()
        return identity * a_h * a_w


class AttentionGeneratorWithCA(nn.Module):
    """Two-stage Spatially-Aware Attention Generator (Path A, Fig. 4 & Algorithm 1).

    Applies Coordinate Attention (ca_reduction=32, min_channels=8) followed by a 1x1
    Conv-BN-SiLU bottleneck (wg_reduction=4, min_channels=1), a 1x1 projection to K
    basis channels, and Softmax normalization along dim=1.
    """

    def __init__(
        self,
        in_channels: int,
        num_bases: int,
        ca_reduction: int = 32,
        wg_reduction: int = 4,
    ):
        super().__init__()
        self.feature_enhancer = CoordinateAttention(in_channels, reduction=ca_reduction)
        mid_channels = max(1, in_channels // wg_reduction)
        self.weight_generator = nn.Sequential(
            Conv(in_channels, mid_channels, 1),
            nn.Conv2d(mid_channels, num_bases, kernel_size=1),
            nn.Softmax(dim=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        enhanced_x = self.feature_enhancer(x)
        return self.weight_generator(enhanced_x)


class CADCF(nn.Module):
    """Context-Aware Dynamic Compositional Filter (Section 3.3.2, Fig. 5, Algorithm 1).

    Parameters
    ----------
    c1 : int
        Number of input channels C_in^(m).
    c2 : int
        Number of output channels C_out^(m).
    n : int, default=1
        Retained for Ultralytics parse_model compatibility (repeat_modules signature);
        not used internally when repeats=1 in the architecture YAML.
    k : int, default=3
        Spatial kernel size (must be a positive odd integer so padding=k//2 preserves H, W).
    num_bases : int, default=8
        Basis-filter dictionary cardinality K per input-channel group.
    init_with_gabor : bool, default=True
        If True, initializes the learnable dictionary D^(m) with L2-normalized oriented
        Gabor filters (Eqs. 1-3); otherwise uses Kaiming normal initialization.
    """

    def __init__(
        self,
        c1: int,
        c2: int,
        n: int = 1,
        k: int = 3,
        num_bases: int = 8,
        init_with_gabor: bool = True,
        *args,
        **kwargs,
    ):
        super().__init__()
        if k <= 0 or k % 2 == 0:
            raise ValueError(f"CA-DCF requires a positive odd kernel size, got k={k}.")
        if num_bases <= 0:
            raise ValueError(f"num_bases must be positive, got {num_bases}.")

        self.c_in, self.c_out, self.k, self.num_bases = c1, c2, k, num_bases
        self.padding = k // 2

        # Module-specific learnable basis-filter dictionary D^(m) of shape (C_in * K, 1, k, k)
        self.basis_conv = nn.Conv2d(
            in_channels=c1,
            out_channels=c1 * num_bases,
            kernel_size=k,
            stride=1,
            padding=self.padding,
            groups=c1,
            bias=False,
        )

        if init_with_gabor:
            self._initialize_with_gabor()
        else:
            nn.init.kaiming_normal_(self.basis_conv.weight, mode="fan_out", nonlinearity="relu")

        self.attention_generator = AttentionGeneratorWithCA(
            c1,
            num_bases,
            ca_reduction=32,
            wg_reduction=4,
        )
        self.output_conv = Conv(c1, c2, 1) if c1 != c2 else nn.Identity()

    def _initialize_with_gabor(self, eps: float = 1e-6, psi: float = 0.0) -> None:
        """Initialize D^(m)[c*K + i, 0, :, :] with L2-normalized Gabor kernels (Eqs. 1-3).

        Row-major coordinate convention: u indexes the row axis (u_idx) and v indexes
        the column axis (v_idx) in kernel[u_idx, v_idx].

        Parameters
        ----------
        eps : float, default=1e-6
            Numerical stability constant epsilon in Eq. (2).
        psi : float, default=0.0
            Phase offset psi in Eq. (1).
        """
        gabor_bank = torch.empty(self.num_bases, 1, self.k, self.k, dtype=torch.float32)
        sigma = self.k / 4.0
        lmbda = float(self.k)
        gamma = 0.5

        for i in range(self.num_bases):
            theta = i * np.pi / self.num_bases
            kernel = np.zeros((self.k, self.k), dtype=np.float32)
            for u_idx in range(self.k):
                for v_idx in range(self.k):
                    # Row-major (u=row, v=col) coordinate indexing
                    u = u_idx - self.padding
                    v = v_idx - self.padding
                    u_theta = u * np.cos(theta) + v * np.sin(theta)
                    v_theta = -u * np.sin(theta) + v * np.cos(theta)
                    kernel[u_idx, v_idx] = (
                        np.exp(-0.5 * (u_theta**2 + (gamma**2) * (v_theta**2)) / (sigma**2))
                        * np.cos(2.0 * np.pi * u_theta / lmbda + psi)
                    )
            norm = float(np.sqrt(np.sum(kernel**2)))
            kernel = kernel / (norm + eps)
            gabor_bank[i, 0] = torch.from_numpy(kernel)

        # Interleaved layout matching Eq. (3) & Algorithm 1 Line 4: D^(m)[c*K + i, 0, :, :] <- G_tilde_i
        gabor_kernels = gabor_bank.repeat(self.c_in, 1, 1, 1)
        with torch.no_grad():
            self.basis_conv.weight.copy_(gabor_kernels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.size()
        # Path A: Spatially-Aware Attention Map A with shape (B, K, H, W)
        attention_weights = self.attention_generator(x)

        # Path B: Grouped convolution via D^(m) -> (B, C_in * K, H, W) -> (B, K, C_in, H, W)
        intermediate_outputs = self.basis_conv(x)
        intermediate_outputs = (
            intermediate_outputs.view(b, self.c_in, self.num_bases, h, w).permute(0, 2, 1, 3, 4)
        )

        # Dynamic spatial composition (Eq. 6)
        output = torch.sum(attention_weights.unsqueeze(2) * intermediate_outputs, dim=1)
        return self.output_conv(output)