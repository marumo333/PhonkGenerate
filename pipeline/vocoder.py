"""BigVGAN-base 44.1 kHz 改変。公式重みは読まない。一から学習する。

hop 512 になるよう、upsample は 8, 8, 4, 2。メルは 128 ビン。
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm

N_MELS = 128
UPSAMPLE_RATES = (8, 8, 4, 2)
UPSAMPLE_KERNELS = (16, 16, 8, 4)
RESBLOCK_KERNELS = (3, 7, 11)
RESBLOCK_DILATIONS = ((1, 3, 5), (1, 3, 5), (1, 3, 5))
INITIAL_CHANNELS = 512


class SnakeBeta(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.exp().view(1, -1, 1)
        beta = self.beta.exp().view(1, -1, 1)
        return x + (1.0 / (beta + 1e-9)) * torch.sin(alpha * x).pow(2)


class AMPBlock(nn.Module):
    def __init__(self, channels: int, kernel: int, dilations: tuple[int, ...]):
        super().__init__()
        self.convs1 = nn.ModuleList()
        self.convs2 = nn.ModuleList()
        self.acts1 = nn.ModuleList()
        self.acts2 = nn.ModuleList()
        for dilation in dilations:
            pad = (kernel * dilation - dilation) // 2
            self.convs1.append(weight_norm(nn.Conv1d(channels, channels, kernel, dilation=dilation, padding=pad)))
            self.convs2.append(weight_norm(nn.Conv1d(channels, channels, kernel, dilation=1, padding=(kernel - 1) // 2)))
            self.acts1.append(SnakeBeta(channels))
            self.acts2.append(SnakeBeta(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for conv1, conv2, act1, act2 in zip(self.convs1, self.convs2, self.acts1, self.acts2, strict=True):
            residual = x
            x = conv2(act2(conv1(act1(x))))
            x = x + residual
        return x


class BigVGANBase44k(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv_pre = weight_norm(nn.Conv1d(N_MELS, INITIAL_CHANNELS, 7, padding=3))
        self.ups = nn.ModuleList()
        self.resblocks = nn.ModuleList()
        channels = INITIAL_CHANNELS
        for rate, kernel in zip(UPSAMPLE_RATES, UPSAMPLE_KERNELS, strict=True):
            self.ups.append(
                weight_norm(nn.ConvTranspose1d(channels, channels // 2, kernel, stride=rate, padding=(kernel - rate) // 2))
            )
            channels //= 2
            for res_kernel, dilations in zip(RESBLOCK_KERNELS, RESBLOCK_DILATIONS, strict=True):
                self.resblocks.append(AMPBlock(channels, res_kernel, dilations))
        self.act_post = SnakeBeta(channels)
        self.conv_post = weight_norm(nn.Conv1d(channels, 1, 7, padding=3))
        self.num_kernels = len(RESBLOCK_KERNELS)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        x = self.conv_pre(mel)
        for index, up in enumerate(self.ups):
            x = up(x)
            summed = 0.0
            for res_index in range(self.num_kernels):
                summed = summed + self.resblocks[index * self.num_kernels + res_index](x)
            x = summed / self.num_kernels
        x = self.conv_post(self.act_post(x))
        return torch.tanh(x)


class PeriodDiscriminator(nn.Module):
    def __init__(self, period: int):
        super().__init__()
        self.period = period
        channels = (1, 32, 128, 512, 1024, 1024)
        self.convs = nn.ModuleList()
        for index in range(len(channels) - 1):
            self.convs.append(
                weight_norm(
                    nn.Conv2d(
                        channels[index],
                        channels[index + 1],
                        (5, 1),
                        stride=(3, 1) if index < len(channels) - 2 else (1, 1),
                        padding=(2, 0),
                    )
                )
            )
        self.out = weight_norm(nn.Conv2d(1024, 1, (3, 1), padding=(1, 0)))

    def forward(self, audio: torch.Tensor, return_features: bool = False):
        batch, _, length = audio.shape
        if length % self.period:
            audio = F.pad(audio, (0, self.period - length % self.period))
            length = audio.shape[-1]
        x = audio.view(batch, 1, length // self.period, self.period)
        features = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            features.append(x)
        score = self.out(x).flatten(1)
        if return_features:
            return score, features
        return score


class MultiPeriodDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.periods = nn.ModuleList(PeriodDiscriminator(period) for period in (2, 3, 5, 7, 11))

    def forward(self, audio: torch.Tensor, return_features: bool = False):
        scores = []
        features = []
        for disc in self.periods:
            if return_features:
                score, fmap = disc(audio, return_features=True)
                scores.append(score)
                features.append(fmap)
            else:
                scores.append(disc(audio))
        if return_features:
            return scores, features
        return scores


def feature_matching_loss(real_features, fake_features) -> torch.Tensor:
    """BigVGAN と同じく、識別器の中間特徴の L1 を足す。"""
    loss = None
    for real_maps, fake_maps in zip(real_features, fake_features, strict=True):
        for real_map, fake_map in zip(real_maps, fake_maps, strict=True):
            term = F.l1_loss(fake_map, real_map.detach())
            loss = term if loss is None else loss + term
    if loss is None:
        raise ValueError("特徴が空")
    return loss * 2.0


def generator_param_count() -> int:
    return sum(parameter.numel() for parameter in BigVGANBase44k().parameters())
