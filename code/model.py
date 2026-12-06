# -*- coding: utf-8 -*-
"""TCN-GRU backbone with identity-initialised static monotonic voltage
residual calibration.

    logit_t = f_theta(x_t) + ( W_phi(v_t) - v_t )
    SOC_t   = sigmoid(logit_t)

`f_theta` is the TCN-GRU backbone producing the base logit; `v_t` is the
normalised terminal voltage (input channel 0).

`W_phi` is a piecewise-linear spline on [0,1] with 12 intervals. Its slopes
are `softplus(theta)`, normalised so that W(0)=0 and W(1)=1. The parameters
are initialised to zero, which gives unit slopes and hence W_phi(v) = v for
all v. The residual term (W_phi(v_t) - v_t) is therefore *exactly* zero at
initialisation: the model starts numerically identical to the plain backbone
and only learns a correction.

The calibration is STATIC: W_phi depends on v_t alone, not on the hidden
state. This is the configuration reported in the manuscript (Section
"Identity-Initialized Static Monotonic Voltage Residual Calibration").
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TCNEncoder(nn.Module):
    """Three dilated causal convolutions followed by a GRU."""

    def __init__(self, in_ch=4, channels=(64, 64, 64), kernel=3,
                 dilations=(1, 2, 4), gru_hidden=128):
        super().__init__()
        self.convs = nn.ModuleList()
        prev = in_ch
        for ch, d in zip(channels, dilations):
            self.convs.append(
                nn.Conv1d(prev, ch, kernel, dilation=d,
                          padding=(kernel - 1) * d))
            prev = ch
        self.gru = nn.GRU(channels[-1], gru_hidden, batch_first=True)

    def forward(self, x):
        xt = x.transpose(1, 2)
        L = xt.shape[-1]
        for conv in self.convs:
            xt = F.relu(conv(xt))[:, :, :L]          # preserve causal length
        return self.gru(xt.transpose(1, 2))[0]


class StaticMonotonicSpline(nn.Module):
    """Static piecewise-linear spline: W(0)=0, W(1)=1, strictly positive slope.

    12 free parameters (`theta`), no dependence on the hidden state.
    Initialising theta=0 gives unit interval slopes -> W(v)=v exactly.
    """

    def __init__(self, intervals=12):
        super().__init__()
        self.M = intervals
        self.theta = nn.Parameter(torch.zeros(intervals))
        grid = torch.linspace(0.0, 1.0, intervals + 1)
        self.register_buffer("grid", grid)
        self.register_buffer("widths", grid[1:] - grid[:-1])

    def slopes(self):
        gamma = F.softplus(self.theta) + 1e-4
        return gamma / (gamma * self.widths).sum().clamp(min=1e-6)

    def forward(self, v):
        alpha = self.slopes()                                # (M,)
        cum = torch.cumsum(alpha * self.widths, dim=-1)      # (M,)
        height = torch.cat([torch.zeros_like(cum[:1]), cum])

        vc = v.clamp(1e-6, 1.0 - 1e-6)
        k = torch.bucketize(vc.contiguous(), self.grid[1:-1]).clamp(0, self.M - 1)
        return height[k] + alpha[k] * (vc - self.grid[k]), alpha


class SOCModel(nn.Module):
    def __init__(self, in_ch=4, channels=(64, 64, 64), kernel=3,
                 dilations=(1, 2, 4), gru_hidden=128, reg_hidden=64,
                 intervals=12, use_warp=True):
        super().__init__()
        self.use_warp = use_warp
        self.encoder = TCNEncoder(in_ch, channels, kernel, dilations, gru_hidden)
        self.reg = nn.Sequential(nn.Linear(gru_hidden, reg_hidden), nn.ReLU(),
                                 nn.Linear(reg_hidden, 1))
        if use_warp:
            self.spline = StaticMonotonicSpline(intervals)

    def forward(self, x, return_warp=False):
        h = self.encoder(x)                       # (B, L, H)
        base_logit = self.reg(h).squeeze(-1)      # (B, L)

        if not self.use_warp:
            soc = torch.sigmoid(base_logit)
            return (soc, None, None) if return_warp else soc

        v_t = x[..., 0]                           # normalised terminal voltage
        u, alpha = self.spline(v_t)               # (B, L) residual target
        soc = torch.sigmoid(base_logit + (u - v_t))
        if return_warp:
            return soc, u, alpha
        return soc


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
