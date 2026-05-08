from __future__ import absolute_import, division, print_function

import math

import numpy as np
import torch
import torch.nn as nn

from collections import OrderedDict
from layers import *
from .dem import DEM
from .spm import SPM
from .MultiResUNet import Respath


class DepthDecoder(nn.Module):
    def __init__(self, num_ch_enc, scales=range(4), num_output_channels=1, use_skips=True):
        super(DepthDecoder, self).__init__()

        self.num_output_channels = num_output_channels
        self.use_skips = use_skips
        self.upsample_mode = 'nearest'
        self.scales = scales

        self.num_ch_enc = num_ch_enc  # np.array([64, 64, 128, 256, 512])
        self.num_ch_dec = np.array([16, 32, 64, 128, 256])

        # decoder
        self.convs = OrderedDict()

        self.convs[("nconv", 0)] = NestConv(channels=64, num=4)
        self.convs[("nconv", 1)] = NestConv(channels=64, num=3)
        self.convs[("nconv", 2)] = NestConv(channels=128, num=2)
        self.convs[("nconv", 3)] = NestConv(channels=256, num=1)

        # self.convs[("nconv", 0)] = Respath(num_in_filters=64, num_out_filters=64, respath_length=4)
        # self.convs[("nconv", 1)] = Respath(num_in_filters=64, num_out_filters=64, respath_length=3)
        # self.convs[("nconv", 2)] = Respath(num_in_filters=128, num_out_filters=128, respath_length=2)
        # self.convs[("nconv", 3)] = Respath(num_in_filters=256, num_out_filters=256, respath_length=1)

        self.convs[("nc_conv_d", 4)] = ConvBlock(512, 256)
        self.convs[("nc_conv_d", 3)] = ConvBlock(256, 128)
        self.convs[("nc_conv_d", 2)] = ConvBlock(128, 64)
        self.convs[("nc_conv_d", 1)] = ConvBlock(128, 64)
        self.convs[("nc_conv_d", 0)] = ConvBlock(64, 32)

        self.convs[("dem", 4)] = DEM(512)
        self.convs[("dem", 3)] = DEM(256)
        self.convs[("dem", 2)] = DEM(128)
        self.convs[("dem", 1)] = DEM(128)
        self.convs[("dem", 0)] = DEM(64)

        # self.convs[("sel", 4)] = SELayer(512)
        # self.convs[("sel", 3)] = SELayer(256)
        # self.convs[("sel", 2)] = SELayer(128)
        # self.convs[("sel", 1)] = SELayer(96)
        # self.convs[("sel", 0)] = SELayer(16)
        #
        # self.convs[("fsel", 4)] = fSEModule(256, 256)
        # self.convs[("fsel", 3)] = fSEModule(128, 128)
        # self.convs[("fsel", 2)] = fSEModule(64, 64)
        # self.convs[("fsel", 1)] = fSEModule(32, 64)
        # self.convs[("fsel", 0)] = fSEModule(16, 16)

        # self.convs[("3x3", 3)] = Two_Conv3x3(channel=128)
        # self.convs[("3x3", 2)] = Two_Conv3x3(channel=64)
        # self.convs[("3x3", 1)] = Two_Conv3x3(channel=32)
        # self.convs[("3x3", 0)] = Two_Conv3x3(channel=16)
        self.convs[("3x3", 3)] = Two_Conv3x3(channel=64)
        self.convs[("3x3", 2)] = Two_Conv3x3(channel=64)
        self.convs[("3x3", 1)] = Two_Conv3x3(channel=128)
        self.convs[("3x3", 0)] = Two_Conv3x3(channel=256)

        # self.convs[("channel", 3)] = ChannelAttention(in_planes=128)
        # self.convs[("channel", 2)] = ChannelAttention(in_planes=64)
        # self.convs[("channel", 1)] = ChannelAttention(in_planes=32)
        # self.convs[("channel", 0)] = ChannelAttention(in_planes=16)
        #
        # self.convs[("SCB", 3)] = SeparableConvBlock(in_channels=128, out_channels=128)
        # self.convs[("SCB", 2)] = SeparableConvBlock(in_channels=64, out_channels=64)
        # self.convs[("SCB", 1)] = SeparableConvBlock(in_channels=32, out_channels=32)
        # self.convs[("SCB", 0)] = SeparableConvBlock(in_channels=16, out_channels=16)

        for i in range(4, -1, -1):
            # upconv_0

            num_ch_in = self.num_ch_enc[-1] if i == 4 else self.num_ch_dec[i + 1]
            num_ch_out = self.num_ch_dec[i]
            self.convs[("upconv", i, 0)] = ConvBlock(num_ch_in, num_ch_out)

            # upconv_1
            num_ch_in = self.num_ch_dec[i]
            if self.use_skips and i > 0:
                num_ch_in += self.num_ch_enc[i - 1]
            num_ch_out = self.num_ch_dec[i]
            # print(num_ch_in, num_ch_out, i)
            self.convs[("upconv", i, 1)] = ConvBlock(num_ch_in, num_ch_out)
            # print(num_ch_in, num_ch_out)

        self.dem_ch_dec = [256, 128, 64, 64]
        for s in self.scales:
            self.convs[("dispconv", s)] = Conv3x3(self.dem_ch_dec[s], self.num_output_channels)
        # for s in self.scales:
        #     self.convs[("dispconv", s)] = Conv3x3(self.num_ch_dec[s], self.num_output_channels)

        self.s_attention = SpatialAttention(kernel_size=7)
        self.spm = SPM(self.num_ch_enc[-1])
        self.decoder = nn.ModuleList(list(self.convs.values()))
        self.sigmoid = nn.Sigmoid()

    def forward(self, input_features):
        self.outputs = {}
        NC_input_features = []
        x = self.spm(input_features[-1])

        for i in range(3, -1, -1):
            nc_x = self.convs[("nconv", i)](input_features[i])
            nc_x = self.s_attention(nc_x)
            if i == 3:
                nc_0 = upsample(self.convs[("nc_conv_d", i + 1)](x))
                nc_x = torch.cat((nc_x, nc_0), dim=1)
            else:
                nc_x = torch.cat((nc_x, self.outputs[("dem", i + 1)]), dim=1)

            nc_x = self.convs[("dem", i + 1)](nc_x)
            nc_x = self.convs[("nc_conv_d", i + 1)](nc_x)
            if i < 2:
                self.outputs[("dem", i)] = upsample(nc_x)
            else:
                self.outputs[("dem", i)] = upsample(self.convs[("nc_conv_d", i)](nc_x))
            NC_input_features.append(nc_x + input_features[i])

        # NC_input_features[3] = self.convs[("nc_conv_d", 0)](NC_input_features[3])
        # print('2', NC_input_features[0].shape, NC_input_features[1].shape, NC_input_features[2].shape, NC_input_features[3].shape)

        # print('3', input_features[0].shape, input_features[1].shape, input_features[2].shape, input_features[3].shape, input_features[4].shape, )
        for i in range(len(NC_input_features)):
            x = NC_input_features[i]
            x = upsample(x)
            x = self.convs[("3x3", i)](x)
            # print(i)
            self.outputs[("disp", 3 - i)] = self.sigmoid(self.convs[("dispconv", i)](x))
            # print(self.outputs[("disp", i)].shape)
        return self.outputs
        # for i in range(4, -1, -1):
        #     x = self.convs[("upconv", i, 0)](x)
        #     x = [upsample(x)]
        #     if self.use_skips and i > 0:
        #         # x += [NC_input_features[4 - i]]
        #         x = [self.convs[("fsel", i)](x, [NC_input_features[4 - i]])]
        #     # else:
        #     x = torch.cat(x, 1)
        #     # x = self.convs[("upconv", i, 1)](x)
        #     if i in self.scales:
        #         x = self.convs[("3x3", i)](x)
        #         # x = self.convs[("SCB", i)](self.convs[("channel", i)](x))
        #         print(x.shape)
        #         self.outputs[("disp", i)] = self.sigmoid(self.convs[("dispconv", i)](x))
        #         print(self.outputs[("disp", i)].shape)
        # return self.outputs


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()

        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')

    def forward(self, in_feature):
        x = in_feature
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        # x = avg_out
        # x = max_out
        x = self.conv1(x)
        return self.sigmoid(x).expand_as(in_feature) * in_feature

#
# class SeparableConvBlock(nn.Module):
#     def __init__(self, in_channels, out_channels=None, stride=1):
#         super(SeparableConvBlock, self).__init__()
#         if out_channels is None:
#             out_channels = in_channels
#
#         self.depthwise_conv = Conv2dStaticSamePadding(in_channels, in_channels, kernel_size=3, stride=stride,
#                                                       groups=in_channels, bias=False)
#         self.pointwise_conv = Conv2dStaticSamePadding(in_channels, out_channels, kernel_size=1, stride=1)
#
#     # @profile
#     def forward(self, x):
#         x = self.depthwise_conv(x)
#         x = self.pointwise_conv(x)
#         return x
#
#
# class Conv2dStaticSamePadding(nn.Module):
#     def __init__(self, in_channels, out_channels, kernel_size, stride=1, bias=True, groups=1, dilation=1, **kwargs):
#         super().__init__()
#         self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride,
#                               bias=bias, groups=groups)
#         self.stride = self.conv.stride
#         self.kernel_size = self.conv.kernel_size
#         self.dilation = self.conv.dilation
#
#         if isinstance(self.stride, int):
#             self.stride = [self.stride] * 2
#         elif len(self.stride) == 1:
#             self.stride = [self.stride[0]] * 2
#
#         if isinstance(self.kernel_size, int):
#             self.kernel_size = [self.kernel_size] * 2
#         elif len(self.kernel_size) == 1:
#             self.kernel_size = [self.kernel_size[0]] * 2
#
#     # @profile
#     def forward(self, x):
#         h, w = x.shape[-2:]
#
#         extra_h = (math.ceil(w / self.stride[1]) - 1) * self.stride[1] - w + self.kernel_size[1]
#         extra_v = (math.ceil(h / self.stride[0]) - 1) * self.stride[0] - h + self.kernel_size[0]
#
#         left = extra_h // 2
#         right = extra_h - left
#         top = extra_v // 2
#         bottom = extra_v - top
#
#         x = F.pad(x, [left, right, top, bottom])
#
#         x = self.conv(x)
#         return x
#
# class ChannelAttention(nn.Module):
#     def __init__(self, in_planes, ratio=16):
#         super(ChannelAttention, self).__init__()
#         self.avg_pool = nn.AdaptiveAvgPool2d(1)
#
#         self.fc = nn.Sequential(
#             nn.Linear(in_planes, in_planes // ratio, bias=False),
#             nn.ReLU(inplace=True),
#             nn.Linear(in_planes // ratio, in_planes, bias=False)
#         )
#         self.sigmoid = nn.Sigmoid()
#         for m in self.modules():
#             if isinstance(m, nn.Conv2d):
#                 nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
#
#     def forward(self, in_feature):
#         x = in_feature
#         b, c, _, _ = in_feature.size()
#         avg_out = self.fc(self.avg_pool(x).view(b, c)).view(b, c, 1, 1)
#         out = avg_out
#         return self.sigmoid(out).expand_as(in_feature) * in_feature


# # Copyright Niantic 2019. Patent Pending. All rights reserved.
# #
# # This software is licensed under the terms of the Monodepth2 licence
# # which allows for non-commercial use only, the full terms of which are made
# # available in the LICENSE file.
#
# from __future__ import absolute_import, division, print_function
#
# import numpy as np
# import torch
# import torch.nn as nn
#
# from collections import OrderedDict
# import torch.nn.functional as F
#
# import torchvision.utils
#
# from layers import *
# import networks
# from .spm import SPM
# from .dem import DEM
#
# class DepthDecoder(nn.Module):
#     def __init__(self, num_ch_enc, scales=range(4), num_output_channels=1, use_skips=True):
#         super(DepthDecoder, self).__init__()
#
#         self.num_output_channels = num_output_channels
#         self.use_skips = use_skips
#         self.upsample_mode = 'nearest'
#         self.scales = scales
#
#         # self.num_ch_enc = np.array([64, 64, 128, 256, 512])
#         self.num_ch_enc = num_ch_enc
#         self.num_ch_dec = np.array([16, 32, 64, 128, 256])
#         self.spm = SPM(in_dim=512)
#
#
#         # decoder
#         self.convs = OrderedDict()
#         # self.convs['DEM', 5] = DEM(channel=512)
#         self.convs['DEM', 4] = DEM(channel=512)
#         self.convs['DEM', 3] = DEM(channel=256)
#         self.convs['DEM', 2] = DEM(channel=128)
#         self.convs['DEM', 1] = DEM(channel=64)
#         self.convs['DEM', 0] = DEM(channel=32)
#         for i in range(4, -1, -1):
#             # upconv_0
#             num_ch_in = self.num_ch_enc[-1] if i == 4 else self.num_ch_dec[i + 1]  # 输入刚开始512通道
#             num_ch_out = self.num_ch_dec[i]  # 输出刚开始256通道
#             self.convs[("upconv", i, 0)] = ConvBlock(num_ch_in, num_ch_out)  # 将输入、输入出通道作为输入进行卷积
#
#             # upconv_1
#             num_ch_in = self.num_ch_dec[i]
#             if self.use_skips and i > 0:
#                 num_ch_in += self.num_ch_enc[i - 1]
#             num_ch_out = self.num_ch_dec[i]
#             self.convs[("upconv", i, 1)] = ConvBlock(num_ch_in, num_ch_out)
#
#         for s in self.scales:
#             self.convs[("dispconv", s)] = Conv3x3(self.num_ch_dec[s], self.num_output_channels)
#         self.decoder = nn.ModuleList(list(self.convs.values()))
#         self.sigmoid = nn.Sigmoid()
#
#
#     def forward(self, input_features):
#         self.outputs = {}
#
#         x = input_features[-1]
#         # print(input_features[0].shape, input_features[1].shape, input_features[2].shape, input_features[3].shape, input_features[4].shape)
#         for i in range(4, -1, -1):
#             x = self.convs['DEM', i](x)
#             x = self.convs[("upconv", i, 0)](x)
#             x = [upsample(x)]
#             if self.use_skips and i > 0:
#                 x += [input_features[i - 1]]
#             x = torch.cat(x, 1)
#
#             x = self.convs[("upconv", i, 1)](x)
#             if i in self.scales:
#                 self.outputs[("disp", i)] = self.sigmoid(self.convs[("dispconv", i)](x))  # 4个尺度进行12次解码分别是0帧四次，-1帧的四次，1帧的四次
#
#         return self.outputs
