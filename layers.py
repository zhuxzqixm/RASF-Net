# Copyright Niantic 2019. Patent Pending. All rights reserved.
#
# This software is licensed under the terms of the Monodepth2 licence
# which allows for non-commercial use only, the full terms of which are made
# available in the LICENSE file.

from __future__ import absolute_import, division, print_function

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch
#from torchvision.models.mobilenet import _make_divisible
from torchvision.models.mobilenetv2 import _make_divisible

class fSEModule(nn.Module):
    def __init__(self, high_feature_channel, low_feature_channels, output_channel=None):
        super(fSEModule, self).__init__()
        in_channel = high_feature_channel + low_feature_channels
        out_channel = high_feature_channel
        if output_channel is not None:
            out_channel = output_channel
        reduction = 16
        channel = in_channel
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False)
        )

        self.sigmoid = nn.Sigmoid()

        self.conv_se = nn.Conv2d(in_channels=in_channel, out_channels=out_channel, kernel_size=1, stride=1)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, high_features, low_features):
        features = high_features
        features += low_features
        features = torch.cat(features, 1)

        b, c, _, _ = features.size()
        y = self.avg_pool(features).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)

        y = self.sigmoid(y)
        features = features * y.expand_as(features)

        return self.relu(self.conv_se(features))

def disp_to_depth(disp, min_depth, max_depth):
    """Convert network's sigmoid output into depth prediction
    The formula for this conversion is given in the 'additional considerations'
    section of the paper.将网络的 S 形输出转换为深度预测   此转换的公式在“其他注意事项”中给出  部分。
    """
    #print('视差图：',disp.shape )
    #print('视差图：', disp)
    min_disp = 1 / max_depth
    max_disp = 1 / min_depth
    scaled_disp = min_disp + (max_disp - min_disp) * disp
    depth = 1 / scaled_disp
    #print("视察转深度图",depth)

    return scaled_disp, depth

#归一化深度
# def min_max_normalization(data):
#     # 将数据缩放到[0, 1]范围内
#     min_val = np.min(data)
#     max_val = np.max(data)
#     norm_data = (data - min_val) / (max_val - min_val)
#     return norm_data
#
# def z_score_normalization(data):
#     # 对数据进行Z-score标准化
#     mean_val = np.mean(data)
#     std_val = np.std(data)
#     norm_data = (data - mean_val) / std_val
#     return norm_data
# 其中，min_max_normalization() 和 z_score_normalization() 分别实现了最小最大规范化和Z-score归一化技术。两个函数均接收一个Numpy数组作为输入，并返回进行归一化处理后的结果。
#
# 最小最大规范化将数据缩放到[0, 1]范围内，按照公式进行计算即可。而对于Z-score归一化，则先计算出数据的平均值和标准差，然后利用公式进行归一化处理。
def transformation_from_parameters(axisangle, translation, invert=False):
    """Convert the network's (axisangle, translation) output into a 4x4 matrix  将网络的（轴角、平移）输出转换为 4x4 矩阵
    """
    R = rot_from_axisangle(axisangle)
    t = translation.clone()

    if invert:
        R = R.transpose(1, 2)
        t *= -1

    T = get_translation_matrix(t)

    if invert:
        M = torch.matmul(R, T)
    else:
        M = torch.matmul(T, R)
    #print('M',M.shape)
    return M


def get_translation_matrix(translation_vector):
    """Convert a translation vector into a 4x4 transformation matrix   将平移向量转换为 4x4 转换矩阵
    """
    T = torch.zeros(translation_vector.shape[0], 4, 4).to(device=translation_vector.device)

    t = translation_vector.contiguous().view(-1, 3, 1)

    T[:, 0, 0] = 1
    T[:, 1, 1] = 1
    T[:, 2, 2] = 1
    T[:, 3, 3] = 1
    T[:, :3, 3, None] = t
    #print("位姿矩阵T：",T)

    return T


def rot_from_axisangle(vec):
    """Convert an axisangle rotation into a 4x4 transformation matrix
    (adapted from https://github.com/Wallacoloo/printipi)
    Input 'vec' has to be Bx1x3
    将轴角旋转反转为 4x4 变换矩阵
    （改编自 https://github.com/Wallacoloo/printipi）
    输入 'vec' 必须为 Bx1x3
    """
    angle = torch.norm(vec, 2, 2, True)
    axis = vec / (angle + 1e-7)

    ca = torch.cos(angle)
    sa = torch.sin(angle)
    C = 1 - ca

    x = axis[..., 0].unsqueeze(1)
    y = axis[..., 1].unsqueeze(1)
    z = axis[..., 2].unsqueeze(1)

    xs = x * sa
    ys = y * sa
    zs = z * sa
    xC = x * C
    yC = y * C
    zC = z * C
    xyC = x * yC
    yzC = y * zC
    zxC = z * xC

    rot = torch.zeros((vec.shape[0], 4, 4)).to(device=vec.device)

    rot[:, 0, 0] = torch.squeeze(x * xC + ca)
    rot[:, 0, 1] = torch.squeeze(xyC - zs)
    rot[:, 0, 2] = torch.squeeze(zxC + ys)
    rot[:, 1, 0] = torch.squeeze(xyC + zs)
    rot[:, 1, 1] = torch.squeeze(y * yC + ca)
    rot[:, 1, 2] = torch.squeeze(yzC - xs)
    rot[:, 2, 0] = torch.squeeze(zxC - ys)
    rot[:, 2, 1] = torch.squeeze(yzC + xs)
    rot[:, 2, 2] = torch.squeeze(z * zC + ca)
    rot[:, 3, 3] = 1

    return rot


def ResidualBlock(in_channels, out_channels, stride=1):
    return torch.nn.Sequential(
        nn.PReLU(),
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=True),
        nn.PReLU(),
        nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=True)
    )


# upsample block
def UpsampleBlock(in_channels, out_channels, stride=1):
    return torch.nn.Sequential(
        nn.Upsample(scale_factor=2, mode='bilinear'),
        nn.PReLU(),
        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=True),
        # 	nn.PReLU(),
        # nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=True),
    )


class NestConv(nn.Module):
    def __init__(self, channels, num):
        super(NestConv, self).__init__()
        self.conv1x3 = nn.Conv2d(int(channels), int(channels), kernel_size=(1, 3), stride=1, padding=[0, 1])
        self.conv3x3 = nn.Conv2d(int(channels), int(channels), kernel_size=3, stride=1, padding=1)
        self.conv3x1 = nn.Conv2d(int(channels), int(channels), kernel_size=(3, 1), stride=1, padding=[1, 0])
        self.num = num
        self.bn = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU()

    def forward(self, x):
        for i in range(self.num):
            out_1x3 = self.conv1x3(x)
            out_3x3 = self.conv3x3(x)
            out_3x1 = self.conv3x1(x)

            x = x + out_1x3 + out_3x3 + out_3x1
        out = x
        return self.relu(self.bn(out))

class NestConv1(nn.Module):
    def __init__(self, channels, num):
        super(NestConv1, self).__init__()

        self.conv3x3 = nn.Conv2d(int(channels), int(channels), kernel_size=3, stride=1, padding=1)
        self.conv1x1 = nn.Conv2d(int(channels), int(channels), kernel_size=1, stride=1)
        self.num = num
        self.bn = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU()

    def forward(self, x):

        for i in range(self.num):
            out_3x3 = self.conv3x3(x)
            out_1x1 = self.conv1x1(x)
            x = out_3x3 + out_1x1
        out = x
        return self.relu(self.bn(out))



class h_sigmoid(nn.Module):
    def __init__(self, inplace=True):
        super(h_sigmoid, self).__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x):
        return self.relu(x + 3) / 6


class h_swish(nn.Module):
    def __init__(self, inplace=True):
        super(h_swish, self).__init__()
        self.sigmoid = h_sigmoid(inplace=inplace)

    def forward(self, x):
        return x * self.sigmoid(x)


class SELayer(nn.Module):
    def __init__(self, channel, reduction=4):
        super(SELayer, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, _make_divisible(channel // reduction, 8)),
            nn.ReLU(inplace=True),
            nn.Linear(_make_divisible(channel // reduction, 8), channel),
            h_sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y


def conv_3x3_bn(inp, oup, stride):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        nn.BatchNorm2d(oup),
        h_swish()
    )


def conv_1x1_bn(inp, oup):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
        nn.BatchNorm2d(oup),
        h_swish()
    )


class Two_Conv3x3(nn.Module):
    """Layer to pad and convolve input   层到填充和卷积输入
    """
    def __init__(self, channel):
        super(Two_Conv3x3, self).__init__()

        self.conv = nn.Conv2d(int(channel), int(channel), kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        x = self.conv(x)
        return self.conv(x)


class ConvBlock(nn.Module):
    """Layer to perform a convolution followed by ELU  执行卷积的层，后跟 ELU
    """
    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()

        self.conv = Conv3x3(in_channels, out_channels)
        self.nonlin = nn.ELU(inplace=True)

    def forward(self, x):
        out = self.conv(x)
        out = self.nonlin(out)
        return out


class Conv3x3(nn.Module):
    """Layer to pad and convolve input   层到填充和卷积输入
    """
    def __init__(self, in_channels, out_channels, use_refl=True):
        super(Conv3x3, self).__init__()

        if use_refl:
            self.pad = nn.ReflectionPad2d(1)#填充的值就是对应边界旁边的值按填充参数反射过去，即反射填充
        else:
            self.pad = nn.ZeroPad2d(1)#零填充
        self.conv = nn.Conv2d(int(in_channels), int(out_channels), 3)

    def forward(self, x):
        out = self.pad(x)
        out = self.conv(out)
        return out


class BackprojectDepth(nn.Module):
    """Layer to transform a depth image into a point cloud  用于将深度图像转换为点云的图层
    """
    def __init__(self, batch_size, height, width):
        super(BackprojectDepth, self).__init__()

        self.batch_size = batch_size
        self.height = height
        self.width = width

        meshgrid = np.meshgrid(range(self.width), range(self.height), indexing='xy')#定义一个xy的矩阵
        #print(meshgrid)
        self.id_coords = np.stack(meshgrid, axis=0).astype(np.float32)#将矩阵堆叠，axis=0  进行整体堆叠 2 * 640 * 192
        # print(self.id_coords)
        self.id_coords = nn.Parameter(torch.from_numpy(self.id_coords),
                                      requires_grad=False)#参数化张量，requires_grad=False不进行梯度运算
        #print("id_coords的大小：",self.id_coords.shape)

        self.ones = nn.Parameter(torch.ones(self.batch_size, 1, self.height * self.width),
                                 requires_grad=False)
        #print("ones的大小",self.ones.shape)

        self.pix_coords = torch.unsqueeze(torch.stack(
            [self.id_coords[0].view(-1), self.id_coords[1].view(-1)], 0), 0)

        # print(self.pix_coords)
        self.pix_coords = self.pix_coords.repeat(batch_size, 1, 1)#全连接层
        # print('self.pix_coords.shape',self.pix_coords.shape)
        self.pix_coords = nn.Parameter(torch.cat([self.pix_coords, self.ones], 1),
                                       requires_grad=False)#参数化


    def forward(self, depth, inv_K):
        #ps ~ K Tt+s Dt(pt) K-1 pt
        # print('深度图shape：',depth.shape)
        #print(depth[2])
        # for i in depth[2]:
        #     print(i)
        # print('inv_K的shape：',inv_K.shape)
        # print('123', self.pix_coords)
        # self.pix_coords_0 = self.pix_coords
        cam_points = torch.matmul(inv_K[:, :3, :3], self.pix_coords)#矩阵相乘,inv_k 第一维取全部元素，第二维取0到3个元素，第三维去0到3个元素
        # print(cam_points)
        # print('cam', cam_points.shape, depth.reshape(self.batch_size, 1, -1).shape)
        # print('1', cam_points.shape)
        cam_points = depth.reshape(self.batch_size, 1, -1) * cam_points#改变矩阵维度
        # print(cam_points)
        # print('改变矩阵维度：',cam_points.shape)
        cam_points = torch.cat([cam_points, self.ones], 1)





        return cam_points


class Project3D(nn.Module):
    """Layer which projects 3D points into a camera with intrinsics K and at position T  将 3D 点投影到具有内在 K 且位置 T 的相机中的图层
    """
    def __init__(self, batch_size, height, width, eps=1e-7):
        super(Project3D, self).__init__()

        self.batch_size = batch_size
        self.height = height
        self.width = width
        self.eps = eps

        self.T_0 = torch.eye(4).unsqueeze(0).expand(batch_size, -1, -1)
        self.T_0 = nn.Parameter(self.T_0, requires_grad=False)
    def forward(self, points, K, T):
        # #合起来
        # if frame_id == 's':
        #     P = torch.matmul(K, T)[:, :3, :]
        #     cam_points = torch.matmul(P, points)
        # #分开
        # # cam_points = torch.matmul(T, points)
        # # cam_points = cam_points.permute(0, 2, 1)
        # # cam_points[:, :, 3] = (cam_points[:, :, 2:3] + dist).squeeze(2)
        # # cam_points = cam_points.permute(0, 2 ,1)
        # else:
        #     cam_points = points
        #     cam_points = torch.matmul(K, cam_points)[:, :3, :]
        P = torch.matmul(K, T)[:, :3, :]

        # print("P:",P, "K:", K)
        cam_points = torch.matmul(P, points)
        # print(cam_points.shape)
        # print('平面下的坐标：', torch.max(cam_points), torch.mean(cam_points))
        # print(cam_points[:, 2, :].shape)
        pix_coords = cam_points[:, :2, :] / (cam_points[:, 2, :].unsqueeze(1) + self.eps)
        pix_coords = pix_coords.view(self.batch_size, 2, self.height, self.width)
        pix_coords = pix_coords.permute(0, 2, 3, 1)
        pix_coords[..., 0] /= self.width - 1
        pix_coords[..., 1] /= self.height - 1
        pix_coords = (pix_coords - 0.5) * 2

        # P_0 = torch.matmul(K, self.T_0)[:, :3, :]
        # cam_points_0 = torch.matmul(P_0, points)
        # cam_points_0 = cam_points_0[:, :2, :] / (cam_points_0[:, 2, :].unsqueeze(1) + self.eps)
        # cam_points_0 = cam_points_0.view(self.batch_size, 2, self.height, self.width)
        # cam_points_0 = cam_points_0.permute(0, 2, 3, 1)
        # cam_points_0[..., 0] /= self.width - 1
        # cam_points_0[..., 1] /= self.height - 1
        # cam_points_0 = (cam_points_0 - 0.5) * 2

        return pix_coords

# class Project3D(nn.Module):
#     """Layer which projects 3D points into a camera with intrinsics K and at position T  将 3D 点投影到具有内在 K 且位置 T 的相机中的图层
#     """
#     def __init__(self, batch_size, height, width, eps=1e-7):
#         super(Project3D, self).__init__()
#
#         self.batch_size = batch_size
#         self.height = height
#         self.width = width
#         self.eps = eps
#
#     def forward(self, points, K, T):
#         # #合起来
#         # if frame_id == 's':
#         #     P = torch.matmul(K, T)[:, :3, :]
#         #     cam_points = torch.matmul(P, points)
#         # #分开
#         # # cam_points = torch.matmul(T, points)
#         # # cam_points = cam_points.permute(0, 2, 1)
#         # # cam_points[:, :, 3] = (cam_points[:, :, 2:3] + dist).squeeze(2)
#         # # cam_points = cam_points.permute(0, 2 ,1)
#         # else:
#         #     cam_points = points
#         #     cam_points = torch.matmul(K, cam_points)[:, :3, :]
#         P = torch.matmul(K, T)[:, :3, :]
#         cam_points = torch.matmul(P, points)
#         # print(cam_points.shape)
#         # print('平面下的坐标：', torch.max(cam_points), torch.mean(cam_points))
#         pix_coords = cam_points[:, :2, :] / (cam_points[:, 2, :].unsqueeze(1) + self.eps)
#         pix_coords = pix_coords.view(self.batch_size, 2, self.height, self.width)
#         pix_coords = pix_coords.permute(0, 2, 3, 1)
#         pix_coords[..., 0] /= self.width - 1
#         pix_coords[..., 1] /= self.height - 1
#         pix_coords = (pix_coords - 0.5) * 2
#         #print('输出Project3D的像素矩阵：',pix_coords.shape)
#
#         # a = torch.zeros(self.batch_size, 3, self.height * self.width + 1)
#         # a[:, :, :self.height * self.width] = x
#         # print('a变换之后',a)
#         # y = a.size(2)
#         # print(y)
#         # i = 0
#         # while i < y-1:
#         #     z = a[:, :, i]  # 保存每一个点的向量
#         #     # norm_z = torch.norm(z[1])#计算向量的方向
#         #     # print(z[1])
#         #     # norm_z = z[1] / norm_z
#         #     i = i + 1
#         # print(z)
#         #
#         return pix_coords

 # class Mo(nn.Module):
#     def __init__(self, batch_size, height, width,frame_ids):
#         super(Mo, self).__init__()
#
#         self.batch_size = batch_size
#         self.height = height
#         self.width = width
#         self.frame_ids = frame_ids
#
#     def forward(self, cam_points):
#         print('123456')
#         z = cam_points
        #input：[batchsize,4,122880]
        # a = torch.zeros(self.batch_size, 4, self.height * self.width + 1)
        # a[:, :, :self.height * self.width] = cam_points
        # # print('a',a)
        # for i in a[:, 0, :]:
        #     for j in a[:, 1, :]:
        #         for k in a[:, 2, :]:
        #             z = [i, j, k]
        # print(z)
        # return z

# class Motion(nn.Module):
#     """Layer which projecting the depth map as the next frame's depth map  将深度图投影为下一帧的深度图
#     """
#     def __init__(self, batch_size, height, width, eps=1e-7):
#         super(Motion, self).__init__()
#
#         self.batch_size = batch_size
#         self.height = height
#         self.width = width
#         self.eps = eps
#         self.ones = nn.Parameter(torch.ones(self.batch_size, 1, self.height * self.width),
#                                  requires_grad=False)
#
#     def forward(self, points, K, T):
#         # print('输入Project3D的像素矩阵：',points.shape)
#         P = torch.matmul(K, T)[:, :3, :]
#
#         cam_points = torch.matmul(P, points)[:, :3, :]
#         # print('2222',cam_points.shape)
#         cam_points = torch.cat([cam_points, self.ones], 1)
#         # vector_0 = cam_points.permute(0, 2, 1)
#
#
#         # print('vector_0:',vector_0.shape)
#
#
#         return cam_points



def upsample(x):
    """Upsample input tensor by a factor of 2 将输入张量上采样2倍
    """
    return F.interpolate(x, scale_factor=2, mode="nearest")#输入张量为x，指定输出为输入的两倍，上采样方法为nearest  


def get_smooth_loss(disp, img):
    """Computes the smoothness loss for a disparity image
    The color image is used for edge-aware smoothness
    计算视差图像的平滑度损失
    彩色图像用于边缘感知平滑度
    """
    grad_disp_x = torch.abs(disp[:, :, :, :-1] - disp[:, :, :, 1:])
    grad_disp_y = torch.abs(disp[:, :, :-1, :] - disp[:, :, 1:, :])

    grad_img_x = torch.mean(torch.abs(img[:, :, :, :-1] - img[:, :, :, 1:]), 1, keepdim=True)
    grad_img_y = torch.mean(torch.abs(img[:, :, :-1, :] - img[:, :, 1:, :]), 1, keepdim=True)

    grad_disp_x *= torch.exp(-grad_img_x)
    grad_disp_y *= torch.exp(-grad_img_y)

    return grad_disp_x.mean() + grad_disp_y.mean()


class SSIM(nn.Module):
    """Layer to compute the SSIM loss between a pair of images
    用于计算一对图像之间的 SSIM 损失
    """
    def __init__(self):
        super(SSIM, self).__init__()
        self.mu_x_pool   = nn.AvgPool2d(3, 1)
        self.mu_y_pool   = nn.AvgPool2d(3, 1)
        self.sig_x_pool  = nn.AvgPool2d(3, 1)
        self.sig_y_pool  = nn.AvgPool2d(3, 1)
        self.sig_xy_pool = nn.AvgPool2d(3, 1)

        self.refl = nn.ReflectionPad2d(1)

        self.C1 = 0.01 ** 2
        self.C2 = 0.03 ** 2

    def forward(self, x, y):
        x = self.refl(x)
        y = self.refl(y)

        mu_x = self.mu_x_pool(x)
        mu_y = self.mu_y_pool(y)

        sigma_x  = self.sig_x_pool(x ** 2) - mu_x ** 2
        sigma_y  = self.sig_y_pool(y ** 2) - mu_y ** 2
        sigma_xy = self.sig_xy_pool(x * y) - mu_x * mu_y

        SSIM_n = (2 * mu_x * mu_y + self.C1) * (2 * sigma_xy + self.C2)
        SSIM_d = (mu_x ** 2 + mu_y ** 2 + self.C1) * (sigma_x + sigma_y + self.C2)

        return torch.clamp((1 - SSIM_n / SSIM_d) / 2, 0, 1)


def compute_depth_errors(gt, pred):
    """Computation of error metrics between predicted and ground truth depths   计算预测深度和地面真实深度之间的误差指标
    """
    thresh = torch.max((gt / pred), (pred / gt))
    a1 = (thresh < 1.25     ).float().mean()
    a2 = (thresh < 1.25 ** 2).float().mean()
    a3 = (thresh < 1.25 ** 3).float().mean()

    rmse = (gt - pred) ** 2
    rmse = torch.sqrt(rmse.mean())

    rmse_log = (torch.log(gt) - torch.log(pred)) ** 2
    rmse_log = torch.sqrt(rmse_log.mean())

    abs_rel = torch.mean(torch.abs(gt - pred) / gt)

    sq_rel = torch.mean((gt - pred) ** 2 / gt)

    return abs_rel, sq_rel, rmse, rmse_log, a1, a2, a3
