
import torch
import torch.nn as nn
import torch.nn.functional as F

from .conv import Conv, DWConv, GhostConv, LightConv, RepConv
from .transformer import TransformerBlock

__all__ = (
    "DFL",
    "HGBlock",
    "HGStem",
    "SPP",
    "SPPF",
    "C1",
    "C2",
    "C3",
    "C2f",
    "C3x",
    "C3TR",
    "C3Ghost",
    "GhostBottleneck",
    "Bottleneck",
    "BottleneckCSP",
    "Proto",
    "RepC3",
    "ResNetLayer",
    "SE", "TSSFE", "SWFE2", "SWFE3"
)


class DFL(nn.Module):
    """
    Integral module of Distribution Focal Loss (DFL).

    Proposed in Generalized Focal Loss https://ieeexplore.ieee.org/document/9792391
    """
    
    def __init__(self, c1=16):
        """Initialize a convolutional layer with a given number of input channels."""
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        x = torch.arange(c1, dtype=torch.float)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))
        self.c1 = c1
    
    def forward(self, x):
        """Applies a transformer layer on input tensor 'x' and returns a tensor."""
        b, c, a = x.shape  # batch, channels, anchors
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)
        # return self.conv(x.view(b, self.c1, 4, a).softmax(1)).view(b, 4, a)


class Proto(nn.Module):
    """YOLOv8 mask Proto module for segmentation models."""
    
    def __init__(self, c1, c_=256, c2=32):
        """
        Initializes the YOLOv8 mask Proto module with specified number of protos and masks.

        Input arguments are ch_in, number of protos, number of masks.
        """
        super().__init__()
        self.cv1 = Conv(c1, c_, k=3)
        self.upsample = nn.ConvTranspose2d(c_, c_, 2, 2, 0, bias=True)  # nn.Upsample(scale_factor=2, mode='nearest')
        self.cv2 = Conv(c_, c_, k=3)
        self.cv3 = Conv(c_, c2)
    
    def forward(self, x):
        """Performs a forward pass through layers using an upsampled input image."""
        return self.cv3(self.cv2(self.upsample(self.cv1(x))))


class HGStem(nn.Module):
    """
    StemBlock of PPHGNetV2 with 5 convolutions and one maxpool2d.

    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/backbones/hgnet_v2.py
    """
    
    def __init__(self, c1, cm, c2):
        """Initialize the SPP layer with input/output channels and specified kernel sizes for max pooling."""
        super().__init__()
        self.stem1 = Conv(c1, cm, 3, 2, act=nn.ReLU())
        self.stem2a = Conv(cm, cm // 2, 2, 1, 0, act=nn.ReLU())
        self.stem2b = Conv(cm // 2, cm, 2, 1, 0, act=nn.ReLU())
        self.stem3 = Conv(cm * 2, cm, 3, 2, act=nn.ReLU())
        self.stem4 = Conv(cm, c2, 1, 1, act=nn.ReLU())
        self.pool = nn.MaxPool2d(kernel_size=2, stride=1, padding=0, ceil_mode=True)
    
    def forward(self, x):
        """Forward pass of a PPHGNetV2 backbone layer."""
        x = self.stem1(x)
        x = F.pad(x, [0, 1, 0, 1])
        x2 = self.stem2a(x)
        x2 = F.pad(x2, [0, 1, 0, 1])
        x2 = self.stem2b(x2)
        x1 = self.pool(x)
        x = torch.cat([x1, x2], dim=1)
        x = self.stem3(x)
        x = self.stem4(x)
        return x


class HGBlock(nn.Module):
    """
    HG_Block of PPHGNetV2 with 2 convolutions and LightConv.

    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/backbones/hgnet_v2.py
    """
    
    def __init__(self, c1, cm, c2, k=3, n=6, lightconv=False, shortcut=False, act=nn.ReLU()):
        """Initializes a CSP Bottleneck with 1 convolution using specified input and output channels."""
        super().__init__()
        block = LightConv if lightconv else Conv
        self.m = nn.ModuleList(block(c1 if i == 0 else cm, cm, k=k, act=act) for i in range(n))
        self.sc = Conv(c1 + n * cm, c2 // 2, 1, 1, act=act)  # squeeze conv
        self.ec = Conv(c2 // 2, c2, 1, 1, act=act)  # excitation conv
        self.add = shortcut and c1 == c2
    
    def forward(self, x):
        """Forward pass of a PPHGNetV2 backbone layer."""
        y = [x]
        y.extend(m(y[-1]) for m in self.m)
        y = self.ec(self.sc(torch.cat(y, 1)))
        return y + x if self.add else y


class SPP(nn.Module):
    """Spatial Pyramid Pooling (SPP) layer https://arxiv.org/abs/1406.4729."""
    
    def __init__(self, c1, c2, k=(5, 9, 13)):
        """Initialize the SPP layer with input/output channels and pooling kernel sizes."""
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * (len(k) + 1), c2, 1, 1)
        self.m = nn.ModuleList([nn.MaxPool2d(kernel_size=x, stride=1, padding=x // 2) for x in k])
    
    def forward(self, x):
        """Forward pass of the SPP layer, performing spatial pyramid pooling."""
        x = self.cv1(x)
        return self.cv2(torch.cat([x] + [m(x) for m in self.m], 1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) layer for YOLOv5 by Glenn Jocher."""
    
    def __init__(self, c1, c2, k=5):
        """
        Initializes the SPPF layer with given input/output channels and kernel size.

        This module is equivalent to SPP(k=(5, 9, 13)).
        """
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
    
    def forward(self, x):
        """Forward pass through Ghost Convolution block."""
        x = self.cv1(x)
        y1 = self.m(x)
        y2 = self.m(y1)
        return self.cv2(torch.cat((x, y1, y2, self.m(y2)), 1))


class C1(nn.Module):
    """CSP Bottleneck with 1 convolution."""
    
    def __init__(self, c1, c2, n=1):
        """Initializes the CSP Bottleneck with configurations for 1 convolution with arguments ch_in, ch_out, number."""
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1)
        self.m = nn.Sequential(*(Conv(c2, c2, 3) for _ in range(n)))
    
    def forward(self, x):
        """Applies cross-convolutions to input in the C3 module."""
        y = self.cv1(x)
        return self.m(y) + y


class C2(nn.Module):
    """CSP Bottleneck with 2 convolutions."""
    
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initializes the CSP Bottleneck with 2 convolutions module with arguments ch_in, ch_out, number, shortcut,
        groups, expansion.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c2, 1)  # optional act=FReLU(c2)
        # self.attention = ChannelAttention(2 * self.c)  # or SpatialAttention()
        self.m = nn.Sequential(*(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n)))
    
    def forward(self, x):
        """Forward pass through the CSP bottleneck with 2 convolutions."""
        a, b = self.cv1(x).chunk(2, 1)
        return self.cv2(torch.cat((self.m(a), b), 1))


class C2f(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""
    
    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initialize CSP bottleneck layer with two convolutions with arguments ch_in, ch_out, number, shortcut, groups,
        expansion.
        """
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))
    
    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))
    
    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C3(nn.Module):
    """CSP Bottleneck with 3 convolutions."""
    
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize the CSP Bottleneck with given channels, number, shortcut, groups, and expansion values."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=((1, 1), (3, 3)), e=1.0) for _ in range(n)))
    
    def forward(self, x):
        """Forward pass through the CSP bottleneck with 2 convolutions."""
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class C3x(C3):
    """C3 module with cross-convolutions."""
    
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize C3TR instance and set default parameters."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.c_ = int(c2 * e)
        self.m = nn.Sequential(*(Bottleneck(self.c_, self.c_, shortcut, g, k=((1, 3), (3, 1)), e=1) for _ in range(n)))


class RepC3(nn.Module):
    """Rep C3."""
    
    def __init__(self, c1, c2, n=3, e=1.0):
        """Initialize CSP Bottleneck with a single convolution using input channels, output channels, and number."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c2, 1, 1)
        self.cv2 = Conv(c1, c2, 1, 1)
        self.m = nn.Sequential(*[RepConv(c_, c_) for _ in range(n)])
        self.cv3 = Conv(c_, c2, 1, 1) if c_ != c2 else nn.Identity()
    
    def forward(self, x):
        """Forward pass of RT-DETR neck layer."""
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))


class C3TR(C3):
    """C3 module with TransformerBlock()."""
    
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize C3Ghost module with GhostBottleneck()."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = TransformerBlock(c_, c_, 4, n)


class C3Ghost(C3):
    """C3 module with GhostBottleneck()."""
    
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize 'SPP' module with various pooling sizes for spatial pyramid pooling."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        self.m = nn.Sequential(*(GhostBottleneck(c_, c_) for _ in range(n)))


class GhostBottleneck(nn.Module):
    """Ghost Bottleneck https://github.com/huawei-noah/ghostnet."""
    
    def __init__(self, c1, c2, k=3, s=1):
        """Initializes GhostBottleneck module with arguments ch_in, ch_out, kernel, stride."""
        super().__init__()
        c_ = c2 // 2
        self.conv = nn.Sequential(
            GhostConv(c1, c_, 1, 1),  # pw
            DWConv(c_, c_, k, s, act=False) if s == 2 else nn.Identity(),  # dw
            GhostConv(c_, c2, 1, 1, act=False),  # pw-linear
        )
        self.shortcut = (
            nn.Sequential(DWConv(c1, c1, k, s, act=False), Conv(c1, c2, 1, 1, act=False)) if s == 2 else nn.Identity()
        )
    
    def forward(self, x):
        """Applies skip connection and concatenation to input tensor."""
        return self.conv(x) + self.shortcut(x)


class Bottleneck(nn.Module):
    """Standard bottleneck."""
    
    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a bottleneck module with given input/output channels, shortcut option, group, kernels, and
        expansion.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2
    
    def forward(self, x):
        """'forward()' applies the YOLO FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class BottleneckCSP(nn.Module):
    """CSP Bottleneck https://github.com/WongKinYiu/CrossStagePartialNetworks."""
    
    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initializes the CSP Bottleneck given arguments for ch_in, ch_out, number, shortcut, groups, expansion."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = nn.Conv2d(c1, c_, 1, 1, bias=False)
        self.cv3 = nn.Conv2d(c_, c_, 1, 1, bias=False)
        self.cv4 = Conv(2 * c_, c2, 1, 1)
        self.bn = nn.BatchNorm2d(2 * c_)  # applied to cat(cv2, cv3)
        self.act = nn.SiLU()
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))
    
    def forward(self, x):
        """Applies a CSP bottleneck with 3 convolutions."""
        y1 = self.cv3(self.m(self.cv1(x)))
        y2 = self.cv2(x)
        return self.cv4(self.act(self.bn(torch.cat((y1, y2), 1))))


class ResNetBlock(nn.Module):
    """ResNet block with standard convolution layers."""
    
    def __init__(self, c1, c2, s=1, e=4):
        """Initialize convolution with given parameters."""
        super().__init__()
        c3 = e * c2
        self.cv1 = Conv(c1, c2, k=1, s=1, act=True)
        self.cv2 = Conv(c2, c2, k=3, s=s, p=1, act=True)
        self.cv3 = Conv(c2, c3, k=1, act=False)
        self.shortcut = nn.Sequential(Conv(c1, c3, k=1, s=s, act=False)) if s != 1 or c1 != c3 else nn.Identity()
    
    def forward(self, x):
        """Forward pass through the ResNet block."""
        return F.relu(self.cv3(self.cv2(self.cv1(x))) + self.shortcut(x))


class ResNetLayer(nn.Module):
    """ResNet layer with multiple ResNet blocks."""
    
    def __init__(self, c1, c2, s=1, is_first=False, n=1, e=4):
        """Initializes the ResNetLayer given arguments."""
        super().__init__()
        self.is_first = is_first
        
        if self.is_first:
            self.layer = nn.Sequential(
                Conv(c1, c2, k=7, s=2, p=3, act=True), nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            )
        else:
            blocks = [ResNetBlock(c1, c2, s, e=e)]
            blocks.extend([ResNetBlock(e * c2, c2, 1, e=e) for _ in range(n - 1)])
            self.layer = nn.Sequential(*blocks)
    
    def forward(self, x):
        """Forward pass through the ResNet layer."""
        return self.layer(x)


def get_freq_indices(method):
    assert method in [
        "top1",
        "top2",
        "top4",
        "top8",
        "top16",
        "top32",
        "bot1",
        "bot2",
        "bot4",
        "bot8",
        "bot16",
        "bot32",
        "low1",
        "low2",
        "low4",
        "low8",
        "low16",
        "low32",
    ]
    num_freq = int(method[3:])
    if "top" in method:
        all_top_indices_x = [
            0,
            0,
            6,
            0,
            0,
            1,
            1,
            4,
            5,
            1,
            3,
            0,
            0,
            0,
            3,
            2,
            4,
            6,
            3,
            5,
            5,
            2,
            6,
            5,
            5,
            3,
            3,
            4,
            2,
            2,
            6,
            1,
        ]
        all_top_indices_y = [
            0,
            1,
            0,
            5,
            2,
            0,
            2,
            0,
            0,
            6,
            0,
            4,
            6,
            3,
            5,
            2,
            6,
            3,
            3,
            3,
            5,
            1,
            1,
            2,
            4,
            2,
            1,
            1,
            3,
            0,
            5,
            3,
        ]
        mapper_x = all_top_indices_x[:num_freq]
        mapper_y = all_top_indices_y[:num_freq]
    elif "low" in method:
        all_low_indices_x = [
            0,
            0,
            1,
            1,
            0,
            2,
            2,
            1,
            2,
            0,
            3,
            4,
            0,
            1,
            3,
            0,
            1,
            2,
            3,
            4,
            5,
            0,
            1,
            2,
            3,
            4,
            5,
            6,
            1,
            2,
            3,
            4,
        ]
        all_low_indices_y = [
            0,
            1,
            0,
            1,
            2,
            0,
            1,
            2,
            2,
            3,
            0,
            0,
            4,
            3,
            1,
            5,
            4,
            3,
            2,
            1,
            0,
            6,
            5,
            4,
            3,
            2,
            1,
            0,
            6,
            5,
            4,
            3,
        ]
        mapper_x = all_low_indices_x[:num_freq]
        mapper_y = all_low_indices_y[:num_freq]
    elif "bot" in method:
        all_bot_indices_x = [
            6,
            1,
            3,
            3,
            2,
            4,
            1,
            2,
            4,
            4,
            5,
            1,
            4,
            6,
            2,
            5,
            6,
            1,
            6,
            2,
            2,
            4,
            3,
            3,
            5,
            5,
            6,
            2,
            5,
            5,
            3,
            6,
        ]
        all_bot_indices_y = [
            6,
            4,
            4,
            6,
            6,
            3,
            1,
            4,
            4,
            5,
            6,
            5,
            2,
            2,
            5,
            1,
            4,
            3,
            5,
            0,
            3,
            1,
            1,
            2,
            4,
            2,
            1,
            1,
            5,
            3,
            3,
            3,
        ]
        mapper_x = all_bot_indices_x[:num_freq]
        mapper_y = all_bot_indices_y[:num_freq]
    else:
        raise NotImplementedError
    return mapper_x, mapper_y

class FrequencyDynamicConv(nn.Module):
    def __init__(self, channels, num_convs=4):
        super(FrequencyDynamicConv, self).__init__()
        self.num_convs = num_convs
        
        self.convs = nn.ModuleList([
            nn.Conv1d(channels, channels, kernel_size=1) for _ in range(num_convs)
        ])
        
        self.weight_generator = nn.Sequential(
            nn.Conv1d(channels, num_convs, kernel_size=1),
            nn.Softmax(dim=1)
        )
    
    def forward(self, x):
        
        batch_size, channels, num_freq = x.shape
        
        weights = self.weight_generator(x)  # [batch, num_convs, num_freq]
        
        out = 0
        for i, conv in enumerate(self.convs):
            conv_out = conv(x)  # [batch, channels, num_freq]
            weight = weights[:, i, :].unsqueeze(1)  # [batch, 1, num_freq]
            out += conv_out * weight
        
        return F.gelu(out)


class TSSFE(nn.Module):
    def __init__(self, channel, dct_h, dct_w,
                 reduction=16, freq_sel_method="top16", num_dyn_convs=4):
        super().__init__()
        self.dct_h = dct_h
        self.dct_w = dct_w
        
        mapper_x, mapper_y = get_freq_indices(freq_sel_method)
        mapper_x = [u * (dct_h // 7) for u in mapper_x]
        mapper_y = [v * (dct_w // 7) for v in mapper_y]
        self.dct_layer = MultiSpectralDCTLayer(dct_h, dct_w, mapper_x, mapper_y, channel)
        
        self.dwconv3 = nn.Conv2d(channel, channel,
                                 kernel_size=3, padding=1,
                                 groups=channel, bias=False)
        self.dwconv5 = nn.Conv2d(channel, channel,
                                 kernel_size=5, padding=2,
                                 groups=channel, bias=False)
        
        self.freq_dyn_conv = FrequencyDynamicConv(channel, num_convs=num_dyn_convs)
        
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid(),
        )
    
    def forward(self, x):
        identity = x
        n, c, h, w = x.shape
        
        x_pooled = x
        if (h, w) != (self.dct_h, self.dct_w):
            x_pooled = F.adaptive_avg_pool2d(x, (self.dct_h, self.dct_w))
        
        y_dct = self.dct_layer(x_pooled)  # [n, c]
        
        f3 = self.dwconv3(x_pooled)  # [n, c, dct_h, dct_w]
        f5 = self.dwconv5(x_pooled)  # [n, c, dct_h, dct_w]
        f_sp = f3 + f5  # fuse

        y_sp = F.adaptive_avg_pool2d(f_sp, 1).view(n, c)  # [n, c]

        y = y_dct + y_sp  # [n, c]

        y = y.unsqueeze(-1)  # [n, c, 1]
        y = self.freq_dyn_conv(y)  # [n, c, 1]
        y = y.squeeze(-1)  # [n, c]
        
        y = self.fc(y).view(n, c, 1, 1)  # [n, c, 1, 1]
        
        out = identity + x * y.expand_as(x)
        return out



class MultiSpectralDCTLayer(nn.Module):
    
    def __init__(self, height, width, mapper_x, mapper_y, channel):
        super(MultiSpectralDCTLayer, self).__init__()
        
        assert len(mapper_x) == len(mapper_y)
        assert channel % len(mapper_x) == 0
        
        self.num_freq = len(mapper_x)

        self.register_buffer(
            "weight", self.get_dct_filter(height, width, mapper_x, mapper_y, channel)
        )
    
    def forward(self, x):
        assert len(x.shape) == 4, "x must been 4 dimensions, but got " + str(
            len(x.shape)
        )
        # n, c, h, w = x.shape
        
        x = x * self.weight
        
        result = torch.sum(x, dim=[2, 3])
        return result
    
    def build_filter(self, pos, freq, POS):
        result = math.cos(math.pi * freq * (pos + 0.5) / POS) / math.sqrt(POS)
        if freq == 0:
            return result
        else:
            return result * math.sqrt(2)
    
    def get_dct_filter(self, tile_size_x, tile_size_y, mapper_x, mapper_y, channel):
        dct_filter = torch.zeros(channel, tile_size_x, tile_size_y)
        
        c_part = channel // len(mapper_x)
        
        for i, (u_x, v_y) in enumerate(zip(mapper_x, mapper_y)):
            for t_x in range(tile_size_x):
                for t_y in range(tile_size_y):
                    dct_filter[i * c_part: (i + 1) * c_part, t_x, t_y] = (
                            self.build_filter(t_x, u_x, tile_size_x)
                            * self.build_filter(t_y, v_y, tile_size_y)
                    )
        
        return dct_filter





class DirectionalAttention(nn.Module):
    def __init__(self, in_channels, reduction=4):
        super().__init__()
        inter_channels = in_channels // reduction
        self.dir_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(in_channels, in_channels,
                          kernel_size=(1, 3), padding=(0, 1),
                          groups=in_channels, bias=False),
                nn.Conv2d(in_channels, inter_channels, 1, bias=False)
            ),
            nn.Sequential(
                nn.Conv2d(in_channels, in_channels,
                          kernel_size=(3, 1), padding=(1, 0),
                          groups=in_channels, bias=False),
                nn.Conv2d(in_channels, inter_channels, 1, bias=False)
            ),
            nn.Sequential(
                nn.Conv2d(in_channels, in_channels,
                          kernel_size=3, padding=2, dilation=2,
                          groups=in_channels, bias=False),
                nn.Conv2d(in_channels, inter_channels, 1, bias=False)
            ),
            nn.Sequential(
                nn.Conv2d(in_channels, in_channels,
                          kernel_size=3, padding=2, dilation=2,
                          groups=in_channels, bias=False),
                nn.Conv2d(in_channels, inter_channels, 1, bias=False)
            )
        ])
        self.fuse = nn.Conv2d(inter_channels * 4, in_channels, 1, bias=False)
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, x):
        feats = [conv(x) for conv in self.dir_convs]
        f_cat = torch.cat(feats, dim=1)
        f_dir = self.fuse(f_cat)
        a_dir = f_dir.mean(dim=[2, 3], keepdim=True)
        return self.sigmoid(a_dir)


# ---------- 修正后的 SE ----------
class SE(nn.Module):
    def __init__(self, channel, reduction=16):

        super().__init__()
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, channel // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channel // reduction, channel, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avgpool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)

class Channel_Mod(nn.Module):
    def __init__(self, dim=512, kernel_size=3, se_reduction=16, dw_groups=None):
        super().__init__()
        if dw_groups is None:
            dw_groups = dim

        self.k_conv = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dw_groups, bias=False),
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )

        self.q_conv = nn.Sequential(
            nn.Conv2d(dim, dim, 5, padding=2, groups=dw_groups, bias=False),
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
            nn.ReLU(inplace=True),
        )

        self.value_embed = nn.Sequential(
            nn.Conv2d(dim, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
        )
        
        # Attention embedding
        factor = 4
        self.attention_embed = nn.Sequential(
            nn.Conv2d(2 * dim, 2 * dim // factor, 1, bias=False),
            nn.BatchNorm2d(2 * dim // factor),
            nn.ReLU(inplace=True),
            nn.Conv2d(2 * dim // factor,
                      kernel_size * kernel_size * dim, 1),
        )
        
        self.se = SE(channel=dim, reduction=se_reduction)
        
        self.fuse_conv = nn.Conv2d(2 * dim, dim, 1, bias=False)
        
        self.dim = dim
        self.kernel_size = kernel_size
    
    def forward(self, x):
        bs, c, h, w = x.shape
        k_feat = self.k_conv(x)  # [B,C,H,W]
        q_feat = self.q_conv(x)  # [B,C,H,W]
        
        cat_kq = torch.cat([k_feat, q_feat], dim=1)  # [B,2C,H,W]
        att = self.attention_embed(cat_kq)  # [B,C*k*k,H,W]
        att = att.view(bs, c, self.kernel_size * self.kernel_size, h, w)
        att = att.mean(2)  # [B,C,H,W]
        
        # 用 SE 生成通道注意力图
        weight = self.se(att)  # [B,C,H,W]
        v_feat = self.value_embed(x)  # [B,C,H,W]
        weighted_v = weight * v_feat  # [B,C,H,W]
        
        fuse = self.fuse_conv(torch.cat([k_feat, q_feat], dim=1))  # [B,C,H,W]
        return fuse + weighted_v


class GateFusedDirectionalChannel(nn.Module):
    def __init__(self, in_channels, reduction=16, dw_groups=None):
        super().__init__()
        self.directional = DirectionalAttention(in_channels, reduction=reduction)
        self.channel = Channel_Mod(
            dim=in_channels,
            kernel_size=3,
            se_reduction=reduction,
            dw_groups=dw_groups or in_channels
        )
        self.gate = nn.Sequential(
            nn.Conv2d(in_channels * 2, in_channels, 1, bias=False),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        A_dir = self.directional(x)  # [B,C,1,1]
        A_se_map = self.channel(x)  # [B,C,H,W]
        A_se = A_se_map.mean(dim=[2, 3], keepdim=True)  # [B,C,1,1]
        
        A_cat = torch.cat([A_dir, A_se], dim=1)  # [B,2C,1,1]
        G = self.gate(A_cat)  # [B,C,1,1]
        
        A_se_g = A_se * G
        A_dir_g = A_dir * (1 - G)
        return x * A_se_g * A_dir_g + x


class Upsample(nn.Module):
    
    def __init__(self, c1, c2, scale_factor=2):
        super().__init__()

        if scale_factor == 2:
            self.cv1 = nn.ConvTranspose2d(c1, c2, 2, 2, 0, bias=True)
        elif scale_factor == 4:
            self.cv1 = nn.ConvTranspose2d(c1, c2, 4, 4, 0, bias=True)
    
    def forward(self, x):
        return self.cv1(x)

class SWFE2(nn.Module):
    def __init__(self, c1, level=0):
        super().__init__()
        self.level = level
        self.num_levels = 2
        self.dims = c1
        self.inter_dim = self.dims[self.level]
        compress_c = 8

        self.resizing_layers = nn.ModuleList()
        for i in range(self.num_levels):
            if i == self.level:
                self.resizing_layers.append(nn.Identity())
            elif i < self.level:
                stride = 2 ** (self.level - i)
                self.resizing_layers.append(Conv(self.dims[i], self.inter_dim, kernel_size=stride, stride=stride, padding=0))
            else:
                scale_factor = 2 ** (i - self.level)
                self.resizing_layers.append(Upsample(self.dims[i], self.inter_dim, scale_factor=scale_factor))

        self.weight_convs = nn.ModuleList([Conv(self.inter_dim, compress_c, 1, 1) for _ in range(self.num_levels)])
        self.weight_mixer = nn.Conv2d(compress_c * self.num_levels, self.num_levels, kernel_size=1, stride=1, padding=0)

        self.final_conv = Conv(self.inter_dim, self.inter_dim, 3, 1)

    def forward(self, x):
        resized_features = [layer(feat) for layer, feat in zip(self.resizing_layers, x)]

        weight_vectors = [conv(feat) for conv, feat in zip(self.weight_convs, resized_features)]
        mixed_weights = torch.cat(weight_vectors, 1)
        attention_weights = F.softmax(self.weight_mixer(mixed_weights), dim=1)

        fused_feature = resized_features[0] * attention_weights[:, 0:1] + \
                        resized_features[1] * attention_weights[:, 1:2]
        
        return self.final_conv(fused_feature)


class SWFE3(nn.Module):
    def __init__(self, c1, level=0):
        super().__init__()
        self.level = level
        self.num_levels = 3
        self.dims = c1
        self.inter_dim = self.dims[self.level]
        compress_c = 8

        self.resizing_layers = nn.ModuleList()
        for i in range(self.num_levels):
            if i == self.level:
                self.resizing_layers.append(nn.Identity())
            elif i < self.level:
                stride = 2 ** (self.level - i)
                self.resizing_layers.append(Conv(self.dims[i], self.inter_dim, kernel_size=stride, stride=stride, padding=0))
            else:
                scale_factor = 2 ** (i - self.level)
                self.resizing_layers.append(Upsample(self.dims[i], self.inter_dim, scale_factor=scale_factor))

        self.weight_convs = nn.ModuleList([Conv(self.inter_dim, compress_c, 1, 1) for _ in range(self.num_levels)])
        self.weight_mixer = nn.Conv2d(compress_c * self.num_levels, self.num_levels, kernel_size=1, stride=1, padding=0)

        self.final_conv = Conv(self.inter_dim, self.inter_dim, 3, 1)

    def forward(self, x):
        resized_features = [layer(feat) for layer, feat in zip(self.resizing_layers, x)]

        weight_vectors = [conv(feat) for conv, feat in zip(self.weight_convs, resized_features)]
        mixed_weights = torch.cat(weight_vectors, 1)
        attention_weights = F.softmax(self.weight_mixer(mixed_weights), dim=1)

        fused_feature = resized_features[0] * attention_weights[:, 0:1] + \
                        resized_features[1] * attention_weights[:, 1:2] + \
                        resized_features[2] * attention_weights[:, 2:]
        
        return self.final_conv(fused_feature)