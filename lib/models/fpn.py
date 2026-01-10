import torch
import torch.nn as nn
import torch.nn.functional as F

# ===========================================================
# === CBAM 模块（新增）                                   ===
# ===========================================================
class ChannelAttention(nn.Module):
    """通道注意力模块"""
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.fc = nn.Sequential(
            nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False),
            nn.ReLU(),
            nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc(self.avg_pool(x))
        max_out = self.fc(self.max_pool(x))
        out = avg_out + max_out
        return self.sigmoid(out)


class SpatialAttention(nn.Module):
    """空间注意力模块"""
    def __init__(self, kernel_size=7):
        super(SpatialAttention, self).__init__()
        self.conv1 = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1(x)
        return self.sigmoid(x)


class CBAM(nn.Module):
    """CBAM: Convolutional Block Attention Module"""
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super(CBAM, self).__init__()
        self.ca = ChannelAttention(in_planes, ratio)
        self.sa = SpatialAttention(kernel_size)

    def forward(self, x):
        out = x * self.ca(x)
        out = out * self.sa(out)
        return out


# ===========================================================
# === Self-Attention 模块（新增）                         ===
# ===========================================================
class SelfAttention(nn.Module):
    """
    Self-Attention module (轻量实现)。
    用于 BottleneckSA 内部，在 Conv3x3 输出的中间通道上做注意力增强。
    """
    def __init__(self, in_dim):
        super(SelfAttention, self).__init__()
        # 通道压缩到 1/8 计算注意力
        self.query_conv = nn.Conv2d(in_dim, in_dim // 8, kernel_size=1)
        self.key_conv = nn.Conv2d(in_dim, in_dim // 8, kernel_size=1)
        self.value_conv = nn.Conv2d(in_dim, in_dim, kernel_size=1)
        self.softmax = nn.Softmax(dim=-1)
        # 可学习尺度参数
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, C, H, W = x.size()
        # (B, Cq, H*W)
        proj_query = self.query_conv(x).view(B, -1, H * W).permute(0, 2, 1)
        proj_key = self.key_conv(x).view(B, -1, H * W)  # (B, Cq, H*W)
        energy = torch.bmm(proj_query, proj_key)  # (B, H*W, H*W)
        attention = self.softmax(energy)
        proj_value = self.value_conv(x).view(B, -1, H * W)  # (B, Cv, H*W)
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))  # (B, Cv, H*W)
        out = out.view(B, C, H, W)
        out = self.gamma * out + x
        return out


# ===========================================================
# === Bottleneck with Self-Attention（新增）               ===
# ===========================================================
class BottleneckSA(nn.Module):
    """
    Bottleneck block that injects Self-Attention between conv2 (3x3) and conv3 (1x1).
    Signature matches original BlockIR style: (inplanes, planes, stride, dim_match)
    注意：为了与原代码输出通道一致，这里不使用 4x expansion；conv3 输出 channels == planes。
    """
    def __init__(self, inplanes, planes, stride, dim_match):
        super(BottleneckSA, self).__init__()
        # 使用 Bottleneck-like 三层（1x1降维 -> 3x3 -> 1x1升维），但保持输出 channels == planes
        mid_channels = planes  # 这里为了与原接口保持一致，使用 mid==planes（与原 BlockIR 行为对齐）
        # 1x1 (降/匹配) —— 为简洁保留为 inplanes -> planes (类似原结构)
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, stride=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        # 3x3
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        # === 新增自注意力模块 ===
        self.attn = SelfAttention(planes)
        # 1x1 (升维 / 输出)
        self.conv3 = nn.Conv2d(planes, planes, kernel_size=1, stride=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

        if dim_match:
            self.downsample = None
        else:
            # 下采样将输入映射到输出通道数 planes，同时应用 stride
            self.downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        # === 新增自注意力模块 ===
        out = self.attn(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)
        return out


# ===========================================================
# === 原始 BlockIR（保留）                               ===
# ===========================================================
class BlockIR(nn.Module):
    def __init__(self, inplanes, planes, stride, dim_match):
        super(BlockIR, self).__init__()
        self.bn1 = nn.BatchNorm2d(inplanes)
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.prelu1 = nn.PReLU(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes)

        if dim_match:
            self.downsample = None
        else:
            self.downsample = nn.Sequential(
                nn.Conv2d(inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x):
        residual = x

        out = self.bn1(x)
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.prelu1(out)
        out = self.conv2(out)
        out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual

        return out


# ===========================================================
# === PyramidFeatures (FPN)（保留）                      ===
# ===========================================================
class PyramidFeatures(nn.Module):
    def __init__(self, C3_size, C4_size, C5_size, feature_size=256):
        super(PyramidFeatures, self).__init__()

        # upsample C5 to get P5 from the FPN paper
        self.P5_1 = nn.Conv2d(C5_size, feature_size, kernel_size=1, stride=1, padding=0)
        self.P5_upsampled = nn.Upsample(scale_factor=2, mode='nearest')
        self.P5_2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, stride=1, padding=1)

        # add P5 elementwise to C4
        self.P4_1 = nn.Conv2d(C4_size, feature_size, kernel_size=1, stride=1, padding=0)
        self.P4_upsampled = nn.Upsample(scale_factor=2, mode='nearest')
        self.P4_2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, stride=1, padding=1)

        # add P4 elementwise to C3
        self.P3_1 = nn.Conv2d(C3_size, feature_size, kernel_size=1, stride=1, padding=0)
        self.P3_2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, stride=1, padding=1)

        # "P6 is obtained via a 3x3 stride-2 conv on C5"
        self.P6 = nn.Conv2d(C5_size, feature_size, kernel_size=3, stride=2, padding=1)

        # "P7 is computed by applying ReLU followed by a 3x3 stride-2 conv on P6"
        self.P7_1 = nn.ReLU()
        self.P7_2 = nn.Conv2d(feature_size, feature_size, kernel_size=3, stride=2, padding=1)

    def forward(self, inputs):
        C3, C4, C5 = inputs

        P5_x = self.P5_1(C5)
        P5_upsampled_x = self.P5_upsampled(P5_x)
        P5_x = self.P5_2(P5_x)

        P4_x = self.P4_1(C4)
        P4_x = P5_upsampled_x + P4_x
        P4_upsampled_x = self.P4_upsampled(P4_x)
        P4_x = self.P4_2(P4_x)

        P3_x = self.P3_1(C3)
        P3_x = P3_x + P4_upsampled_x
        P3_x = self.P3_2(P3_x)

        P6_x = self.P6(C5)

        P7_x = self.P7_1(P6_x)
        P7_x = self.P7_2(P7_x)

        return [P3_x, P4_x, P5_x, P6_x, P7_x]


# ===========================================================
# === LResNet_Occ_FC（原始FC版本，保留）                ===
# ===========================================================
class LResNet_Occ_FC(nn.Module):
    """原始的FC版本Occ模型"""
    def __init__(self, block, layers, filter_list, is_gray=False):
        self.inplanes = 64
        super(LResNet_Occ_FC, self).__init__()
        # input is (mini-batch,3 or 1,112,96)
        # use (conv3x3, stride=1, padding=1) instead of (conv7x7, stride=2, padding=3)
        if is_gray:
            self.conv1 = nn.Conv2d(1, filter_list[0], kernel_size=3, stride=1, padding=1, bias=False)  # gray
        else:
            self.conv1 = nn.Conv2d(3, filter_list[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(filter_list[0])
        self.prelu1 = nn.PReLU(filter_list[0])
        self.layer1 = self._make_layer(block, filter_list[0], filter_list[1], layers[0], stride=2)
        self.layer2 = self._make_layer(block, filter_list[1], filter_list[2], layers[1], stride=2)
        self.layer3 = self._make_layer(block, filter_list[2], filter_list[3], layers[2], stride=2)
        self.layer4 = self._make_layer(block, filter_list[3], filter_list[4], layers[3], stride=2)
        # --Begin--Triplet branch 
        self.mask = nn.Sequential(
            nn.BatchNorm1d(64 * 7 * 6),
            nn.Linear(64 * 7 * 6, 512),
            nn.BatchNorm1d(512),  # fix gamma ???
            nn.Sigmoid(),
        ) 
        self.fpn = PyramidFeatures(filter_list[2], filter_list[3], filter_list[4])

        self.reduces = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.PReLU(256),
            nn.BatchNorm2d(256),
            nn.Conv2d(256, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.PReLU(64),
            nn.BatchNorm2d(64)
        )

        self.regress = nn.Sequential(
            nn.BatchNorm1d(512),
            nn.Dropout(p=0.5),  # No drop for triplet dic
            nn.Linear(512, filter_list[5], bias=False),
            nn.BatchNorm1d(filter_list[5]),
        )
        # --End--Triplet branch
        self.fc = nn.Sequential(
            nn.BatchNorm1d(filter_list[4] * 7 * 6),
            nn.Dropout(p=0.5),  # No drop for triplet dic
            nn.Linear(filter_list[4] * 7 * 6, 512),
            nn.BatchNorm1d(512),  # fix gamma ???
        )

        # Weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight,1)
                nn.init.constant_(m.bias,0)

    def _make_layer(self, block, inplanes, planes, blocks, stride):
        layers = []
        layers.append(block(inplanes, planes, stride, False))
        for i in range(1, blocks):
            layers.append(block(planes, planes, stride=1, dim_match=True))

        return nn.Sequential(*layers)

    def forward(self, x, mask=None):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.prelu1(x)
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        fmap = self.layer4(x3)

        # generate mask
        if not isinstance(mask, torch.Tensor):
            features = self.fpn([x2, x3, fmap])
            fmap_reduce = self.reduces(features[0])
            mask = self.mask(fmap_reduce.view(fmap_reduce.size(0), -1))

        # regress
        vec = self.regress(mask)

        fc = self.fc(fmap.view(fmap.size(0), -1))

        fc_mask = fc * mask

        return fc_mask, mask, vec, fc 

    def save(self, file_path):
        with open(file_path, 'wb') as f:
            torch.save(self.state_dict(), f)


# ===========================================================
# === LResNet_Occ_2D（原始2D版本，保留）                ===
# ===========================================================
class LResNet_Occ_2D(nn.Module):
    """原始的2D版本Occ模型"""
    def __init__(self, block, layers, filter_list, is_gray=False):
        self.inplanes = 64
        self.filter_list = filter_list
        super(LResNet_Occ_2D, self).__init__()
        # input is (mini-batch,3 or 1,112,96)
        # use (conv3x3, stride=1, padding=1) instead of (conv7x7, stride=2, padding=3)
        if is_gray:
            self.conv1 = nn.Conv2d(1, filter_list[0], kernel_size=3, stride=1, padding=1, bias=False)  # gray
        else:
            self.conv1 = nn.Conv2d(3, filter_list[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(filter_list[0])
        self.prelu1 = nn.PReLU(filter_list[0])
        self.layer1 = self._make_layer(block, filter_list[0], filter_list[1], layers[0], stride=2)
        self.layer2 = self._make_layer(block, filter_list[1], filter_list[2], layers[1], stride=2)
        self.layer3 = self._make_layer(block, filter_list[2], filter_list[3], layers[2], stride=2)
        self.layer4 = self._make_layer(block, filter_list[3], filter_list[4], layers[3], stride=2)
        # --Begin--Triplet branch 
        self.mask = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.PReLU(256),
            nn.BatchNorm2d(256),
            nn.Conv2d(256, filter_list[4], kernel_size=3, stride=2, padding=1, bias=False),
            nn.PReLU(filter_list[4]),
            nn.BatchNorm2d(filter_list[4]),
            nn.Conv2d(filter_list[4], 1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Sigmoid(),
        ) 
        self.fpn = PyramidFeatures(filter_list[2], filter_list[3], filter_list[4])

        self.regress = nn.Sequential(
            nn.BatchNorm1d(filter_list[4]*7*6),
            nn.Dropout(p=0.5),  # No drop for triplet dic
            nn.Linear(filter_list[4]*7*6, filter_list[5], bias=False),
            nn.BatchNorm1d(filter_list[5]),
        )
        # --End--Triplet branch
        self.fc = nn.Sequential(
            nn.BatchNorm1d(filter_list[4] * 7 * 6),
            nn.Dropout(p=0.5),  # No drop for triplet dic
            nn.Linear(filter_list[4] * 7 * 6, 512),
            nn.BatchNorm1d(512),  # fix gamma ???
        )

        # Weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight,1)
                nn.init.constant_(m.bias,0)

    def _make_layer(self, block, inplanes, planes, blocks, stride):
        layers = []
        layers.append(block(inplanes, planes, stride, False))
        for i in range(1, blocks):
            layers.append(block(planes, planes, stride=1, dim_match=True))

        return nn.Sequential(*layers)

    def forward(self, x, mask=None):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.prelu1(x)
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        fmap = self.layer4(x3)

        # generate mask
        if not isinstance(mask, torch.Tensor):
            features = self.fpn([x2, x3, fmap])
            mask = self.mask(features[0])
            mask = mask.repeat(1, self.filter_list[4], 1, 1)

        # regress
        vec = self.regress(mask.view(mask.size(0), -1))

        fmap_mask = fmap * mask

        fc_mask = self.fc(fmap_mask.view(fmap_mask.size(0), -1))

        fc = self.fc(fmap.view(fmap.size(0), -1))

        return fc_mask, mask, vec, fc 

    def save(self, file_path):
        with open(file_path, 'wb') as f:
            torch.save(self.state_dict(), f)


# ===========================================================
# === LResNet_Occ（原始Occ模型，保留）                  ===
# ===========================================================
class LResNet_Occ(nn.Module):
    """原始的Occ模型，不使用自注意力和CBAM"""
    def __init__(self, block, layers, filter_list, is_gray=False):
        self.inplanes = 64
        super(LResNet_Occ, self).__init__()
        # input is (mini-batch,3 or 1,112,96)
        # use (conv3x3, stride=1, padding=1) instead of (conv7x7, stride=2, padding=3)
        if is_gray:
            self.conv1 = nn.Conv2d(1, filter_list[0], kernel_size=3, stride=1, padding=1, bias=False)  # gray
        else:
            self.conv1 = nn.Conv2d(3, filter_list[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(filter_list[0])
        self.prelu1 = nn.PReLU(filter_list[0])
        self.layer1 = self._make_layer(block, filter_list[0], filter_list[1], layers[0], stride=2)
        self.layer2 = self._make_layer(block, filter_list[1], filter_list[2], layers[1], stride=2)
        self.layer3 = self._make_layer(block, filter_list[2], filter_list[3], layers[2], stride=2)
        self.layer4 = self._make_layer(block, filter_list[3], filter_list[4], layers[3], stride=2)
        # --Begin--Triplet branch 
        self.mask = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.PReLU(256),
            nn.BatchNorm2d(256),
            nn.Conv2d(256, filter_list[4], kernel_size=3, stride=2, padding=1, bias=False),
            # nn.PReLU(filter_list[4]),
            # nn.BatchNorm2d(filter_list[4]),
            nn.Sigmoid(),
        ) 
        self.fpn = PyramidFeatures(filter_list[2], filter_list[3], filter_list[4])

        self.regress = nn.Sequential(
            nn.BatchNorm1d(filter_list[4]*7*6),
            nn.Dropout(p=0.5),  # No drop for triplet dic
            nn.Linear(filter_list[4]*7*6, filter_list[5], bias=False),
            nn.BatchNorm1d(filter_list[5]),
        )
        # --End--Triplet branch
        self.fc = nn.Sequential(
            nn.BatchNorm1d(filter_list[4] * 7 * 6),
            nn.Dropout(p=0.5),  # No drop for triplet dic
            nn.Linear(filter_list[4] * 7 * 6, 512),
            nn.BatchNorm1d(512),  # fix gamma ???
        )

        # Weight initialization
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, nn.BatchNorm2d) or isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight,1)
                nn.init.constant_(m.bias,0)

    def _make_layer(self, block, inplanes, planes, blocks, stride):
        layers = []
        layers.append(block(inplanes, planes, stride, False))
        for i in range(1, blocks):
            layers.append(block(planes, planes, stride=1, dim_match=True))

        return nn.Sequential(*layers)

    def forward(self, x, mask=None):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.prelu1(x)
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        fmap = self.layer4(x3)

        # generate mask
        if not isinstance(mask, torch.Tensor):
            features = self.fpn([x2, x3, fmap])
            mask = self.mask(features[0])

        # regress
        vec = self.regress(mask.view(mask.size(0), -1))

        fmap_mask = fmap * mask

        fc_mask = self.fc(fmap_mask.view(fmap_mask.size(0), -1))

        fc = self.fc(fmap.view(fmap.size(0), -1))

        return fc_mask, mask, vec, fc 

    def save(self, file_path):
        with open(file_path, 'wb') as f:
            torch.save(self.state_dict(), f)


# ===========================================================
# === LResNet_Occ_FC_SA (带 Self-Attention 的 FC 版本)    ===
# ===========================================================
class LResNet_Occ_FC_SA(nn.Module):

    def __init__(self, block, layers, filter_list, is_gray=False):
        """
        block 参数不再直接用于 layer3/layer4（已在构造里替换为 BottleneckSA）
        filter_list: [64, 64, 128, 256, 512, num_mask]
        layers: e.g. [3,4,14,3]
        """
        super(LResNet_Occ_FC_SA, self).__init__()
        self.inplanes = 64

        # input is (mini-batch,3 or 1,112,96)
        if is_gray:
            self.conv1 = nn.Conv2d(1, filter_list[0], kernel_size=3, stride=1, padding=1, bias=False)  # gray
        else:
            self.conv1 = nn.Conv2d(3, filter_list[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(filter_list[0])
        self.prelu1 = nn.PReLU(filter_list[0])

        # layers: keep layer1, layer2 as BlockIR (same as original)
        self.layer1 = self._make_layer(BlockIR, filter_list[0], filter_list[1], layers[0], stride=2)
        self.layer2 = self._make_layer(BlockIR, filter_list[1], filter_list[2], layers[1], stride=2)

        # === C3、C4 replaced by BottleneckSA (含自注意力模块) ===
        self.layer3 = self._make_layer(BottleneckSA, filter_list[2], filter_list[3], layers[2], stride=2)
        self.layer4 = self._make_layer(BottleneckSA, filter_list[3], filter_list[4], layers[3], stride=2)

        # --Begin--Triplet branch
        self.mask = nn.Sequential(
            nn.BatchNorm1d(64 * 7 * 6),
            nn.Linear(64 * 7 * 6, 512),
            nn.BatchNorm1d(512),  # fix gamma ???
            nn.Sigmoid(),
        )
        self.fpn = PyramidFeatures(filter_list[2], filter_list[3], filter_list[4])

        self.reduces = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.PReLU(256),
            nn.BatchNorm2d(256),
            nn.Conv2d(256, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.PReLU(64),
            nn.BatchNorm2d(64)
        )

        self.regress = nn.Sequential(
            nn.BatchNorm1d(512),
            nn.Dropout(p=0.5),  # No drop for triplet dic
            nn.Linear(512, filter_list[5], bias=False),
            nn.BatchNorm1d(filter_list[5]),
        )
        # --End--Triplet branch

        self.fc = nn.Sequential(
            nn.BatchNorm1d(filter_list[4] * 7 * 6),
            nn.Dropout(p=0.5),  # No drop for triplet dic
            nn.Linear(filter_list[4] * 7 * 6, 512),
            nn.BatchNorm1d(512),  # fix gamma ???
        )

        # Weight initialization （与原实现保持一致）
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if getattr(m, 'bias', None) is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                # BN gamma=1, beta=0
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, inplanes, planes, blocks, stride):
        """
        保持原来 _make_layer 接口： block(inplanes, planes, stride, dim_match)
        第一个 block dim_match=False，后续 block dim_match=True
        """
        layers = []
        # 第一个块，如果 channels/stride 需要变化则 dim_match=False（会执行 downsample）
        layers.append(block(inplanes, planes, stride, False))
        for i in range(1, blocks):
            layers.append(block(planes, planes, stride=1, dim_match=True))
        return nn.Sequential(*layers)

    def forward(self, x, mask=None):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.prelu1(x)
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        fmap = self.layer4(x3)

        # generate mask
        if not isinstance(mask, torch.Tensor):
            features = self.fpn([x2, x3, fmap])
            fmap_reduce = self.reduces(features[0])
            mask = self.mask(fmap_reduce.view(fmap_reduce.size(0), -1))

        # regress
        vec = self.regress(mask)

        fc = self.fc(fmap.view(fmap.size(0), -1))

        fc_mask = fc * mask

        return fc_mask, mask, vec, fc

    def save(self, file_path):
        with open(file_path, 'wb') as f:
            torch.save(self.state_dict(), f)


# ===========================================================
# === LResNet_Occ_2D_SA（带 Self-Attention 的 2D 版本）  ===
# ===========================================================
class LResNet_Occ_2D_SA(nn.Module):

    def __init__(self, block, layers, filter_list, is_gray=False):
        super(LResNet_Occ_2D_SA, self).__init__()
        self.inplanes = 64
        self.filter_list = filter_list

        if is_gray:
            self.conv1 = nn.Conv2d(1, filter_list[0], kernel_size=3, stride=1, padding=1, bias=False)
        else:
            self.conv1 = nn.Conv2d(3, filter_list[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(filter_list[0])
        self.prelu1 = nn.PReLU(filter_list[0])

        self.layer1 = self._make_layer(BlockIR, filter_list[0], filter_list[1], layers[0], stride=2)
        self.layer2 = self._make_layer(BlockIR, filter_list[1], filter_list[2], layers[1], stride=2)
        # === C3、C4 使用带自注意力的 BottleneckSA ===
        self.layer3 = self._make_layer(BottleneckSA, filter_list[2], filter_list[3], layers[2], stride=2)
        self.layer4 = self._make_layer(BottleneckSA, filter_list[3], filter_list[4], layers[3], stride=2)

        # --Begin--Triplet branch (2D mask outputs)
        self.mask = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.PReLU(256),
            nn.BatchNorm2d(256),
            nn.Conv2d(256, filter_list[4], kernel_size=3, stride=2, padding=1, bias=False),
            nn.PReLU(filter_list[4]),
            nn.BatchNorm2d(filter_list[4]),
            nn.Conv2d(filter_list[4], 1, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Sigmoid(),
        )
        self.fpn = PyramidFeatures(filter_list[2], filter_list[3], filter_list[4])

        self.regress = nn.Sequential(
            nn.BatchNorm1d(filter_list[4] * 7 * 6),
            nn.Dropout(p=0.5),
            nn.Linear(filter_list[4] * 7 * 6, filter_list[5], bias=False),
            nn.BatchNorm1d(filter_list[5]),
        )
        # --End--Triplet branch

        self.fc = nn.Sequential(
            nn.BatchNorm1d(filter_list[4] * 7 * 6),
            nn.Dropout(p=0.5),
            nn.Linear(filter_list[4] * 7 * 6, 512),
            nn.BatchNorm1d(512),
        )

        # 初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if getattr(m, 'bias', None) is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, inplanes, planes, blocks, stride):
        layers = []
        layers.append(block(inplanes, planes, stride, False))
        for i in range(1, blocks):
            layers.append(block(planes, planes, stride=1, dim_match=True))
        return nn.Sequential(*layers)

    def forward(self, x, mask=None):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.prelu1(x)
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        fmap = self.layer4(x3)

        # generate mask
        if not isinstance(mask, torch.Tensor):
            features = self.fpn([x2, x3, fmap])
            mask = self.mask(features[0])
            mask = mask.repeat(1, self.filter_list[4], 1, 1)

        # regress
        vec = self.regress(mask.view(mask.size(0), -1))

        fmap_mask = fmap * mask

        fc_mask = self.fc(fmap_mask.view(fmap_mask.size(0), -1))

        fc = self.fc(fmap.view(fmap.size(0), -1))

        return fc_mask, mask, vec, fc

    def save(self, file_path):
        with open(file_path, 'wb') as f:
            torch.save(self.state_dict(), f)


# ===========================================================
# === LResNet_Occ_SA（原 Occ 版本，带 Self-Attention）  ===
# ===========================================================
class LResNet_Occ_SA(nn.Module):

    def __init__(self, block, layers, filter_list, is_gray=False):
        super(LResNet_Occ_SA, self).__init__()
        self.inplanes = 64

        if is_gray:
            self.conv1 = nn.Conv2d(1, filter_list[0], kernel_size=3, stride=1, padding=1, bias=False)
        else:
            self.conv1 = nn.Conv2d(3, filter_list[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(filter_list[0])
        self.prelu1 = nn.PReLU(filter_list[0])

        self.layer1 = self._make_layer(BlockIR, filter_list[0], filter_list[1], layers[0], stride=2)
        self.layer2 = self._make_layer(BlockIR, filter_list[1], filter_list[2], layers[1], stride=2)
        # === C3、C4 使用带自注意力的 BottleneckSA ===
        self.layer3 = self._make_layer(BottleneckSA, filter_list[2], filter_list[3], layers[2], stride=2)
        self.layer4 = self._make_layer(BottleneckSA, filter_list[3], filter_list[4], layers[3], stride=2)

        self.mask = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.PReLU(256),
            nn.BatchNorm2d(256),
            nn.Conv2d(256, filter_list[4], kernel_size=3, stride=2, padding=1, bias=False),
            # nn.PReLU(filter_list[4]),
            # nn.BatchNorm2d(filter_list[4]),
            nn.Sigmoid(),
        )
        self.fpn = PyramidFeatures(filter_list[2], filter_list[3], filter_list[4])

        self.regress = nn.Sequential(
            nn.BatchNorm1d(filter_list[4] * 7 * 6),
            nn.Dropout(p=0.5),
            nn.Linear(filter_list[4] * 7 * 6, filter_list[5], bias=False),
            nn.BatchNorm1d(filter_list[5]),
        )

        self.fc = nn.Sequential(
            nn.BatchNorm1d(filter_list[4] * 7 * 6),
            nn.Dropout(p=0.5),
            nn.Linear(filter_list[4] * 7 * 6, 512),
            nn.BatchNorm1d(512),
        )

        # 初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if getattr(m, 'bias', None) is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, inplanes, planes, blocks, stride):
        layers = []
        layers.append(block(inplanes, planes, stride, False))
        for i in range(1, blocks):
            layers.append(block(planes, planes, stride=1, dim_match=True))
        return nn.Sequential(*layers)

    def forward(self, x, mask=None):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.prelu1(x)
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        fmap = self.layer4(x3)

        # generate mask
        if not isinstance(mask, torch.Tensor):
            features = self.fpn([x2, x3, fmap])
            mask = self.mask(features[0])

        # regress
        vec = self.regress(mask.view(mask.size(0), -1))

        fmap_mask = fmap * mask

        fc_mask = self.fc(fmap_mask.view(fmap_mask.size(0), -1))

        fc = self.fc(fmap.view(fmap.size(0), -1))

        return fc_mask, mask, vec, fc

    def save(self, file_path):
        with open(file_path, 'wb') as f:
            torch.save(self.state_dict(), f)


# ===========================================================
# === 工厂函数（对外接口）                                ===
# ===========================================================
def LResNet50E_IR_Occ_FC_SA(is_gray=False, num_mask=101):
    filter_list = [64, 64, 128, 256, 512, num_mask]
    layers = [3, 4, 14, 3]
    model = LResNet_Occ_FC_SA(BlockIR, layers, filter_list, is_gray=is_gray)
    return model


def LResNet50E_IR_Occ_2D_SA(is_gray=False, num_mask=101):
    filter_list = [64, 64, 128, 256, 512, num_mask]
    layers = [3, 4, 14, 3]
    model = LResNet_Occ_2D_SA(BlockIR, layers, filter_list, is_gray=is_gray)
    return model


def LResNet50E_IR_Occ_SA(is_gray=False, num_mask=101):
    filter_list = [64, 64, 128, 256, 512, num_mask]
    layers = [3, 4, 14, 3]
    model = LResNet_Occ_SA(BlockIR, layers, filter_list, is_gray=is_gray)
    return model


def LResNet50E_IR_Occ(is_gray=False, num_mask=101):
    """原始Occ模型（不使用自注意力和CBAM）"""
    filter_list = [64, 64, 128, 256, 512, num_mask]
    layers = [3, 4, 14, 3]
    model = LResNet_Occ(BlockIR, layers, filter_list, is_gray=is_gray)
    return model


def LResNet50E_IR_Occ_FC(is_gray=False, num_mask=101):
    """原始FC版本Occ模型"""
    filter_list = [64, 64, 128, 256, 512, num_mask]
    layers = [3, 4, 14, 3]
    model = LResNet_Occ_FC(BlockIR, layers, filter_list, is_gray=is_gray)
    return model


def LResNet50E_IR_Occ_2D(is_gray=False, num_mask=101):
    """原始2D版本Occ模型"""
    filter_list = [64, 64, 128, 256, 512, num_mask]
    layers = [3, 4, 14, 3]
    model = LResNet_Occ_2D(BlockIR, layers, filter_list, is_gray=is_gray)
    return model


# ===========================================================
# === LResNet_Occ_CBAM（基础版 + CBAM，不加自注意力）   ===
# ===========================================================
class LResNet_Occ_CBAM(nn.Module):
    """基础版Occ模型，在Mask Decoder前面加上CBAM模块（不加自注意力改进）"""
    def __init__(self, block, layers, filter_list, is_gray=False):
        super(LResNet_Occ_CBAM, self).__init__()
        self.inplanes = 64

        if is_gray:
            self.conv1 = nn.Conv2d(1, filter_list[0], kernel_size=3, stride=1, padding=1, bias=False)
        else:
            self.conv1 = nn.Conv2d(3, filter_list[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(filter_list[0])
        self.prelu1 = nn.PReLU(filter_list[0])

        # 使用原始的BlockIR（不加自注意力）
        self.layer1 = self._make_layer(block, filter_list[0], filter_list[1], layers[0], stride=2)
        self.layer2 = self._make_layer(block, filter_list[1], filter_list[2], layers[1], stride=2)
        self.layer3 = self._make_layer(block, filter_list[2], filter_list[3], layers[2], stride=2)
        self.layer4 = self._make_layer(block, filter_list[3], filter_list[4], layers[3], stride=2)

        self.fpn = PyramidFeatures(filter_list[2], filter_list[3], filter_list[4])
        
        # === 在Mask Decoder前面加上CBAM模块 ===
        self.cbam = CBAM(in_planes=256, ratio=16, kernel_size=7)
        
        # --Begin--Triplet branch
        self.mask = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.PReLU(256),
            nn.BatchNorm2d(256),
            nn.Conv2d(256, filter_list[4], kernel_size=3, stride=2, padding=1, bias=False),
            nn.Sigmoid(),
        )

        self.regress = nn.Sequential(
            nn.BatchNorm1d(filter_list[4] * 7 * 6),
            nn.Dropout(p=0.5),
            nn.Linear(filter_list[4] * 7 * 6, filter_list[5], bias=False),
            nn.BatchNorm1d(filter_list[5]),
        )
        # --End--Triplet branch

        self.fc = nn.Sequential(
            nn.BatchNorm1d(filter_list[4] * 7 * 6),
            nn.Dropout(p=0.5),
            nn.Linear(filter_list[4] * 7 * 6, 512),
            nn.BatchNorm1d(512),
        )

        # 初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if getattr(m, 'bias', None) is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, inplanes, planes, blocks, stride):
        layers = []
        layers.append(block(inplanes, planes, stride, False))
        for i in range(1, blocks):
            layers.append(block(planes, planes, stride=1, dim_match=True))
        return nn.Sequential(*layers)

    def forward(self, x, mask=None):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.prelu1(x)
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        fmap = self.layer4(x3)

        # generate mask
        if not isinstance(mask, torch.Tensor):
            features = self.fpn([x2, x3, fmap])
            # === 在Mask Decoder前面加上CBAM ===
            features[0] = self.cbam(features[0])
            mask = self.mask(features[0])

        # regress
        vec = self.regress(mask.view(mask.size(0), -1))

        fmap_mask = fmap * mask

        fc_mask = self.fc(fmap_mask.view(fmap_mask.size(0), -1))

        fc = self.fc(fmap.view(fmap.size(0), -1))

        return fc_mask, mask, vec, fc

    def save(self, file_path):
        with open(file_path, 'wb') as f:
            torch.save(self.state_dict(), f)


# ===========================================================
# === LResNet_Occ_CBAM_SA（CBAM + 自注意力）              ===
# ===========================================================
class LResNet_Occ_CBAM_SA(nn.Module):
    """带自注意力的Occ模型，在Mask Decoder前面加上CBAM模块"""
    def __init__(self, block, layers, filter_list, is_gray=False):
        super(LResNet_Occ_CBAM_SA, self).__init__()
        self.inplanes = 64

        if is_gray:
            self.conv1 = nn.Conv2d(1, filter_list[0], kernel_size=3, stride=1, padding=1, bias=False)
        else:
            self.conv1 = nn.Conv2d(3, filter_list[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(filter_list[0])
        self.prelu1 = nn.PReLU(filter_list[0])

        # layer1和layer2使用BlockIR
        self.layer1 = self._make_layer(BlockIR, filter_list[0], filter_list[1], layers[0], stride=2)
        self.layer2 = self._make_layer(BlockIR, filter_list[1], filter_list[2], layers[1], stride=2)
        # === C3、C4 使用带自注意力的 BottleneckSA ===
        self.layer3 = self._make_layer(BottleneckSA, filter_list[2], filter_list[3], layers[2], stride=2)
        self.layer4 = self._make_layer(BottleneckSA, filter_list[3], filter_list[4], layers[3], stride=2)

        self.fpn = PyramidFeatures(filter_list[2], filter_list[3], filter_list[4])
        
        # === 在Mask Decoder前面加上CBAM模块 ===
        self.cbam = CBAM(in_planes=256, ratio=16, kernel_size=7)
        
        # --Begin--Triplet branch
        self.mask = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.PReLU(256),
            nn.BatchNorm2d(256),
            nn.Conv2d(256, filter_list[4], kernel_size=3, stride=2, padding=1, bias=False),
            nn.Sigmoid(),
        )

        self.regress = nn.Sequential(
            nn.BatchNorm1d(filter_list[4] * 7 * 6),
            nn.Dropout(p=0.5),
            nn.Linear(filter_list[4] * 7 * 6, filter_list[5], bias=False),
            nn.BatchNorm1d(filter_list[5]),
        )
        # --End--Triplet branch

        self.fc = nn.Sequential(
            nn.BatchNorm1d(filter_list[4] * 7 * 6),
            nn.Dropout(p=0.5),
            nn.Linear(filter_list[4] * 7 * 6, 512),
            nn.BatchNorm1d(512),
        )

        # 初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if getattr(m, 'bias', None) is not None:
                    nn.init.constant_(m.bias, 0.0)
            elif isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def _make_layer(self, block, inplanes, planes, blocks, stride):
        layers = []
        layers.append(block(inplanes, planes, stride, False))
        for i in range(1, blocks):
            layers.append(block(planes, planes, stride=1, dim_match=True))
        return nn.Sequential(*layers)

    def forward(self, x, mask=None):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.prelu1(x)
        x1 = self.layer1(x)
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        fmap = self.layer4(x3)

        # generate mask
        if not isinstance(mask, torch.Tensor):
            features = self.fpn([x2, x3, fmap])
            # === 在Mask Decoder前面加上CBAM ===
            features[0] = self.cbam(features[0])
            mask = self.mask(features[0])

        # regress
        vec = self.regress(mask.view(mask.size(0), -1))

        fmap_mask = fmap * mask

        fc_mask = self.fc(fmap_mask.view(fmap_mask.size(0), -1))

        fc = self.fc(fmap.view(fmap.size(0), -1))

        return fc_mask, mask, vec, fc

    def save(self, file_path):
        with open(file_path, 'wb') as f:
            torch.save(self.state_dict(), f)


# ===========================================================
# === 工厂函数（新增）                                    ===
# ===========================================================
def LResNet50E_IR_Occ_CBAM(is_gray=False, num_mask=101):
    """基础版 + CBAM（不加自注意力）"""
    filter_list = [64, 64, 128, 256, 512, num_mask]
    layers = [3, 4, 14, 3]
    model = LResNet_Occ_CBAM(BlockIR, layers, filter_list, is_gray=is_gray)
    return model


def LResNet50E_IR_Occ_CBAM_SA(is_gray=False, num_mask=101):
    """CBAM + 自注意力"""
    filter_list = [64, 64, 128, 256, 512, num_mask]
    layers = [3, 4, 14, 3]
    model = LResNet_Occ_CBAM_SA(BlockIR, layers, filter_list, is_gray=is_gray)
    return model


# ===========================================================
# === 简单测试（脚本直接运行时）                         ===
# ===========================================================
if __name__ == "__main__":
    # 测试每个模型能否前向计算（小批量）
    device = torch.device('cpu')
    x = torch.randn(2, 3, 112, 96).to(device)

    m1 = LResNet50E_IR_Occ_FC_SA(is_gray=False, num_mask=101).to(device)
    out1 = m1(x)
    print("FC_SA outputs shapes:", [o.shape if isinstance(o, torch.Tensor) else type(o) for o in out1])

    m2 = LResNet50E_IR_Occ_2D_SA(is_gray=False, num_mask=101).to(device)
    out2 = m2(x)
    print("2D_SA outputs shapes:", [ (o.shape if isinstance(o, torch.Tensor) else type(o)) for o in out2 ])

    m3 = LResNet50E_IR_Occ_SA(is_gray=False, num_mask=101).to(device)
    out3 = m3(x)
    print("Occ_SA outputs shapes:", [ (o.shape if isinstance(o, torch.Tensor) else type(o)) for o in out3 ])

    print("All models forward OK.")
