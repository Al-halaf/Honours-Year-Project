import torch
import torch.nn as nn
import torch.nn.functional as F

class Conv_block(nn.Module):
    def __init__(self, in_channel, out_channel, mid_channel=None):
        super().__init__()
        if mid_channel is None:
            mid_channel = out_channel

        self.conv1 = nn.Conv2d(in_channel, mid_channel, kernel_size=3, padding=1, bias=False)
        self.batch1 = nn.BatchNorm2d(mid_channel)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(mid_channel, out_channel, kernel_size=3, padding=1, bias=False)
        self.batch2 = nn.BatchNorm2d(out_channel)
        self.relu2 = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.batch1(x)
        x = self.relu1(x)
        x = self.conv2(x)
        x = self.batch2(x)
        x = self.relu2(x)

        return x

class Down_sample(nn.Module):
    def __init__(self, in_channel, out_channel):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = Conv_block(in_channel, out_channel)

    def forward(self, x):
        x = self.pool(x)
        x = self.conv(x)

        return x


class Up_sample(nn.Module):
    def __init__(self, in_channel, out_channel, bilinear=True):
        super().__init__()

        if bilinear:
            self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        else:
            self.upsample = nn.ConvTranspose2d(in_channel, in_channel // 2, kernel_size=2, stride=2)

        self.conv = Conv_block(in_channel, out_channel)

    def forward(self, x, skip):
        x = self.upsample(x)

        diff_height = skip.size()[2] - x.size()[2]
        diff_width = skip.size()[3] - x.size()[3]

        x = F.pad(x, (diff_width // 2, diff_width - diff_width // 2, diff_height // 2, diff_height - diff_height // 2))

        combined = torch.cat((x, skip), dim=1)
        x = self.conv(combined)
        return x

class U_net(nn.Module):
    def __init__(self, input_channels, num_classes, base_features=32, bilinear=True):
        super().__init__()
        self.f = base_features
        self.n_classes = num_classes
        self.bilinear = bilinear

        self.input = Conv_block(input_channels, self.f)

        # Encoder
        self.down1 = Down_sample(self.f, self.f * 2)
        self.down2 = Down_sample(self.f * 2, self.f * 4)
        self.down3 = Down_sample(self.f * 4, self.f * 8)
        factor = 2 if bilinear else 1
        self.down4 = Down_sample(self.f * 8, (self.f * 16) // factor)

        # Decoder
        self.up1 = Up_sample(self.f * 16, self.f * 8 // factor, self.bilinear)
        self.up2 = Up_sample(self.f * 8, self.f * 4 // factor, self.bilinear)
        self.up3 = Up_sample(self.f * 4, self.f * 2 // factor, self.bilinear)
        self.up4 = Up_sample(self.f * 2, self.f, self.bilinear)

        self.output = nn.Conv2d(self.f, self.n_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.input(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        x = self.output(x)

        return x

