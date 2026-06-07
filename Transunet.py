import torch
import torch.nn as nn
import timm

class TransUnet(nn.Module):
    def __init__(self, num_classes=3, pretrained=True):
        super().__init__()

        self.encoder = timm.create_model(
            'tiny_vit_21m_224.in1k',
            pretrained=pretrained,
            features_only=True,
        )
        # Channel dims for 21m: [96, 192, 384, 576]

        self.dec3 = self._dec_block(576 + 384, 256)
        self.dec2 = self._dec_block(256 + 192, 128)
        self.dec1 = self._dec_block(128 +  96,  64)
        self.dec0 = self._dec_block(64, 32)

        self.head = nn.Conv2d(32, num_classes, kernel_size=1)

    def _dec_block(self, in_ch, out_ch):
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x = x.repeat(1, 3, 1, 1)

        s0, s1, s2, s3 = self.encoder(x)

        s3_up = nn.functional.interpolate(s3, size=s2.shape[2:], mode='bilinear', align_corners=False)
        x = self.dec3(torch.cat([s3_up, s2], dim=1))

        x_up = nn.functional.interpolate(x, size=s1.shape[2:], mode='bilinear', align_corners=False)
        x = self.dec2(torch.cat([x_up, s1], dim=1))

        x_up = nn.functional.interpolate(x, size=s0.shape[2:], mode='bilinear', align_corners=False)
        x = self.dec1(torch.cat([x_up, s0], dim=1)) 

        x = nn.functional.interpolate(x, size=(128, 128), mode='bilinear', align_corners=False)
        x = self.dec0(x)
        x = nn.functional.interpolate(x, size=(256, 256), mode='bilinear', align_corners=False)

        return self.head(x)