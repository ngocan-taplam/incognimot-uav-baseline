import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Stage2RefinementGenerator(nn.Module):
    """
    Giai đoạn 2 (Scene Blending & Adaptation):
    Hòa trộn người ảo sinh từ Giai đoạn 1 vào bối cảnh thật để đồng bộ ánh sáng,
    bóng đổ và độ nhiễu tự nhiên của camera.
    """

    def __init__(self):
        super().__init__()
        # Đầu vào: coarse_composite (3) + bg_crop (3) + mask (1) = 7 kênh
        self.e1 = ConvBlock(7, 64)
        self.e2 = ConvBlock(64, 128)
        self.e3 = ConvBlock(128, 256)
        self.bottleneck = ConvBlock(256, 256)

        self.d3 = ConvBlock(256 + 256, 128)
        self.d2 = ConvBlock(128 + 128, 64)
        self.out_conv = nn.Sequential(
            nn.Conv2d(64 + 64, 3, kernel_size=1),
            nn.Tanh(),
        )
        self.pool = nn.MaxPool2d(2)

    def forward(
        self,
        synth_person: torch.Tensor,
        bg_crop: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        # Ghép thô người ảo lên nền thật
        coarse_composite = synth_person * mask + bg_crop * (1.0 - mask)
        inp = torch.cat([coarse_composite, bg_crop, mask], dim=1)

        c1 = self.e1(inp)
        c2 = self.e2(self.pool(c1))
        c3 = self.e3(self.pool(c2))
        b = self.bottleneck(self.pool(c3))

        u3 = F.interpolate(b, size=c3.shape[2:], mode="bilinear", align_corners=False)
        u3 = self.d3(torch.cat([u3, c3], dim=1))

        u2 = F.interpolate(u3, size=c2.shape[2:], mode="bilinear", align_corners=False)
        u2 = self.d2(torch.cat([u2, c2], dim=1))

        u1 = F.interpolate(u2, size=c1.shape[2:], mode="bilinear", align_corners=False)
        refined_rgb = self.out_conv(torch.cat([u1, c1], dim=1))

        # Làm mềm viền mặt nạ để vùng chuyển tiếp và bóng đổ hòa nhập tự nhiên
        soft_mask = F.avg_pool2d(
            F.pad(mask, (2, 2, 2, 2), mode="replicate"),
            kernel_size=5,
            stride=1,
        )
        blended_crop = refined_rgb * soft_mask + bg_crop * (1.0 - soft_mask)
        return blended_crop
