import torch
import torch.nn as nn


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class Stage1Generator(nn.Module):
    """
    Giai đoạn 1 (Full-Body Person Synthesis):
    Sinh ảnh người ảo (256x128) từ:
      - pose_map: (B, 17, 256, 128) bản đồ nhiệt các điểm khớp xương COCO
      - mask:     (B, 1, 256, 128) mặt nạ nhị phân cơ thể
      - z_id:     (B, 128) vector danh tính ảo (giữ cố định theo ID người để nhất quán khung hình)
    """

    def __init__(self, pose_channels: int = 17, id_dim: int = 128, num_res_blocks: int = 4):
        super().__init__()
        self.id_proj_channels = 32
        self.id_fc = nn.Sequential(
            nn.Linear(id_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, self.id_proj_channels),
        )

        in_channels = pose_channels + 1 + self.id_proj_channels  # 17 + 1 + 32 = 50

        # Encoder
        self.enc1 = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=7, padding=3, bias=False),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.enc3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.enc4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(512),
            nn.ReLU(inplace=True),
        )

        # Bottleneck Residual Blocks
        self.res_blocks = nn.Sequential(*[ResidualBlock(512) for _ in range(num_res_blocks)])

        # Decoder
        self.dec3 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(512, 256, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(256),
            nn.ReLU(inplace=True),
        )
        self.dec2 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(256, 128, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.dec1 = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(128, 64, kernel_size=3, padding=1, bias=False),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True),
        )
        self.out_conv = nn.Sequential(
            nn.Conv2d(64, 3, kernel_size=7, padding=3),
            nn.Tanh(),
        )

    def forward(self, pose_map: torch.Tensor, mask: torch.Tensor, z_id: torch.Tensor) -> torch.Tensor:
        b, _, h, w = pose_map.shape
        id_feat = self.id_fc(z_id).view(b, self.id_proj_channels, 1, 1).expand(b, -1, h, w)
        x = torch.cat([pose_map, mask, id_feat], dim=1)

        x = self.enc1(x)
        x = self.enc2(x)
        x = self.enc3(x)
        x = self.enc4(x)
        x = self.res_blocks(x)
        x = self.dec3(x)
        x = self.dec2(x)
        x = self.dec1(x)
        synth_person = self.out_conv(x)
        return synth_person * mask


class PatchGANDiscriminator(nn.Module):
    """Mạng phân biệt PatchGAN dùng chung cho cả Giai đoạn 1 và Giai đoạn 2."""

    def __init__(self, in_channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1, bias=False),
            nn.InstanceNorm2d(256),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(256, 1, kernel_size=4, stride=1, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
