import argparse
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from models import Stage1Generator, Stage2RefinementGenerator, PatchGANDiscriminator


class SyntheticPedestrianDataset(Dataset):
    """Tập dữ liệu giả lập (256x128) giúp chạy kiểm thử luồng huấn luyện ngay lập tức."""

    def __init__(self, num_samples: int = 64):
        self.num_samples = num_samples

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        torch.manual_seed(idx)
        pose_map = torch.zeros(17, 256, 128)
        for k in range(17):
            cy = torch.randint(30, 226, (1,)).item()
            cx = torch.randint(25, 103, (1,)).item()
            pose_map[k, cy - 3 : cy + 4, cx - 3 : cx + 4] = 1.0

        mask = torch.zeros(1, 256, 128)
        mask[:, 25:235, 30:98] = 1.0

        bg_crop = torch.rand(3, 256, 128) * 2.0 - 1.0
        real_person = bg_crop.clone()
        real_person[:, 25:235, 30:98] = torch.rand(3, 210, 68) * 2.0 - 1.0
        z_id = torch.randn(128)

        return {
            "pose_map": pose_map,
            "mask": mask,
            "bg_crop": bg_crop,
            "real_person": real_person,
            "z_id": z_id,
        }


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    os.makedirs(args.save_dir, exist_ok=True)

    dataset = SyntheticPedestrianDataset(num_samples=args.num_samples)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    # Khởi tạo mô hình 2 giai đoạn
    g1 = Stage1Generator().to(device)
    d1 = PatchGANDiscriminator(in_channels=3 + 17 + 1).to(device)

    g2 = Stage2RefinementGenerator().to(device)
    d2 = PatchGANDiscriminator(in_channels=3 + 3 + 1).to(device)

    opt_g1 = torch.optim.Adam(g1.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_d1 = torch.optim.Adam(d1.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_g2 = torch.optim.Adam(g2.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_d2 = torch.optim.Adam(d2.parameters(), lr=args.lr, betas=(0.5, 0.999))

    bce_loss = nn.BCEWithLogitsLoss()
    l1_loss = nn.L1Loss()

    print(f"[Train] Bắt đầu huấn luyện trên thiết bị: {device} ({args.epochs} epochs)")
    for epoch in range(1, args.epochs + 1):
        g1.train()
        g2.train()
        pbar = tqdm(loader, desc=f"Epoch {epoch}/{args.epochs}")

        for batch in pbar:
            pose = batch["pose_map"].to(device)
            mask = batch["mask"].to(device)
            bg = batch["bg_crop"].to(device)
            real_img = batch["real_person"].to(device)
            z_id = batch["z_id"].to(device)

            # ---------------- GIAI ĐOẠN 1: SINH NGƯỜI ẢO TOÀN THÂN ----------------
            synth_person = g1(pose, mask, z_id)
            target_fg = real_img * mask

            opt_d1.zero_grad()
            pred_real_1 = d1(torch.cat([target_fg, pose, mask], dim=1))
            pred_fake_1 = d1(torch.cat([synth_person.detach(), pose, mask], dim=1))
            loss_d1 = 0.5 * (
                bce_loss(pred_real_1, torch.ones_like(pred_real_1))
                + bce_loss(pred_fake_1, torch.zeros_like(pred_fake_1))
            )
            loss_d1.backward()
            opt_d1.step()

            opt_g1.zero_grad()
            pred_fake_1_g = d1(torch.cat([synth_person, pose, mask], dim=1))
            loss_g1 = bce_loss(pred_fake_1_g, torch.ones_like(pred_fake_1_g)) + 10.0 * l1_loss(synth_person, target_fg)
            loss_g1.backward()
            opt_g1.step()

            # ---------------- GIAI ĐOẠN 2: HÒA TRỘN KHUNG CẢNH ----------------
            blended_img = g2(synth_person.detach(), bg, mask)

            opt_d2.zero_grad()
            pred_real_2 = d2(torch.cat([real_img, bg, mask], dim=1))
            pred_fake_2 = d2(torch.cat([blended_img.detach(), bg, mask], dim=1))
            loss_d2 = 0.5 * (
                bce_loss(pred_real_2, torch.ones_like(pred_real_2))
                + bce_loss(pred_fake_2, torch.zeros_like(pred_fake_2))
            )
            loss_d2.backward()
            opt_d2.step()

            opt_g2.zero_grad()
            pred_fake_2_g = d2(torch.cat([blended_img, bg, mask], dim=1))
            # Bảo toàn vùng nền ngoài mặt nạ + làm mượt biên người ảo
            bg_preserve_loss = l1_loss(blended_img * (1.0 - mask), bg * (1.0 - mask))
            loss_g2 = bce_loss(pred_fake_2_g, torch.ones_like(pred_fake_2_g)) + 10.0 * bg_preserve_loss
            loss_g2.backward()
            opt_g2.step()

            pbar.set_postfix({"G1": f"{loss_g1.item():.3f}", "G2": f"{loss_g2.item():.3f}"})

    torch.save(g1.state_dict(), os.path.join(args.save_dir, "stage1_g.pth"))
    torch.save(g2.state_dict(), os.path.join(args.save_dir, "stage2_g.pth"))
    print(f"[Train] Đã lưu trọng số mô hình tại thư mục: {args.save_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Huấn luyện tái hiện IncogniMOT 2 giai đoạn")
    parser.add_argument("--epochs", type=int, default=3, help="Số vòng huấn luyện")
    parser.add_argument("--batch_size", type=int, default=4, help="Kích thước batch")
    parser.add_argument("--num_samples", type=int, default=32, help="Số mẫu dữ liệu giả lập")
    parser.add_argument("--lr", type=float, default=2e-4, help="Tốc độ học")
    parser.add_argument("--save_dir", type=str, default="checkpoints", help="Thư mục lưu trọng số")
    parser.add_argument("--cpu", action="store_true", help="Ép chạy trên CPU")
    args = parser.parse_args()
    train(args)
