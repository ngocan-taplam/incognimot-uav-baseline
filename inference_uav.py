import argparse
import os
from typing import Dict, List, Tuple
import cv2
import numpy as np
import torch

from models import Stage1Generator, Stage2RefinementGenerator
from utils import PedestrianStructureExtractor, EdgeBenchmarkProfiler


class SimpleIoUTracker:
    """
    Gán và giữ cố định vector danh tính ảo z_id cho từng người đi bộ xuyên suốt video
    (đảm bảo tính nhất quán thời gian như mô tả trong bài báo IncogniMOT).
    """

    def __init__(self, id_dim: int = 128, iou_thresh: float = 0.3):
        self.id_dim = id_dim
        self.iou_thresh = iou_thresh
        self.tracks: Dict[int, Dict] = {}
        self.next_id = 1

    @staticmethod
    def _compute_iou(box_a: Tuple[int, int, int, int], box_b: Tuple[int, int, int, int]) -> float:
        xa = max(box_a[0], box_b[0])
        ya = max(box_a[1], box_b[1])
        xb = min(box_a[2], box_b[2])
        yb = min(box_a[3], box_b[3])
        inter = max(0, xb - xa) * max(0, yb - ya)
        area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
        area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
        union = area_a + area_b - inter
        return inter / union if union > 0 else 0.0

    def assign_identities(self, bboxes: List[Tuple[int, int, int, int]], device: torch.device) -> List[torch.Tensor]:
        assigned_z = []
        updated_tracks = {}

        for box in bboxes:
            best_id = None
            best_iou = self.iou_thresh
            for tid, info in self.tracks.items():
                iou = self._compute_iou(box, info["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_id = tid

            if best_id is not None:
                z_vec = self.tracks[best_id]["z_id"]
                updated_tracks[best_id] = {"bbox": box, "z_id": z_vec}
            else:
                z_vec = torch.randn(1, self.id_dim, device=device)
                updated_tracks[self.next_id] = {"bbox": box, "z_id": z_vec}
                self.next_id += 1

            assigned_z.append(z_vec)

        self.tracks = updated_tracks
        return assigned_z


def tensor_to_bgr(crop_tensor: torch.Tensor, target_size: Tuple[int, int]) -> np.ndarray:
    img = crop_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    img = np.clip((img + 1.0) * 127.5, 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    return cv2.resize(bgr, target_size, interpolation=cv2.INTER_LINEAR)


def create_dummy_scene(save_path: str) -> None:
    """Tạo ảnh kiểm thử mẫu nếu người dùng chưa chuẩn bị sẵn ảnh/video."""
    canvas = np.full((480, 640, 3), (185, 195, 200), dtype=np.uint8)
    cv2.rectangle(canvas, (0, 320), (640, 480), (110, 115, 120), -1)
    # Vẽ dáng người đi bộ giả lập
    cv2.circle(canvas, (320, 140), 22, (60, 80, 140), -1)
    cv2.rectangle(canvas, (295, 165), (345, 275), (40, 90, 180), -1)
    cv2.rectangle(canvas, (298, 275), (318, 385), (50, 50, 70), -1)
    cv2.rectangle(canvas, (322, 275), (342, 385), (50, 50, 70), -1)
    cv2.imwrite(save_path, canvas)


@torch.no_grad()
def run_pipeline(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    profiler = EdgeBenchmarkProfiler(device=device)
    extractor = PedestrianStructureExtractor(device=device, score_thresh=args.conf)
    tracker = SimpleIoUTracker(id_dim=128)

    g1 = Stage1Generator().to(device).eval()
    g2 = Stage2RefinementGenerator().to(device).eval()

    if os.path.exists(args.stage1_ckpt):
        g1.load_state_dict(torch.load(args.stage1_ckpt, map_location=device))
        print(f"[Info] Đã nạp trọng số Giai đoạn 1: {args.stage1_ckpt}")
    if os.path.exists(args.stage2_ckpt):
        g2.load_state_dict(torch.load(args.stage2_ckpt, map_location=device))
        print(f"[Info] Đã nạp trọng số Giai đoạn 2: {args.stage2_ckpt}")

    # Xử lý đầu vào (tự tạo ảnh mẫu nếu không truyền --input)
    input_path = args.input
    if not input_path or not os.path.exists(input_path):
        input_path = os.path.join(args.output_dir, "sample_input.jpg")
        create_dummy_scene(input_path)
        print(f"[Info] Không tìm thấy file đầu vào, đã tạo ảnh mẫu tại: {input_path}")

    is_video = input_path.lower().endswith((".mp4", ".avi", ".mov", ".mkv"))
    frames = []

    if is_video:
        cap = cv2.VideoCapture(input_path)
        while len(frames) < args.max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            frames.append(frame)
        cap.release()
    else:
        img = cv2.imread(input_path)
        if img is not None:
            frames.append(img)

    print(f"[Run] Đang chạy IncogniMOT 2 giai đoạn trên {len(frames)} khung hình...")

    for idx, frame in enumerate(frames):
        t0 = profiler.start_timer()

        detections = extractor.extract(frame)
        bboxes = [d["bbox"] for d in detections]
        z_ids = tracker.assign_identities(bboxes, device=device)

        stage1_vis = frame.copy()
        stage2_vis = frame.copy()

        for det, z_id in zip(detections, z_ids):
            x1, y1, x2, y2 = det["bbox"]
            w_box, h_box = x2 - x1, y2 - y1

            pose = det["pose_map"].unsqueeze(0).to(device)
            mask = det["mask"].unsqueeze(0).to(device)
            bg = det["bg_crop"].unsqueeze(0).to(device)

            # Giai đoạn 1: Sinh người ảo toàn thân
            synth_person = g1(pose, mask, z_id)
            coarse_crop = synth_person * mask + bg * (1.0 - mask)

            # Giai đoạn 2: Hòa trộn khung cảnh
            blended_crop = g2(synth_person, bg, mask)

            stage1_vis[y1:y2, x1:x2] = tensor_to_bgr(coarse_crop, (w_box, h_box))
            stage2_vis[y1:y2, x1:x2] = tensor_to_bgr(blended_crop, (w_box, h_box))

        profiler.stop_timer(t0)

        if idx == 0:
            comparison = np.hstack([frame, stage1_vis, stage2_vis])
            out_img_path = os.path.join(args.output_dir, "comparison_result.jpg")
            cv2.imwrite(out_img_path, comparison)
            print(f"[Output] Đã lưu ảnh so sánh (Gốc | Giai đoạn 1 | Giai đoạn 2) tại: {out_img_path}")

    profiler.print_report([g1, g2])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy thử & đo hiệu năng IncogniMOT cho đề tài UAV")
    parser.add_argument("--input", type=str, default="", help="Đường dẫn ảnh hoặc video đầu vào")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Thư mục lưu kết quả")
    parser.add_argument("--stage1_ckpt", type=str, default="checkpoints/stage1_g.pth")
    parser.add_argument("--stage2_ckpt", type=str, default="checkpoints/stage2_g.pth")
    parser.add_argument("--conf", type=float, default=0.7, help="Ngưỡng tin cậy phát hiện người")
    parser.add_argument("--max_frames", type=int, default=30, help="Số khung hình tối đa khi chạy video")
    parser.add_argument("--cpu", action="store_true", help="Ép chạy trên CPU")
    args = parser.parse_args()
    run_pipeline(args)
