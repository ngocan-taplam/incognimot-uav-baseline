from typing import Dict, List, Tuple
import cv2
import numpy as np
import torch
from torchvision.models.detection import keypointrcnn_resnet50_fpn

try:
    from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights
    _HAS_WEIGHTS_ENUM = True
except ImportError:
    _HAS_WEIGHTS_ENUM = False


# Các cặp khớp nối cơ thể theo chuẩn COCO 17 keypoints
COCO_LIMB_PAIRS = [
    (5, 6), (5, 11), (6, 12), (11, 12),  # Thân (torso)
    (5, 7), (7, 9),                      # Tay trái
    (6, 8), (8, 10),                     # Tay phải
    (11, 13), (13, 15),                  # Chân trái
    (12, 14), (14, 16),                  # Chân phải
]


class PedestrianStructureExtractor:
    """
    Khối tiền xử lý:
    Phát hiện người đi bộ -> Cắt vùng (256x128) -> Tạo Pose Heatmap (17 kênh) & Body Mask (1 kênh).
    """

    def __init__(self, device: torch.device, score_thresh: float = 0.7, crop_size: Tuple[int, int] = (256, 128)):
        self.device = device
        self.score_thresh = score_thresh
        self.crop_h, self.crop_w = crop_size

        if _HAS_WEIGHTS_ENUM:
            self.detector = keypointrcnn_resnet50_fpn(weights=KeypointRCNN_ResNet50_FPN_Weights.DEFAULT)
        else:
            self.detector = keypointrcnn_resnet50_fpn(pretrained=True)

        self.detector.to(self.device).eval()

    def _build_pose_and_mask(self, keypoints_crop: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        pose_map = np.zeros((17, self.crop_h, self.crop_w), dtype=np.float32)
        mask = np.zeros((self.crop_h, self.crop_w), dtype=np.uint8)

        yy, xx = np.mgrid[0:self.crop_h, 0:self.crop_w]
        sigma = 4.0

        # 1. Tạo 17 bản đồ nhiệt Gaussian cho các khớp xương
        for idx in range(17):
            x, y, vis = keypoints_crop[idx]
            if vis > 0 and 0 <= x < self.crop_w and 0 <= y < self.crop_h:
                pose_map[idx] = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sigma ** 2))

        # 2. Vẽ mặt nạ hình học cơ thể từ khung xương
        torso_pts = []
        for idx in [5, 6, 12, 11]:
            x, y, vis = keypoints_crop[idx]
            if vis > 0:
                torso_pts.append([int(x), int(y)])
        if len(torso_pts) >= 3:
            cv2.fillPoly(mask, [np.array(torso_pts, dtype=np.int32)], 255)

        # Vẽ đầu
        head_pts = [keypoints_crop[i][:2] for i in range(5) if keypoints_crop[i][2] > 0]
        if head_pts:
            cx, cy = np.mean(head_pts, axis=0).astype(int)
            cv2.circle(mask, (cx, cy), radius=max(8, self.crop_w // 9), color=255, thickness=-1)

        # Vẽ tay và chân
        limb_thickness = max(8, self.crop_w // 10)
        for i, j in COCO_LIMB_PAIRS:
            x1, y1, v1 = keypoints_crop[i]
            x2, y2, v2 = keypoints_crop[j]
            if v1 > 0 and v2 > 0:
                cv2.line(mask, (int(x1), int(y1)), (int(x2), int(y2)), color=255, thickness=limb_thickness)

        mask = cv2.GaussianBlur(mask, (5, 5), 0)
        mask_float = (mask.astype(np.float32) / 255.0)[None, :, :]
        return pose_map, mask_float

    @torch.no_grad()
    def extract(self, frame_bgr: np.ndarray) -> List[Dict]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img_tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(self.device)
        outputs = self.detector([img_tensor])[0]

        h_img, w_img = frame_bgr.shape[:2]
        detections = []

        boxes = outputs["boxes"].cpu().numpy()
        scores = outputs["scores"].cpu().numpy()
        keypoints = outputs["keypoints"].cpu().numpy()

        for box, score, kps in zip(boxes, scores, keypoints):
            if score < self.score_thresh:
                continue

            x1, y1, x2, y2 = box.astype(int)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_img, x2), min(h_img, y2)
            if (x2 - x1) < 16 or (y2 - y1) < 32:
                continue

            crop_bgr = frame_bgr[y1:y2, x1:x2]
            crop_resized = cv2.resize(crop_bgr, (self.crop_w, self.crop_h), interpolation=cv2.INTER_LINEAR)
            crop_rgb = cv2.cvtColor(crop_resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
            bg_tensor = torch.from_numpy(crop_rgb).permute(2, 0, 1)

            # Quy đổi tọa độ khớp xương về hệ tọa độ crop (256x128)
            kps_crop = kps.copy()
            kps_crop[:, 0] = (kps_crop[:, 0] - x1) * (self.crop_w / float(x2 - x1))
            kps_crop[:, 1] = (kps_crop[:, 1] - y1) * (self.crop_h / float(y2 - y1))

            pose_np, mask_np = self._build_pose_and_mask(kps_crop)

            detections.append(
                {
                    "bbox": (x1, y1, x2, y2),
                    "score": float(score),
                    "bg_crop": bg_tensor,
                    "pose_map": torch.from_numpy(pose_np),
                    "mask": torch.from_numpy(mask_np),
                }
            )

        return detections
