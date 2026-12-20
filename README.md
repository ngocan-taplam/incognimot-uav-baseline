# IncogniMOT Reproduction (Baseline cho Nghiên cứu Bảo vệ Riêng tư trên UAV)

Mã nguồn tái hiện kiến trúc 2 giai đoạn của bài báo **"Data-Driven but Privacy-Conscious: Pedestrian Dataset De-identification via Full-Body Person Synthesis"** (IEEE FG 2024):

1. **Tiền xử lý cấu trúc (`utils/extractor.py`):** Trích xuất khung xương 17 điểm (COCO keypoints) và mặt nạ đường viền cơ thể.
2. **Giai đoạn 1 (`models/stage1_synthesis.py`):** Mạng Conditional GAN sinh người đi bộ ảo toàn thân giữ nguyên tư thế gốc nhưng thay đổi danh tính qua vector ngẫu nhiên `z_id`.
3. **Giai đoạn 2 (`models/stage2_blending.py`):** Mạng U-Net GAN hòa trộn ánh sáng, bóng đổ và đường biên người ảo vào khung cảnh gốc.
4. **Đo hiệu năng biên (`utils/benchmark.py`):** Ghi nhận độ trễ (`ms/frame`), `FPS`, `RAM` và `VRAM` làm chuẩn đối chiếu (Baseline) khi thiết kế mô hình gọn nhẹ cho thiết bị biên trên UAV.

## Cấu trúc thư mục

```text
incognimot-uav-baseline/
├── .gitignore
├── README.md
├── requirements.txt
├── models/
│   ├── __init__.py
│   ├── stage1_synthesis.py
│   └── stage2_blending.py
├── utils/
│   ├── __init__.py
│   ├── extractor.py
│   └── benchmark.py
├── train.py
└── inference_uav.py
```

## Cài đặt môi trường

```bash
git clone <link-repo-github-cua-ban>
cd incognimot-uav-baseline
pip install -r requirements.txt
```

## Cách chạy thử

**Bước 1: Chạy huấn luyện kiểm thử luồng dữ liệu & tạo trọng số mẫu**
```bash
python train.py --epochs 3 --batch_size 4
```

**Bước 2: Chạy suy luận ẩn danh & xuất báo cáo hiệu năng phần cứng**
```bash
# Chạy với ảnh mẫu tự động sinh ra:
python inference_uav.py

# Hoặc chạy trực tiếp trên ảnh/video quay từ UAV của nhóm bạn:
python inference_uav.py --input path/to/uav_video.mp4 --max_frames 50
```
