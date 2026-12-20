import os
import time
from typing import List
import psutil
import torch
import torch.nn as nn


class EdgeBenchmarkProfiler:
    """Đo hiệu năng suy luận để làm chuẩn so sánh (Baseline) cho phần cứng biên UAV."""

    def __init__(self, device: torch.device):
        self.device = device
        self.process = psutil.Process(os.getpid())
        self.frame_latencies_ms: List[float] = []
        self.start_ram_mb = self.get_ram_mb()

    def get_ram_mb(self) -> float:
        return self.process.memory_info().rss / (1024 * 1024)

    @staticmethod
    def count_parameters_m(models: List[nn.Module]) -> float:
        total = sum(p.numel() for m in models for p in m.parameters())
        return total / 1e6

    def start_timer(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return time.perf_counter()

    def stop_timer(self, t0: float) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.frame_latencies_ms.append(elapsed_ms)
        return elapsed_ms

    def print_report(self, models: List[nn.Module]) -> None:
        if not self.frame_latencies_ms:
            print("[Benchmark] Chưa có dữ liệu khung hình nào được đo.")
            return

        avg_ms = sum(self.frame_latencies_ms) / len(self.frame_latencies_ms)
        fps = 1000.0 / avg_ms if avg_ms > 0 else 0.0
        peak_ram_mb = self.get_ram_mb()
        total_params_m = self.count_parameters_m(models)

        print("\n" + "=" * 62)
        print("BÁO CÁO HIỆU NĂNG BASELINE (INCOGNIMOT 2-STAGE PIPELINE)")
        print("=" * 62)
        print(f"Phần cứng chạy thử       : {self.device}")
        print(f"Tổng số tham số (G1+G2)  : {total_params_m:.2f} triệu tham số (M)")
        print(f"RAM tiêu thụ (RSS)       : {peak_ram_mb:.1f} MB (tăng +{peak_ram_mb - self.start_ram_mb:.1f} MB)")
        if self.device.type == "cuda":
            vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
            print(f"GPU VRAM tối đa          : {vram_mb:.1f} MB")
        print(f"Số khung hình đã đo      : {len(self.frame_latencies_ms)} frames")
        print(f"Độ trễ trung bình        : {avg_ms:.2f} ms / frame")
        print(f"Tốc độ xử lý (FPS)       : {fps:.2f} FPS")
        print("-" * 62)
        print("Ghi chú NCKH UAV: Mức tiêu thụ RAM và độ trễ trên thường vượt ngưỡng")
        print("thời gian thực (25-30 FPS) của các bo mạch biên UAV công suất thấp.")
        print("=" * 62 + "\n")
