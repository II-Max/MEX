"""
Chương trình: Hồi quy tuyến tính đơn biến (Univariate Linear Regression)
Mô hình: y_hat = w * x + b
Bài toán: Dự đoán giá nhà (tỷ VNĐ) dựa trên diện tích (m2).
Cách chạy: python hoiquy_donbien.py
"""

import sys
import numpy as np

# Đảm bảo hiển thị tiếng Việt có dấu trên Windows terminal
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# ==============================================================================
# 1. TÍCH HỢP BỘ DỮ LIỆU HUẤN LUYỆN & KIỂM THỬ (24 căn nhà)
# ==============================================================================
# Cột 1: Diện tích (m2), Cột 2: Giá nhà thực tế (tỷ VNĐ)
# Quy luật gần đúng: giá ~ 0.055 * diện_tích + 0.45 + nhiễu thực tế
DU_LIEU_NHA = np.array([
    [32.0, 2.15],
    [36.0, 2.48],
    [40.0, 2.60],
    [44.0, 2.95],
    [48.0, 3.05],
    [52.0, 3.38],
    [55.0, 3.42],
    [58.0, 3.70],
    [62.0, 3.85],
    [66.0, 4.12],
    [70.0, 4.25],
    [74.0, 4.58],
    [78.0, 4.70],
    [82.0, 5.02],
    [86.0, 5.15],
    [90.0, 5.45],
    [95.0, 5.62],
    [100.0, 6.05],
    [105.0, 6.18],
    [110.0, 6.55],
    [115.0, 6.72],
    [120.0, 7.12],
    [125.0, 7.30],
    [130.0, 7.65],
], dtype=float)


def chia_train_test(du_lieu: np.ndarray, ti_le_test: float = 0.25, seed: int = 42):
    """Xáo trộn ngẫu nhiên và chia dữ liệu thành tập Train và tập Test."""
    rng = np.random.default_rng(seed)
    chi_so = rng.permutation(len(du_lieu))
    so_mau_test = int(len(du_lieu) * ti_le_test)

    idx_test = chi_so[:so_mau_test]
    idx_train = chi_so[so_mau_test:]

    x_train, y_train = du_lieu[idx_train, 0], du_lieu[idx_train, 1]
    x_test, y_test = du_lieu[idx_test, 0], du_lieu[idx_test, 1]
    return x_train, y_train, x_test, y_test


# ==============================================================================
# 2. CÁC HÀM CỐT LÕI CỦA HỒI QUY ĐƠN BIẾN
# ==============================================================================
def du_doan(x: np.ndarray, w: float, b: float) -> np.ndarray:
    """Tính giá trị dự đoán y_hat = w * x + b."""
    return w * x + b


def tinh_ham_mat_mat(x: np.ndarray, y: np.ndarray, w: float, b: float) -> float:
    """
    Hàm mất mát Mean Squared Error (có hệ số 1/(2m) theo chuẩn Coursera):
    J(w, b) = (1 / (2m)) * sum((y_hat - y)^2)
    """
    m = len(x)
    y_hat = du_doan(x, w, b)
    sai_so = y_hat - y
    return float(np.sum(sai_so ** 2) / (2 * m))


def tinh_gradient(x: np.ndarray, y: np.ndarray, w: float, b: float):
    """
    Tính đạo hàm riêng của hàm mất mát theo w và b:
    dJ/dw = (1 / m) * sum((y_hat - y) * x)
    dJ/db = (1 / m) * sum(y_hat - y)
    """
    m = len(x)
    y_hat = du_doan(x, w, b)
    sai_so = y_hat - y

    dj_dw = float(np.sum(sai_so * x) / m)
    dj_db = float(np.sum(sai_so) / m)
    return dj_dw, dj_db


def huan_luyen_gradient_descent(
    x: np.ndarray,
    y: np.ndarray,
    w_khoi_tao: float = 0.0,
    b_khoi_tao: float = 0.0,
    learning_rate: float = 0.0001,
    so_vong_lap: int = 50000,
):
    """Huấn luyện mô hình bằng thuật toán Gradient Descent."""
    w = w_khoi_tao
    b = b_khoi_tao
    lich_su_loss = []

    print("Bắt đầu huấn luyện Gradient Descent:")
    print(f"{'Vòng lặp':>10} | {'Loss J(w,b)':>14} | {'w':>10} | {'b':>10}")
    print("-" * 54)

    moc_in = max(1, so_vong_lap // 10)
    for i in range(1, so_vong_lap + 1):
        dj_dw, dj_db = tinh_gradient(x, y, w, b)

        # Cập nhật đồng thời w và b ngược chiều gradient
        w = w - learning_rate * dj_dw
        b = b - learning_rate * dj_db

        loss = tinh_ham_mat_mat(x, y, w, b)
        lich_su_loss.append(loss)

        if i == 1 or i % moc_in == 0:
            print(f"{i:>10} | {loss:>14.6f} | {w:>10.5f} | {b:>10.5f}")

    return w, b, lich_su_loss


def danh_gia_mo_hinh(y_thuc: np.ndarray, y_du_doan: np.ndarray) -> dict:
    """Tính các chỉ số đánh giá phổ biến: MSE, RMSE, MAE và R^2."""
    sai_so = y_du_doan - y_thuc
    mse = float(np.mean(sai_so ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(sai_so)))

    ss_res = float(np.sum((y_thuc - y_du_doan) ** 2))
    ss_tot = float(np.sum((y_thuc - np.mean(y_thuc)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot)
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2}


# ==============================================================================
# 3. CHẠY CHƯƠNG TRÌNH CHÍNH
# ==============================================================================
def main():
    print("=" * 60)
    print("HỒI QUY TUYẾN TÍNH ĐƠN BIẾN (UNIVARIATE LINEAR REGRESSION)")
    print("=" * 60)

    x_train, y_train, x_test, y_test = chia_train_test(DU_LIEU_NHA, ti_le_test=0.25, seed=42)
    print(f"Tổng số mẫu: {len(DU_LIEU_NHA)} | Tập Train: {len(x_train)} | Tập Test: {len(x_test)}\n")

    # Lưu ý: Vì x chưa chuẩn hóa (từ 32 đến 130), learning_rate phải đủ nhỏ (0.00015)
    # và cần nhiều vòng lặp hơn để hệ số tự do b hội tụ sát nghiệm tối ưu.
    w, b, _ = huan_luyen_gradient_descent(
        x_train,
        y_train,
        w_khoi_tao=0.0,
        b_khoi_tao=0.0,
        learning_rate=0.00015,
        so_vong_lap=300000,
    )

    print("\n" + "=" * 60)
    print("KẾT QUẢ HỌC ĐƯỢC TỪ GRADIENT DESCENT")
    print("=" * 60)
    print(f"Phương trình hồi quy: Giá_nhà = {w:.5f} * Diện_tích + {b:.5f}")
    print(f"Ý nghĩa: Mỗi 1 m2 tăng thêm giúp giá nhà tăng khoảng {w * 1000:.2f} triệu VNĐ.")

    # Đánh giá trên tập Train và tập Test
    train_metrics = danh_gia_mo_hinh(y_train, du_doan(x_train, w, b))
    test_metrics = danh_gia_mo_hinh(y_test, du_doan(x_test, w, b))

    print("\nĐánh giá trên tập Train:")
    for k, v in train_metrics.items():
        print(f"  - {k:<4}: {v:.5f}")

    print("\nĐánh giá trên tập Test (dữ liệu chưa từng thấy):")
    for k, v in test_metrics.items():
        print(f"  - {k:<4}: {v:.5f}")

    # Bảng đối chiếu dự đoán trên tập Test
    print("\nSo sánh chi tiết trên tập Test:")
    print(f"{'Diện tích (m2)':>15} | {'Giá thực (tỷ)':>14} | {'Dự đoán (tỷ)':>14} | {'Sai lệch':>10}")
    print("-" * 62)
    y_test_pred = du_doan(x_test, w, b)
    for dt, yt, yp in zip(x_test, y_test, y_test_pred):
        print(f"{dt:>15.1f} | {yt:>14.2f} | {yp:>14.2f} | {yp - yt:>+10.3f}")

    # Kiểm chứng với nghiệm chính xác (Ordinary Least Squares)
    x_tb, y_tb = np.mean(x_train), np.mean(y_train)
    w_exact = np.sum((x_train - x_tb) * (y_train - y_tb)) / np.sum((x_train - x_tb) ** 2)
    b_exact = y_tb - w_exact * x_tb
    print("\nKiểm chứng với nghiệm chính xác (OLS):")
    print(f"  - w_exact = {w_exact:.5f}, b_exact = {b_exact:.5f}")

    # Dự đoán thử cho nhà mới
    print("\nDự đoán giá nhà mới:")
    for dien_tich_moi in [65.0, 90.0, 118.0]:
        gia_du_doan = du_doan(np.array([dien_tich_moi]), w, b)[0]
        print(f"  - Nhà {dien_tich_moi:5.1f} m2 -> Dự đoán: {gia_du_doan:.2f} tỷ VNĐ")


if __name__ == "__main__":
    main()
