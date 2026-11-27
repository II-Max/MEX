"""
Chương trình: Hồi quy tuyến tính đa biến (Multivariate Linear Regression)
Mô hình: y_hat = w_1 * x_1 + w_2 * x_2 + w_3 * x_3 + b = X @ w + b
Bài toán: Dự đoán giá nhà (tỷ VNĐ) dựa trên 3 đặc trưng:
  - x1: Diện tích (m2)
  - x2: Số phòng ngủ
  - x3: Khoảng cách tới trung tâm (km)
Cách chạy: python hoiquy_dabien.py
"""

import sys
import numpy as np

# Đảm bảo hiển thị tiếng Việt có dấu trên Windows terminal
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# ==============================================================================
# 1. TÍCH HỢP BỘ DỮ LIỆU HUẤN LUYỆN & KIỂM THỬ (25 căn nhà)
# ==============================================================================
# Đặc trưng X: [Diện tích (m2), Số phòng ngủ, Khoảng cách trung tâm (km)]
X_TOAN_BO = np.array([
    [42.0,  1, 10.5],
    [48.0,  1,  8.0],
    [52.0,  2,  9.5],
    [55.0,  2,  6.2],
    [60.0,  2,  5.0],
    [64.0,  2,  7.5],
    [68.0,  2,  4.2],
    [72.0,  3,  8.5],
    [75.0,  2,  3.5],
    [80.0,  3,  6.0],
    [84.0,  3,  4.5],
    [88.0,  3,  9.0],
    [92.0,  3,  3.0],
    [96.0,  3,  5.5],
    [100.0, 4,  7.0],
    [105.0, 3,  2.5],
    [110.0, 4,  4.8],
    [115.0, 4,  6.5],
    [120.0, 4,  2.0],
    [125.0, 4,  3.8],
    [130.0, 4,  5.2],
    [135.0, 5,  4.0],
    [140.0, 5,  2.8],
    [145.0, 5,  6.0],
    [150.0, 5,  1.8],
], dtype=float)

# Giá nhà thực tế y (tỷ VNĐ)
# Quy luật gần đúng: 0.05 * Diện_tích + 0.35 * Phòng_ngủ - 0.16 * Khoảng_cách + 1.1 + nhiễu
y_TOAN_BO = np.array([
    1.88, 2.55, 2.86, 3.55, 4.02,
    3.78, 4.50, 4.35, 4.98, 5.18,
    5.62, 5.08, 6.28, 6.02, 6.38,
    6.95, 7.22, 7.18, 8.20, 8.12,
    8.15, 8.95, 9.42, 9.10, 10.12,
], dtype=float)

TEN_DAC_TRUNG = ["Diện tích (m2)", "Số phòng ngủ", "Khoảng cách TT (km)"]


def chia_train_test(X: np.ndarray, y: np.ndarray, ti_le_test: float = 0.2, seed: int = 42):
    """Xáo trộn ngẫu nhiên và chia dữ liệu thành tập Train và tập Test."""
    rng = np.random.default_rng(seed)
    chi_so = rng.permutation(len(X))
    so_mau_test = int(len(X) * ti_le_test)

    idx_test = chi_so[:so_mau_test]
    idx_train = chi_so[so_mau_test:]
    return X[idx_train], y[idx_train], X[idx_test], y[idx_test]


# ==============================================================================
# 2. CHUẨN HÓA ĐẶC TRƯNG (FEATURE SCALING - Z-SCORE STANDARDIZATION)
# ==============================================================================
def chuan_hoa_train(X_train: np.ndarray):
    """
    Tính mean và std CHỈ TRÊN TẬP TRAIN để tránh rò rỉ dữ liệu (data leakage):
    X_norm = (X - mean) / std
    """
    mu = np.mean(X_train, axis=0)
    sigma = np.std(X_train, axis=0)
    X_train_norm = (X_train - mu) / sigma
    return X_train_norm, mu, sigma


def ap_dung_chuan_hoa(X: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Áp dụng mean và std của tập Train lên tập Test hoặc dữ liệu mới."""
    return (X - mu) / sigma


# ==============================================================================
# 3. CÁC HÀM CỐT LÕI CỦA HỒI QUY ĐA BIẾN (VECTOR HÓA BẰNG NUMPY)
# ==============================================================================
def du_doan(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    """Tính dự đoán vector hóa: y_hat = X @ w + b."""
    return X @ w + b


def tinh_ham_mat_mat(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float) -> float:
    """
    Hàm mất mát MSE (1/(2m)):
    J(w, b) = (1 / (2m)) * sum((X @ w + b - y)^2)
    """
    m = X.shape[0]
    sai_so = du_doan(X, w, b) - y
    return float(np.sum(sai_so ** 2) / (2 * m))


def tinh_gradient(X: np.ndarray, y: np.ndarray, w: np.ndarray, b: float):
    """
    Tính gradient vector hóa:
    dJ/dw = (1 / m) * X^T @ (y_hat - y)
    dJ/db = (1 / m) * sum(y_hat - y)
    """
    m = X.shape[0]
    sai_so = du_doan(X, w, b) - y

    dj_dw = (X.T @ sai_so) / m
    dj_db = float(np.sum(sai_so) / m)
    return dj_dw, dj_db


def huan_luyen_gradient_descent(
    X: np.ndarray,
    y: np.ndarray,
    learning_rate: float = 0.05,
    so_vong_lap: int = 1000,
):
    """Huấn luyện hồi quy đa biến bằng Gradient Descent trên dữ liệu đã chuẩn hóa."""
    so_dac_trung = X.shape[1]
    w = np.zeros(so_dac_trung, dtype=float)
    b = 0.0
    lich_su_loss = []

    print("Bắt đầu huấn luyện Gradient Descent (trên dữ liệu đã Z-score):")
    print(f"{'Vòng lặp':>10} | {'Loss J(w,b)':>14} | {'b':>8} | {'w (trên X_norm)'}")
    print("-" * 74)

    moc_in = max(1, so_vong_lap // 10)
    for i in range(1, so_vong_lap + 1):
        dj_dw, dj_db = tinh_gradient(X, y, w, b)

        w = w - learning_rate * dj_dw
        b = b - learning_rate * dj_db

        loss = tinh_ham_mat_mat(X, y, w, b)
        lich_su_loss.append(loss)

        if i == 1 or i % moc_in == 0:
            w_str = np.array2string(w, precision=3, suppress_small=True)
            print(f"{i:>10} | {loss:>14.6f} | {b:>8.4f} | {w_str}")

    return w, b, lich_su_loss


def quy_doi_trong_so_ve_thang_do_goc(w_norm: np.ndarray, b_norm: float, mu: np.ndarray, sigma: np.ndarray):
    """
    Chuyển (w_norm, b_norm) về đơn vị gốc (m2, phòng ngủ, km) để dễ giải thích:
    y_hat = sum(w_norm_j * (x_j - mu_j)/sigma_j) + b_norm
          = sum((w_norm_j / sigma_j) * x_j) + (b_norm - sum(w_norm_j * mu_j / sigma_j))
    """
    w_goc = w_norm / sigma
    b_goc = b_norm - float(np.sum(w_norm * mu / sigma))
    return w_goc, b_goc


def danh_gia_mo_hinh(y_thuc: np.ndarray, y_du_doan: np.ndarray) -> dict:
    """Tính MSE, RMSE, MAE và hệ số xác định R^2."""
    sai_so = y_du_doan - y_thuc
    mse = float(np.mean(sai_so ** 2))
    rmse = float(np.sqrt(mse))
    mae = float(np.mean(np.abs(sai_so)))

    ss_res = float(np.sum((y_thuc - y_du_doan) ** 2))
    ss_tot = float(np.sum((y_thuc - np.mean(y_thuc)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot)
    return {"MSE": mse, "RMSE": rmse, "MAE": mae, "R2": r2}


# ==============================================================================
# 4. CHẠY CHƯƠNG TRÌNH CHÍNH
# ==============================================================================
def main():
    print("=" * 74)
    print("HỒI QUY TUYẾN TÍNH ĐA BIẾN (MULTIVARIATE LINEAR REGRESSION)")
    print("=" * 74)

    X_train, y_train, X_test, y_test = chia_train_test(X_TOAN_BO, y_TOAN_BO, ti_le_test=0.2, seed=42)
    print(f"Tổng số mẫu: {len(X_TOAN_BO)} | Tập Train: {len(X_train)} | Tập Test: {len(X_test)}")

    # Bước quan trọng: Chuẩn hóa dữ liệu
    X_train_norm, mu, sigma = chuan_hoa_train(X_train)
    X_test_norm = ap_dung_chuan_hoa(X_test, mu, sigma)

    print("\nThống kê chuẩn hóa trên tập Train:")
    for ten, m_val, s_val in zip(TEN_DAC_TRUNG, mu, sigma):
        print(f"  - {ten:<22}: mean = {m_val:6.2f}, std = {s_val:5.2f}")
    print()

    # Huấn luyện (dữ liệu đã chuẩn hóa nên có thể dùng learning_rate lớn hơn hẳn: 0.1)
    w_norm, b_norm, _ = huan_luyen_gradient_descent(
        X_train_norm,
        y_train,
        learning_rate=0.1,
        so_vong_lap=5000,
    )

    # Quy đổi trọng số về thang đo ban đầu để diễn giải
    w_goc, b_goc = quy_doi_trong_so_ve_thang_do_goc(w_norm, b_norm, mu, sigma)

    print("\n" + "=" * 74)
    print("KẾT QUẢ HỌC ĐƯỢC & DIỄN GIẢI TRỌNG SỐ")
    print("=" * 74)
    print(
        f"Phương trình trên đơn vị gốc:\n"
        f"  Giá_nhà = {w_goc[0]:.4f}*Diện_tích + {w_goc[1]:.4f}*Phòng_ngủ "
        f"+ ({w_goc[2]:.4f})*Khoảng_cách + {b_goc:.4f}"
    )
    print("\nÝ nghĩa từng hệ số:")
    print(f"  - Diện tích (+): +1 m2 -> giá tăng ~{w_goc[0] * 1000:.1f} triệu VNĐ")
    print(f"  - Phòng ngủ (+): +1 phòng -> giá tăng ~{w_goc[1]:.3f} tỷ VNĐ")
    print(f"  - Khoảng cách (-): xa trung tâm thêm 1 km -> giá thay đổi {w_goc[2]:.3f} tỷ VNĐ")

    # Đánh giá trên Train & Test
    train_metrics = danh_gia_mo_hinh(y_train, du_doan(X_train_norm, w_norm, b_norm))
    test_metrics = danh_gia_mo_hinh(y_test, du_doan(X_test_norm, w_norm, b_norm))

    print("\nĐánh giá trên tập Train:")
    for k, v in train_metrics.items():
        print(f"  - {k:<4}: {v:.5f}")

    print("\nĐánh giá trên tập Test (dữ liệu chưa từng thấy):")
    for k, v in test_metrics.items():
        print(f"  - {k:<4}: {v:.5f}")

    # Bảng đối chiếu chi tiết trên tập Test
    print("\nSo sánh chi tiết trên tập Test:")
    print(f"{'DT (m2)':>8} | {'PN':>3} | {'KC (km)':>8} | {'Giá thực':>9} | {'Dự đoán':>9} | {'Sai lệch':>9}")
    print("-" * 60)
    y_test_pred = du_doan(X_test_norm, w_norm, b_norm)
    for row, yt, yp in zip(X_test, y_test, y_test_pred):
        print(f"{row[0]:>8.1f} | {int(row[1]):>3} | {row[2]:>8.1f} | {yt:>9.2f} | {yp:>9.2f} | {yp - yt:>+9.3f}")

    # Kiểm chứng với nghiệm chính xác bằng Normal Equation (thêm cột 1 cho bias)
    X_aug = np.column_stack([X_train, np.ones(len(X_train))])
    theta_exact = np.linalg.pinv(X_aug.T @ X_aug) @ X_aug.T @ y_train
    print("\nKiểm chứng với Normal Equation (đơn vị gốc):")
    print(f"  - w_exact = {np.array2string(theta_exact[:3], precision=4)}, b_exact = {theta_exact[3]:.4f}")

    # Dự đoán thử cho nhà mới
    print("\nDự đoán giá cho các căn nhà mới:")
    nha_moi = np.array([
        [70.0, 2, 4.0],
        [100.0, 3, 3.0],
        [135.0, 4, 8.0],
    ], dtype=float)
    nha_moi_norm = ap_dung_chuan_hoa(nha_moi, mu, sigma)
    gia_moi = du_doan(nha_moi_norm, w_norm, b_norm)
    for row, g in zip(nha_moi, gia_moi):
        print(f"  - {row[0]:.0f} m2, {int(row[1])} phòng ngủ, cách TT {row[2]:.1f} km -> Dự đoán: {g:.2f} tỷ VNĐ")


if __name__ == "__main__":
    main()
