# Hồi Quy Tuyến Tính (Linear Regression) — Đơn Biến & Đa Biến

Thư mục này chứa 2 chương trình Python cơ bản, tự viết từ đầu bằng **NumPy** (không phụ thuộc phức tạp, tích hợp sẵn bộ dữ liệu huấn luyện & kiểm thử) kèm các file tài liệu giải thích chi tiết.

---

## 1. Danh sách các file trong thư mục

| File | Loại | Mô tả |
|---|---|---|
| [hoiquy_donbien.py](./hoiquy_donbien.py) | Code Python | Hồi quy tuyến tính **đơn biến** dự đoán giá nhà theo diện tích (`24` mẫu tích hợp sẵn) |
| [hoiquy_dabien.py](./hoiquy_dabien.py) | Code Python | Hồi quy tuyến tính **đa biến** dự đoán giá nhà theo 3 đặc trưng (`25` mẫu tích hợp sẵn) |
| [GiaiThich_Hoiquy_Donbien.md](./GiaiThich_Hoiquy_Donbien.md) | Tài liệu `.md` | Giải thích chi tiết toán học, từng hàm code, kết quả chạy & câu hỏi ôn tập cho đơn biến |
| [GiaiThich_Hoiquy_Dabien.md](./GiaiThich_Hoiquy_Dabien.md) | Tài liệu `.md` | Giải thích chi tiết vector hóa, Z-score Feature Scaling, quy đổi trọng số & câu hỏi ôn tập cho đa biến |

---

## 2. Cách chạy chương trình

Yêu cầu môi trường có `Python 3` và thư viện `numpy`.

Mở terminal tại thư mục `Coursera/Hoiquytuyentinh` và chạy:

```bash
# Chạy hồi quy đơn biến
python hoiquy_donbien.py

# Chạy hồi quy đa biến
python hoiquy_dabien.py
```

---

## 3. So sánh nhanh: Đơn biến vs Đa biến

| Tiêu chí | Hồi quy đơn biến (`hoiquy_donbien.py`) | Hồi quy đa biến (`hoiquy_dabien.py`) |
|---|---|---|
| **Số đặc trưng đầu vào** | $1$ biến ($x$: Diện tích) | $3$ biến ($x_1$: Diện tích, $x_2$: Phòng ngủ, $x_3$: Khoảng cách) |
| **Phương trình dự đoán** | $\hat{y} = w x + b$ | $\hat{y} = X \cdot w + b = w_1 x_1 + w_2 x_2 + w_3 x_3 + b$ |
| **Kích thước dữ liệu** | $24$ mẫu (Train: $18$, Test: $6$) | $25$ mẫu (Train: $20$, Test: $5$) |
| **Chuẩn hóa dữ liệu** | Chưa chuẩn hóa (minh họa tốc độ hội tụ chậm của $b$) | **Z-score Standardization** ($\frac{x - \mu}{\sigma}$) chỉ tính trên Train |
| **Learning rate & Vòng lặp** | $\alpha = 0.00015$, $300{,}000$ vòng lặp | $\alpha = 0.1$, $5{,}000$ vòng lặp (hội tụ nhanh hơn gấp ~60 lần) |
| **Kết quả thực tế (Test)** | `RMSE = 0.05123`, `R2 = 0.99754` | `RMSE = 0.02788`, `R2 = 0.99934` |
| **Đối chiếu nghiệm chuẩn** | OLS: $w = 0.05533, b = 0.43227$ | Normal Eq: $w = [0.0498, 0.3522, -0.1659], b = 1.1334$ |

---

## 4. Lộ trình đọc khuyến nghị

1. Đọc trước [GiaiThich_Hoiquy_Donbien.md](./GiaiThich_Hoiquy_Donbien.md) để nắm chắc tư duy **Hàm mất mát $J(w,b)$** và **Gradient Descent**.
2. Chạy `python hoiquy_donbien.py` và đối chiếu từng dòng log.
3. Đọc tiếp [GiaiThich_Hoiquy_Dabien.md](./GiaiThich_Hoiquy_Dabien.md) để hiểu **Vector hóa ma trận**, **Z-score Feature Scaling**, **tránh rò rỉ dữ liệu** và **quy đổi trọng số về đơn vị gốc**.
4. Chạy `python hoiquy_dabien.py` và tự trả lời các câu hỏi cuối mỗi bài để chắc chắn nắm 100% kiến thức.
