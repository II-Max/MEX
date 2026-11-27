# Giải thích chi tiết: Hồi quy tuyến tính đơn biến (`hoiquy_donbien.py`)

## 1. Tóm tắt bài toán

**Hồi quy tuyến tính đơn biến (Univariate Linear Regression)** là mô hình Machine Learning cơ bản nhất dùng để dự đoán một giá trị liên tục $y$ (gọi là **biến mục tiêu / target**) từ **duy nhất một đặc trưng đầu vào** $x$ (gọi là **feature**).

Trong file [hoiquy_donbien.py](./hoiquy_donbien.py):
- **Đầu vào ($x$)**: Diện tích căn nhà (đơn vị: $\text{m}^2$).
- **Đầu ra ($y$)**: Giá nhà thực tế (đơn vị: tỷ VNĐ).
- **Bộ dữ liệu tích hợp sẵn**: $24$ căn nhà có diện tích từ $32\text{ m}^2$ đến $130\text{ m}^2$ và giá từ $2.15$ tỷ đến $7.65$ tỷ VNĐ.
- **Chia dữ liệu**: $18$ căn dùng để huấn luyện (**Train**, 75%) và $6$ căn giữ riêng để kiểm tra khả năng tổng quát (**Test**, 25%).

Mục tiêu của chương trình là tìm ra đường thẳng tốt nhất:

$$\hat{y} = w \cdot x + b$$

trong đó:
- $w$ (**weight / slope**): hệ số góc, cho biết khi diện tích tăng thêm $1\text{ m}^2$ thì giá nhà tăng trung bình bao nhiêu tỷ VNĐ.
- $b$ (**bias / intercept**): hệ số chặn, là giá trị nền khi $x = 0$.

---

## 2. Kiến thức chuyên môn cốt lõi

### 2.1. Hàm dự đoán (Hypothesis)
Với mỗi căn nhà thứ $i$ có diện tích $x^{(i)}$, mô hình dự đoán:

$$\hat{y}^{(i)} = w x^{(i)} + b$$

### 2.2. Hàm mất mát (Cost Function — MSE)
Để đo xem đường thẳng đang vẽ tốt hay dở, ta tính trung bình bình phương sai lệch giữa giá dự đoán $\hat{y}^{(i)}$ và giá thực tế $y^{(i)}$ trên $m$ mẫu huấn luyện:

$$J(w, b) = \frac{1}{2m} \sum_{i=1}^{m} \left(\hat{y}^{(i)} - y^{(i)}\right)^2$$

> **Tại sao lại có số $2$ ở mẫu $\frac{1}{2m}$?**  
> Theo quy ước chuẩn của khóa Coursera (Andrew Ng), số $2$ giúp triệt tiêu số $2$ rơi xuống khi lấy đạo hàm bậc hai $\frac{d}{du}(u^2) = 2u$, làm công thức gradient gọn đẹp hơn mà không làm thay đổi vị trí điểm cực tiểu $(w^*, b^*)$.

### 2.3. Thuật toán Gradient Descent (Hạ gradient)
Để tìm cặp $(w, b)$ làm $J(w, b)$ nhỏ nhất, ta xuất phát từ $(w=0, b=0)$ và lặp đi lặp lại bước đi xuống dốc:

$$w := w - \alpha \frac{\partial J}{\partial w}, \qquad b := b - \alpha \frac{\partial J}{\partial b}$$

Trong đó $\alpha$ là **tốc độ học (learning rate)**, và hai đạo hàm riêng (gradient) là:

$$\frac{\partial J}{\partial w} = \frac{1}{m} \sum_{i=1}^{m} \left(\hat{y}^{(i)} - y^{(i)}\right) x^{(i)}$$

$$\frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} \left(\hat{y}^{(i)} - y^{(i)}\right)$$

> **Lưu ý quan trọng — Cập nhật đồng thời (Simultaneous Update):**  
> Phải tính cả `dj_dw` và `dj_db` bằng giá trị $(w, b)$ hiện tại **trước**, rồi mới cập nhật $w$ và $b$. Không được dùng $w$ mới để tính `dj_db` trong cùng một vòng lặp.

### 2.4. Các chỉ số đánh giá mô hình
| Chỉ số | Công thức | Ý nghĩa trực quan |
|---|---|---|
| **MSE** | $\frac{1}{n}\sum (\hat{y}_i - y_i)^2$ | Trung bình bình phương sai số (phạt nặng sai số lớn) |
| **RMSE** | $\sqrt{\text{MSE}}$ | Sai số trung bình cùng **đơn vị gốc** (tỷ VNĐ) |
| **MAE** | $\frac{1}{n}\sum |\hat{y}_i - y_i|$ | Sai lệch tuyệt đối trung bình, ít nhạy với ngoại lai |
| **$R^2$ Score** | $1 - \frac{\sum (y_i - \hat{y}_i)^2}{\sum (y_i - \bar{y})^2}$ | Tỷ lệ biến thiên của giá nhà mà mô hình giải thích được (gần $1.0$ là rất tốt) |

---

## 3. Giải thích từng phần trong code `hoiquy_donbien.py`

1. **`DU_LIEU_NHA`**: Mảng NumPy kích thước `(24, 2)` lưu sẵn 24 cặp `[diện_tích, giá_nhà]`.
2. **`chia_train_test(du_lieu, ti_le_test=0.25, seed=42)`**:
   - Dùng `np.random.default_rng(seed).permutation(...)` để xáo trộn chỉ số trước khi cắt 25% sang Test ($6$ mẫu) và 75% sang Train ($18$ mẫu).
   - Đặt `seed=42` để kết quả tái lập giống hệt nhau mỗi lần chạy.
3. **`du_doan(x, w, b)`**: Trả về `w * x + b` bằng phép toán vector hóa trên toàn bộ mảng `x`.
4. **`tinh_ham_mat_mat(x, y, w, b)`**: Tính đúng công thức $J(w, b) = \frac{1}{2m}\sum (\hat{y} - y)^2$.
5. **`tinh_gradient(x, y, w, b)`**: Trả về bộ `(dj_dw, dj_db)`.
6. **`huan_luyen_gradient_descent(...)`**:
   - Khởi tạo `w = 0.0`, `b = 0.0`.
   - Với `learning_rate = 0.00015` và `so_vong_lap = 300000`, in tiến trình giảm Loss tại 10 mốc.
   - **Điểm tinh tế cần để ý**: Vì `x` nằm trong khoảng `32..130` (không chuẩn hóa), độ dốc theo hướng $w$ lớn hơn nhiều so với hướng $b$. Do đó ngay từ vòng lặp `1`, $w$ đã nhảy gần về `0.059`, nhưng $b$ nhích rất chậm (`0.00069` → `0.43168`) nên cần nhiều vòng lặp mới chạm tới nghiệm tối ưu. Đây chính là lý do bài toán đa biến ở file tiếp theo cần **Feature Scaling**.
7. **`main()`**:
   - Huấn luyện trên tập Train, đánh giá trên cả Train và Test.
   - Đối chiếu với nghiệm giải tích chính xác (**OLS — Ordinary Least Squares**):
     $$w_{\text{exact}} = \frac{\sum (x_i - \bar{x})(y_i - \bar{y})}{\sum (x_i - \bar{x})^2}, \qquad b_{\text{exact}} = \bar{y} - w_{\text{exact}}\bar{x}$$
   - Thử dự đoán giá cho 3 căn nhà mới ($65, 90, 118\text{ m}^2$).

---

## 4. Kết quả thực nghiệm khi chạy `python hoiquy_donbien.py`

- **Quá trình giảm Loss $J(w, b)$**:
  - Vòng lặp `1`: `Loss = 0.017102`, `w = 0.05948`, `b = 0.00069`
  - Vòng lặp `60000`: `Loss = 0.002507`, `w = 0.05664`, `b = 0.31686`
  - Vòng lặp `180000`: `Loss = 0.001536`, `w = 0.05542`, `b = 0.42402`
  - Vòng lặp `300000`: `Loss = 0.001531`, `w = 0.05534`, `b = 0.43168`
- **So với nghiệm chính xác (OLS)**: `w_exact = 0.05533, b_exact = 0.43227` → Gradient Descent hội tụ khớp gần như tuyệt đối!
- **Phương trình học được**:
  $$\text{Giá nhà} = 0.05534 \times \text{Diện tích} + 0.43168$$
  *(Mỗi $1\text{ m}^2$ tăng thêm giúp giá nhà tăng khoảng $55.34$ triệu VNĐ.)*
- **Chỉ số đánh giá**:
  - Tập Train: `RMSE = 0.05534`, `MAE = 0.05238`, `R2 = 0.99896`
  - Tập Test: `RMSE = 0.05123`, `MAE = 0.04916`, `R2 = 0.99754`

---

## 5. Câu hỏi tự kiểm tra (Đảm bảo nắm 100% bài học)

1. Nếu bạn tăng `learning_rate` trong `hoiquy_donbien.py` từ `0.00015` lên `0.01` mà không chuẩn hóa `x`, điều gì sẽ xảy ra với giá trị `Loss J(w, b)`? Tại sao?
2. Tại sao sau khi huấn luyện xong, ta lại đánh giá mô hình trên **tập Test** (`x_test, y_test`) thay vì chỉ nhìn vào Loss trên tập Train?
3. Trong hàm `tinh_ham_mat_mat`, vì sao sai số bị bình phương $(\hat{y} - y)^2$ thay vì cộng trực tiếp $(\hat{y} - y)$?
4. Nhìn vào kết quả `b` chỉ đạt `0.298` nếu chỉ chạy `80,000` bước (và cần tới `300,000` bước để sát `0.432`), bạn có thể cải tiến bước tiền xử lý dữ liệu thế nào để $b$ hội tụ chỉ trong vài trăm vòng lặp?
