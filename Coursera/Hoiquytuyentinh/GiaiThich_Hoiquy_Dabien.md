# Giải thích chi tiết: Hồi quy tuyến tính đa biến (`hoiquy_dabien.py`)

## 1. Tóm tắt bài toán

Trong thực tế, giá nhà không chỉ phụ thuộc vào diện tích mà còn phụ thuộc nhiều yếu tố khác. **Hồi quy tuyến tính đa biến (Multivariate / Multiple Linear Regression)** mở rộng mô hình đơn biến để nhận đầu vào là **nhiều đặc trưng cùng lúc**.

Trong file [hoiquy_dabien.py](./hoiquy_dabien.py):
- **Đầu vào ($X$)** gồm $n = 3$ đặc trưng cho mỗi căn nhà:
  1. $x_1$: Diện tích ($\text{m}^2$)
  2. $x_2$: Số phòng ngủ
  3. $x_3$: Khoảng cách tới trung tâm ($\text{km}$)
- **Đầu ra ($y$)**: Giá nhà thực tế (tỷ VNĐ).
- **Bộ dữ liệu tích hợp sẵn**: $25$ căn nhà, chia thành $20$ mẫu **Train** (80%) và $5$ mẫu **Test** (20%).

Phương trình hồi quy có dạng:

$$\hat{y} = w_1 x_1 + w_2 x_2 + w_3 x_3 + b$$

---

## 2. Kiến thức chuyên môn cốt lõi

### 2.1. Biểu diễn Vector hóa (Vectorization) bằng Ma trận
Thay vì viết vòng lặp cộng từng biến $w_1 x_1 + w_2 x_2 + w_3 x_3$, ta gom trọng số thành vector $w \in \mathbb{R}^3$ và toàn bộ $m$ căn nhà thành ma trận $X \in \mathbb{R}^{m \times 3}$. Khi đó dự đoán cho tất cả $m$ căn nhà chỉ là **một phép nhân ma trận**:

$$\hat{y} = X \cdot w + b \qquad (\text{trong NumPy: } \texttt{X @ w + b})$$

Tương tự, gradient theo vector trọng số $w$ cũng viết gọn thành một dòng không cần vòng lặp:

$$\nabla_w J(w, b) = \frac{1}{m} X^T (\hat{y} - y), \qquad \frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} (\hat{y}^{(i)} - y^{(i)})$$

### 2.2. Tại sao hồi quy đa biến BẮT BUỘC cần Feature Scaling (Z-score)?
Quan sát thang đo của 3 biến trong bộ dữ liệu:
- Diện tích: từ `42` đến `150` ($\mu = 90.05, \sigma = 33.32$)
- Số phòng ngủ: từ `1` đến `5` ($\mu = 3.05, \sigma = 1.28$)
- Khoảng cách tới trung tâm: từ `1.8` đến `10.5` ($\mu = 5.75, \sigma = 2.49$)

Vì thang đo chênh lệch nhau tới hàng chục lần, đường đồng mức (contour) của hàm mất mát $J(w, b)$ bị kéo dãn thành hình elip rất dẹt. Nếu chạy Gradient Descent trực tiếp trên dữ liệu thô, bước nhảy sẽ dao động qua lại rất chậm hoặc dễ phân kỳ nổ số.

Bằng cách chuẩn hóa **Z-score Standardization**:

$$x_{j,\text{norm}} = \frac{x_j - \mu_j}{\sigma_j}$$

mọi đặc trưng đều được đưa về cùng phân phối có trung bình $\approx 0$ và độ lệch chuẩn $\approx 1$. Nhờ vậy ta dùng được `learning_rate = 0.1` lớn hơn rất nhiều và chỉ cần `5,000` vòng lặp là hội tụ chính xác tuyệt đối.

### 2.3. Quy tắc vàng chống Rò rỉ Dữ liệu (Preventing Data Leakage)
> **Chỉ tính $\mu$ và $\sigma$ trên tập Train (`chuan_hoa_train`)!**  
> Sau đó dùng chính $(\mu, \sigma)$ đó để biến đổi tập Test và dữ liệu nhà mới (`ap_dung_chuan_hoa`).  
> Tuyệt đối không tính `mean` và `std` gộp cả tập Test vào vì làm như vậy mô hình đã "nhìn trộm" thống kê của tương lai.

### 2.4. Quy đổi trọng số từ không gian chuẩn hóa về đơn vị gốc
Khi huấn luyện trên $X_{\text{norm}}$, ta thu được $(w_{\text{norm}}, b_{\text{norm}})$. Để đọc được ý nghĩa thực tế (ví dụ: *tăng $1\text{ m}^2$ thì giá nhà tăng bao nhiêu*), ta khai triển đại số:

$$\hat{y} = \sum_{j=1}^{n} w_{\text{norm}, j} \frac{x_j - \mu_j}{\sigma_j} + b_{\text{norm}} = \sum_{j=1}^{n} \underbrace{\left(\frac{w_{\text{norm}, j}}{\sigma_j}\right)}_{w_{\text{gốc}, j}} x_j + \underbrace{\left(b_{\text{norm}} - \sum_{j=1}^{n} \frac{w_{\text{norm}, j} \mu_j}{\sigma_j}\right)}_{b_{\text{gốc}}}$$

Công thức này được cài đặt trực tiếp trong hàm `quy_doi_trong_so_ve_thang_do_goc`.

---

## 3. Giải thích từng phần trong code `hoiquy_dabien.py`

1. **`X_TOAN_BO` và `y_TOAN_BO`**: 25 mẫu nhà với 3 cột đặc trưng (`[Diện tích, Số phòng ngủ, Khoảng cách TT]`) và vector giá nhà `y`.
2. **`chuan_hoa_train(X_train)` & `ap_dung_chuan_hoa(X, mu, sigma)`**:
   - Thực hiện chuẩn hóa Z-score theo từng cột (`axis=0`) và lưu lại `mu, sigma` của tập Train để dùng nhất quán cho Test và dữ liệu dự đoán mới.
3. **`du_doan(X, w, b)`**: Vector hóa hoàn toàn bằng `X @ w + b`.
4. **`tinh_gradient(X, y, w, b)`**: Tính `dj_dw = (X.T @ sai_so) / m` trả về vector gradient 3 phần tử cùng lúc.
5. **`huan_luyen_gradient_descent(...)`**:
   - Khởi tạo `w = [0, 0, 0]`, `b = 0.0`.
   - Học với `learning_rate = 0.1` trong `5000` bước.
   - Lưu ý thú vị trong quá trình học: `b` hội tụ cực nhanh về `5.7410` (chính là giá trị trung bình giá nhà tập Train vì trung bình của `X_norm` bằng $0$!), còn `w_1` và `w_2` tiếp tục tinh chỉnh dần do diện tích và số phòng ngủ có tương quan thuận với nhau (nhà lớn thường có nhiều phòng ngủ hơn).
6. **Kiểm chứng với Normal Equation**:
   - Dùng công thức nghiệm giải tích đóng (Closed-form Normal Equation) trên ma trận mở rộng $[X, \mathbf{1}]$:
     $$\theta^* = (X_{\text{aug}}^T X_{\text{aug}})^+ X_{\text{aug}}^T y$$
   - Kết quả Gradient Descent quy đổi về đơn vị gốc trùng khớp từng chữ số với Normal Equation!

---

## 4. Kết quả thực nghiệm khi chạy `python hoiquy_dabien.py`

- **Thống kê chuẩn hóa trên 20 mẫu Train**:
  - Diện tích: `mean = 90.05`, `std = 33.32`
  - Số phòng ngủ: `mean = 3.05`, `std = 1.28`
  - Khoảng cách TT: `mean = 5.75`, `std = 2.49`
- **Quá trình giảm Loss**:
  - Vòng lặp `1`: `Loss = 14.973228`
  - Vòng lặp `500`: `Loss = 0.001116`
  - Vòng lặp `2500`: `Loss = 0.000237` (đã tiệm cận hội tụ)
  - Vòng lặp `5000`: `Loss = 0.000237`, `w_norm = [1.66, 0.452, -0.413]`, `b_norm = 5.7410`
- **Phương trình quy đổi về đơn vị gốc**:
  $$\text{Giá nhà} = 0.0498 \times \text{Diện tích} + 0.3522 \times \text{Phòng ngủ} - 0.1659 \times \text{Khoảng cách} + 1.1334$$
  *(Khớp 100% với Normal Equation: `w_exact = [0.0498, 0.3522, -0.1659], b_exact = 1.1334`.)*
- **Ý nghĩa dấu của trọng số**:
  - `w_1 = +0.0498`: Diện tích càng rộng giá càng tăng (+49.8 triệu VNĐ/m²).
  - `w_2 = +0.3522`: Thêm 1 phòng ngủ giá tăng ~0.352 tỷ VNĐ (khi giữ nguyên diện tích và khoảng cách).
  - `w_3 = -0.1659`: Càng xa trung tâm (+1 km), giá nhà càng giảm (~0.166 tỷ VNĐ).
- **Chỉ số đánh giá**:
  - Tập Train: `RMSE = 0.02179`, `MAE = 0.01644`, `R2 = 0.99992`
  - Tập Test: `RMSE = 0.02788`, `MAE = 0.01898`, `R2 = 0.99934`

---

## 5. Câu hỏi tự kiểm tra (Đảm bảo nắm 100% bài học)

1. Trong `hoiquy_dabien.py`, chuyện gì sẽ xảy ra khi dự đoán giá một căn nhà mới (`[70.0, 2, 4.0]`) nếu bạn **quên** gọi `ap_dung_chuan_hoa` trước khi nhân với `w_norm`?
2. Tại sao không tính `mean` và `std` trên toàn bộ `X_TOAN_BO` (25 mẫu) trước khi chia Train/Test?
3. Nhìn vào vector `w_norm = [1.66, 0.452, -0.413]` trên dữ liệu đã chuẩn hóa, trọng số nào có ảnh hưởng tương đối mạnh nhất lên giá nhà trong tập dữ liệu này? Tại sao không nên so sánh trực tiếp độ lớn của `w_goc = [0.0498, 0.3522, -0.1659]` để kết luận yếu tố nào quan trọng hơn?
4. Trong quá trình chạy, bạn thấy tại vòng lặp `1000` thì `Loss` đã khá nhỏ (`0.000327`), nhưng phải tới vòng `3000+` thì `w_1` và `w_2` mới ổn định hẳn (`1.66` và `0.452`). Nguyên nhân toán học nào liên quan đến tương quan giữa *Diện tích* và *Số phòng ngủ* gây ra điều này?
5. Khi nào nên dùng **Gradient Descent** thay cho **Normal Equation** $(X^T X)^{-1} X^T y$? *(Gợi ý: nghĩ về số lượng đặc trưng $n$ lên tới $10{,}000$ hoặc $100{,}000$.)*
