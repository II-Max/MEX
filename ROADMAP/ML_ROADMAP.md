# 🧠 ROADMAP MACHINE LEARNING TOÀN DIỆN
### Từ Nền Tảng → Cổ Điển → Deep Learning → Chuyên Sâu → Production

> [!NOTE]
> Roadmap này được thiết kế theo **6 giai đoạn chính**, mỗi giai đoạn gồm lý thuyết, thực hành, và dự án thực tế. Thời gian ước tính: **12–18 tháng** cho người học toàn thời gian, **18–30 tháng** cho người học bán thời gian.

---

## 📋 Tổng Quan Lộ Trình

```mermaid
flowchart LR
    A["🔢 Phase 1\nNền Tảng\nToán & Lập Trình"] --> B["📊 Phase 2\nML Cổ Điển\nSupervised &\nUnsupervised"]
    B --> C["🧬 Phase 3\nDeep Learning\nCNN, RNN,\nTransformer"]
    C --> D["🎯 Phase 4\nChuyên Sâu\nNLP, CV, RL,\nGenAI"]
    D --> E["⚙️ Phase 5\nMLOps &\nProduction"]
    E --> F["🔬 Phase 6\nNghiên Cứu\n& Đổi Mới"]

    style A fill:#4CAF50,color:#fff
    style B fill:#2196F3,color:#fff
    style C fill:#FF9800,color:#fff
    style D fill:#9C27B0,color:#fff
    style E fill:#F44336,color:#fff
    style F fill:#607D8B,color:#fff
```

---

## ⏱️ Tổng Quan Thời Gian

| Phase | Chủ Đề | Thời Gian | Prerequisite |
|:---:|---|:---:|---|
| 1 | Nền tảng Toán, Lập trình & Dữ liệu | 2–3 tháng | Không |
| 2 | Machine Learning Cổ Điển | 2–3 tháng | Phase 1 |
| 3 | Deep Learning | 2–3 tháng | Phase 2 |
| 4 | Lĩnh vực Chuyên sâu | 3–4 tháng | Phase 3 |
| 5 | MLOps & Production | 2–3 tháng | Phase 2+ |
| 6 | Nghiên cứu & Đổi mới | Liên tục | Phase 4+ |

---

# 🔢 PHASE 1 — NỀN TẢNG (2–3 tháng)

> *"Không có nền tảng toán và lập trình vững, mọi kiến thức ML đều xây trên cát."*

## 1.1 Toán Học Cho Machine Learning

### 1.1.1 Đại Số Tuyến Tính (Linear Algebra)

| Chủ đề | Mức độ | Ứng dụng trong ML |
|---|:---:|---|
| Vector, Ma trận, Tensor | ⭐ Cốt lõi | Biểu diễn dữ liệu, trọng số mô hình |
| Phép nhân ma trận, Dot product | ⭐ Cốt lõi | Forward/backward pass trong neural network |
| Nghịch đảo, Chuyển vị ma trận | ⭐ Cốt lõi | Giải hệ phương trình, least squares |
| Eigenvalues & Eigenvectors | ⭐ Cốt lõi | PCA, spectral clustering, PageRank |
| Phân tích SVD (Singular Value Decomposition) | 🔥 Quan trọng | Giảm chiều, recommendation systems |
| Chuẩn vector (Norms): L1, L2, Frobenius | 🔥 Quan trọng | Regularization (Lasso, Ridge) |
| Không gian vector, cơ sở, hạng ma trận | 📘 Nền tảng | Hiểu feature space, rank-deficient data |

**📚 Tài liệu đề xuất:**
- *Linear Algebra and Its Applications* — Gilbert Strang
- MIT OCW 18.06 (miễn phí trên YouTube)
- 3Blue1Brown — *Essence of Linear Algebra* (video trực quan)

### 1.1.2 Giải Tích (Calculus)

| Chủ đề | Mức độ | Ứng dụng trong ML |
|---|:---:|---|
| Đạo hàm, đạo hàm riêng | ⭐ Cốt lõi | Gradient descent, backpropagation |
| Chain rule (Quy tắc chuỗi) | ⭐ Cốt lõi | Backpropagation qua mạng sâu |
| Gradient, Jacobian, Hessian | ⭐ Cốt lõi | Tối ưu hóa, Newton's method |
| Tích phân cơ bản | 📘 Nền tảng | Xác suất liên tục, tính kỳ vọng |
| Chuỗi Taylor | 📘 Nền tảng | Xấp xỉ hàm, hiểu activation functions |
| Tối ưu có ràng buộc (Lagrange multipliers) | 🔥 Quan trọng | SVM, constrained optimization |

**📚 Tài liệu đề xuất:**
- *Calculus: Early Transcendentals* — James Stewart
- Khan Academy Calculus (miễn phí)

### 1.1.3 Xác Suất & Thống Kê (Probability & Statistics)

| Chủ đề | Mức độ | Ứng dụng trong ML |
|---|:---:|---|
| Xác suất cơ bản, xác suất có điều kiện | ⭐ Cốt lõi | Naive Bayes, Bayesian inference |
| Định lý Bayes | ⭐ Cốt lõi | Bayesian ML, MAP estimation |
| Phân phối: Bernoulli, Gaussian, Poisson, Multinomial | ⭐ Cốt lõi | Generative models, likelihood |
| Kỳ vọng, Phương sai, Hiệp phương sai | ⭐ Cốt lõi | Feature analysis, PCA |
| MLE (Maximum Likelihood Estimation) | ⭐ Cốt lõi | Ước lượng tham số mô hình |
| MAP (Maximum A Posteriori) | 🔥 Quan trọng | Bayesian regularization |
| Hypothesis testing, p-value, confidence interval | 🔥 Quan trọng | A/B testing, model evaluation |
| Information theory: Entropy, KL Divergence, Cross-entropy | 🔥 Quan trọng | Loss functions, VAE, GAN |

**📚 Tài liệu đề xuất:**
- *Probability and Statistics for Engineers and Scientists* — Walpole
- *Think Stats / Think Bayes* — Allen Downey (miễn phí online)
- StatQuest with Josh Starmer (YouTube — rất trực quan)

### 1.1.4 Tối Ưu Hóa (Optimization)

| Chủ đề | Mức độ | Ứng dụng trong ML |
|---|:---:|---|
| Gradient Descent (Batch, Mini-batch, Stochastic) | ⭐ Cốt lõi | Training mọi mô hình ML/DL |
| Learning rate, convergence | ⭐ Cốt lõi | Hyperparameter tuning |
| Convex vs Non-convex optimization | 🔥 Quan trọng | Hiểu landscape của loss function |
| Momentum, Adam, RMSProp, AdaGrad | 🔥 Quan trọng | Optimizer cho deep learning |
| Learning rate scheduling (cosine, step, warmup) | 🔥 Quan trọng | Training strategies |

---

## 1.2 Lập Trình & Công Cụ

### 1.2.1 Python cho Data Science

```
Lộ trình Python:
├── Cơ bản: syntax, data types, functions, OOP
├── NumPy: vector/matrix operations, broadcasting
├── Pandas: DataFrame, data cleaning, groupby, merge
├── Matplotlib / Seaborn: visualization
├── Scikit-learn: ML pipeline chuẩn
└── Jupyter Notebook / Lab: interactive development
```

### 1.2.2 Công Cụ Phát Triển

| Công cụ | Mục đích | Mức độ |
|---|---|:---:|
| Git & GitHub | Version control | ⭐ Cốt lõi |
| VS Code / PyCharm | IDE | ⭐ Cốt lõi |
| Jupyter Notebook/Lab | Prototyping & EDA | ⭐ Cốt lõi |
| Linux/Terminal cơ bản | Server, cloud | 🔥 Quan trọng |
| Docker cơ bản | Containerization | 📘 Nền tảng |
| Virtual environments (venv, conda) | Quản lý dependencies | ⭐ Cốt lõi |

---

## 1.3 Nền Tảng Dữ Liệu

### 1.3.1 Xử Lý & Phân Tích Dữ Liệu (EDA)

| Kỹ năng | Chi tiết |
|---|---|
| Data Loading | CSV, JSON, Parquet, SQL, API |
| Data Cleaning | Missing values, outliers, duplicates |
| Feature Engineering | Encoding (One-hot, Label, Target), scaling (StandardScaler, MinMaxScaler), binning |
| EDA (Exploratory Data Analysis) | Distribution analysis, correlation matrix, pair plots |
| Data Visualization | Histograms, box plots, scatter plots, heatmaps |

### 1.3.2 SQL Cơ Bản

- SELECT, WHERE, JOIN, GROUP BY, HAVING
- Window functions (RANK, ROW_NUMBER, LAG/LEAD)
- Subqueries, CTEs

> [!TIP]
> **Dự án Phase 1:** Phân tích dataset Titanic hoặc House Prices trên Kaggle — thực hiện đầy đủ EDA, feature engineering, visualization và viết báo cáo.

---

# 📊 PHASE 2 — MACHINE LEARNING CỔ ĐIỂN (2–3 tháng)

## 2.1 Tổng Quan Các Dạng Bài Toán ML

```mermaid
flowchart TD
    ML["Machine Learning"] --> SL["Supervised Learning\n(Học có giám sát)"]
    ML --> UL["Unsupervised Learning\n(Học không giám sát)"]
    ML --> SSL["Semi-Supervised\nLearning"]
    ML --> RL_intro["Reinforcement Learning\n(Học tăng cường)"]

    SL --> CLS["Classification\n(Phân loại)"]
    SL --> REG["Regression\n(Hồi quy)"]

    UL --> CLUST["Clustering\n(Phân cụm)"]
    UL --> DIM["Dimensionality\nReduction\n(Giảm chiều)"]
    UL --> ANOM["Anomaly\nDetection"]
    UL --> ASSOC["Association\nRules"]

    style ML fill:#E91E63,color:#fff
    style SL fill:#2196F3,color:#fff
    style UL fill:#4CAF50,color:#fff
    style SSL fill:#FF9800,color:#fff
    style RL_intro fill:#9C27B0,color:#fff
```

---

## 2.2 Supervised Learning — Regression

### 2.2.1 Các Thuật Toán Hồi Quy

| Thuật toán | Độ phức tạp | Ưu điểm | Nhược điểm | Khi nào dùng |
|---|:---:|---|---|---|
| **Linear Regression** | Thấp | Đơn giản, interpretable, nhanh | Chỉ quan hệ tuyến tính | Baseline, quan hệ tuyến tính |
| **Polynomial Regression** | Trung bình | Bắt quan hệ phi tuyến | Dễ overfit bậc cao | Quan hệ phi tuyến đơn giản |
| **Ridge Regression (L2)** | Thấp | Chống overfit, ổn định | Không loại bỏ feature | Multicollinearity |
| **Lasso Regression (L1)** | Thấp | Feature selection tự động | Không ổn định với correlated features | Feature selection |
| **Elastic Net** | Thấp | Kết hợp L1+L2 | Thêm hyperparameter | Nhiều features tương quan |
| **Decision Tree Regressor** | Trung bình | Non-linear, interpretable | Overfit dễ | Dữ liệu non-linear, mixed types |
| **Random Forest Regressor** | Cao | Robust, ít overfit | Chậm, không interpretable | General purpose, tabular data |
| **Gradient Boosting (XGBoost, LightGBM, CatBoost)** | Cao | SOTA cho tabular data | Cần tuning kỹ | Competition, production tabular |
| **SVR (Support Vector Regression)** | Cao | Robust với outliers | Chậm trên large data | Small-medium dataset |
| **KNN Regressor** | Thấp–TB | Non-parametric, đơn giản | Chậm prediction, curse of dim. | Small dataset, local patterns |

### 2.2.2 Kiến Thức Cần Nắm Vững

- **Bias-Variance Tradeoff**: Underfitting vs Overfitting
- **Regularization**: L1 (Lasso), L2 (Ridge), Elastic Net — tại sao và khi nào dùng
- **Evaluation Metrics**: MSE, RMSE, MAE, MAPE, R² Score, Adjusted R²
- **Cross-Validation**: K-Fold, Stratified K-Fold, Leave-One-Out
- **Feature Importance**: Permutation importance, SHAP values

---

## 2.3 Supervised Learning — Classification

### 2.3.1 Các Thuật Toán Phân Loại

| Thuật toán | Ưu điểm | Nhược điểm | Use Case Tiêu Biểu |
|---|---|---|---|
| **Logistic Regression** | Nhanh, interpretable, probabilistic | Chỉ linear boundary | Spam detection, credit scoring |
| **Naive Bayes** (Gaussian, Multinomial, Bernoulli) | Rất nhanh, ít data cũng OK | Giả định independence | Text classification, spam |
| **K-Nearest Neighbors (KNN)** | Đơn giản, non-parametric | Chậm, curse of dimensionality | Recommendation, small dataset |
| **Support Vector Machine (SVM)** | Mạnh với high-dim, kernel trick | Chậm trên large data | Image classification, text |
| **Decision Tree** | Interpretable, không cần scaling | Overfit dễ | Rule-based decisions |
| **Random Forest** | Robust, feature importance | Black-box, chậm | General classification |
| **Gradient Boosting** (XGBoost, LightGBM, CatBoost) | SOTA tabular, flexible | Cần tuning | Kaggle, production |
| **Stacking / Blending** | Kết hợp sức mạnh nhiều model | Phức tạp, overfit | Competition, ensemble |

### 2.3.2 Phân Loại Nâng Cao

| Chủ đề | Chi tiết |
|---|---|
| **Multi-class Classification** | One-vs-Rest (OvR), One-vs-One (OvO), softmax |
| **Multi-label Classification** | Binary Relevance, Classifier Chain, Label Powerset |
| **Imbalanced Classes** | SMOTE, ADASYN, class weights, Focal Loss, undersampling |
| **Evaluation Metrics** | Accuracy, Precision, Recall, F1, AUC-ROC, AUC-PR, Cohen's Kappa, MCC |
| **Confusion Matrix** | TP, TN, FP, FN — phân tích chi tiết |
| **Threshold Tuning** | Precision-Recall curve, ROC curve, optimal threshold |
| **Calibration** | Platt Scaling, Isotonic Regression — reliability diagram |

---

## 2.4 Unsupervised Learning

### 2.4.1 Clustering (Phân Cụm)

| Thuật toán | Loại | Ưu điểm | Nhược điểm |
|---|---|---|---|
| **K-Means** | Centroid-based | Nhanh, scalable | Cần biết K, chỉ spherical clusters |
| **K-Means++** | Centroid-based | Init tốt hơn K-Means | Vẫn cần biết K |
| **Mini-Batch K-Means** | Centroid-based | Nhanh hơn K-Means trên big data | Kém chính xác hơn một chút |
| **DBSCAN** | Density-based | Tìm arbitrary shapes, phát hiện outliers | Khó với varying density |
| **HDBSCAN** | Density-based | Tự chọn clusters, robust | Chậm hơn DBSCAN |
| **Agglomerative Clustering** | Hierarchical | Dendrogram, không cần K | Chậm O(n³) |
| **Gaussian Mixture Models (GMM)** | Distribution-based | Soft clustering, flexible shapes | Cần biết K, sensitive init |
| **Spectral Clustering** | Graph-based | Non-convex clusters | Chậm, cần K |
| **Mean Shift** | Density-based | Không cần K | Chậm, bandwidth sensitive |

**Chọn số cluster:**
- Elbow Method (Inertia)
- Silhouette Score
- Gap Statistic
- Davies-Bouldin Index
- Calinski-Harabasz Index

### 2.4.2 Dimensionality Reduction (Giảm Chiều)

| Thuật toán | Loại | Ứng dụng |
|---|---|---|
| **PCA** (Principal Component Analysis) | Linear | Feature reduction, visualization |
| **t-SNE** | Non-linear | Visualization 2D/3D |
| **UMAP** | Non-linear | Visualization, preserves global structure |
| **LDA** (Linear Discriminant Analysis) | Supervised | Classification + reduction |
| **Kernel PCA** | Non-linear | Non-linear feature reduction |
| **Autoencoders** | Neural | Learned representations |
| **ICA** (Independent Component Analysis) | Linear | Signal separation |
| **NMF** (Non-negative Matrix Factorization) | Linear | Topic modeling, image decomposition |

### 2.4.3 Anomaly Detection

| Thuật toán | Loại | Use Case |
|---|---|---|
| **Isolation Forest** | Tree-based | Fraud detection, outlier detection |
| **One-Class SVM** | Boundary-based | Novelty detection |
| **Local Outlier Factor (LOF)** | Density-based | Spatial outlier detection |
| **Autoencoder-based** | Neural | Complex pattern anomalies |
| **Statistical methods** (Z-score, IQR) | Statistical | Simple univariate outliers |
| **DBSCAN** (noise points) | Density-based | Cluster + outlier detection |

### 2.4.4 Association Rules

| Thuật toán | Mô tả |
|---|---|
| **Apriori** | Tìm frequent itemsets theo support/confidence |
| **FP-Growth** | Nhanh hơn Apriori, dùng FP-tree |
| **ECLAT** | Dùng intersection, nhanh trên sparse data |

---

## 2.5 Ensemble Methods (Phương Pháp Kết Hợp)

```mermaid
flowchart TD
    ENS["Ensemble Methods"] --> BAG["Bagging\n(Bootstrap Aggregating)"]
    ENS --> BOOST["Boosting"]
    ENS --> STACK["Stacking"]
    ENS --> VOTE["Voting"]

    BAG --> RF["Random Forest"]
    BAG --> ETREE["Extra Trees"]

    BOOST --> ADA["AdaBoost"]
    BOOST --> GB["Gradient Boosting"]
    BOOST --> XGB["XGBoost"]
    BOOST --> LGB["LightGBM"]
    BOOST --> CAT["CatBoost"]

    STACK --> META["Meta-learner\n(Logistic Reg,\nNeural Net)"]
    VOTE --> HARD["Hard Voting"]
    VOTE --> SOFT["Soft Voting"]

    style ENS fill:#E91E63,color:#fff
    style BAG fill:#2196F3,color:#fff
    style BOOST fill:#4CAF50,color:#fff
    style STACK fill:#FF9800,color:#fff
    style VOTE fill:#9C27B0,color:#fff
```

### Deep Dive: Gradient Boosting Family

| Framework | Ưu điểm nổi bật | Khi nào dùng |
|---|---|---|
| **XGBoost** | Regularization tốt, parallel | General purpose, competition |
| **LightGBM** | Nhanh nhất, histogram-based, leaf-wise | Large dataset, nhanh |
| **CatBoost** | Handle categorical tốt nhất, ordered boosting | Nhiều categorical features |

---

## 2.6 Model Selection & Evaluation Framework

### Pipeline Hoàn Chỉnh

```
1. Problem Definition → Classification / Regression / Clustering?
2. Data Collection → Sources, APIs, Web scraping
3. EDA → Understand distributions, correlations, outliers
4. Data Preprocessing → Clean, encode, scale, handle missing
5. Feature Engineering → Create, select, transform features
6. Feature Selection → Filter, Wrapper, Embedded methods
7. Model Selection → Baseline → Multiple candidates → Compare
8. Hyperparameter Tuning → GridSearchCV, RandomizedSearchCV, Optuna, Bayesian
9. Model Evaluation → Cross-validation, learning curves, metrics
10. Model Interpretation → SHAP, LIME, feature importance
11. Final Model → Retrain on full data, save pipeline
```

### Feature Selection Methods

| Phương pháp | Loại | Ví dụ |
|---|---|---|
| **Variance Threshold** | Filter | Loại features ít biến đổi |
| **Correlation-based** | Filter | Loại features tương quan cao |
| **Chi-Square / ANOVA** | Filter | Statistical tests |
| **Mutual Information** | Filter | Non-linear dependencies |
| **RFE** (Recursive Feature Elimination) | Wrapper | Loại dần features kém |
| **Forward/Backward Selection** | Wrapper | Thêm/bớt dần features |
| **L1 Regularization** | Embedded | Lasso tự zero-out features |
| **Tree-based Importance** | Embedded | Gini / permutation importance |
| **Boruta** | Wrapper | Shadow features comparison |

> [!TIP]
> **Dự án Phase 2:**
> 1. **Regression**: Dự đoán giá nhà (Kaggle House Prices) — full pipeline
> 2. **Classification**: Phát hiện gian lận thẻ tín dụng (imbalanced data)
> 3. **Clustering**: Phân khúc khách hàng (Customer Segmentation)
> 4. **Ensemble**: Tham gia 1 cuộc thi Kaggle tabular

---

# 🧬 PHASE 3 — DEEP LEARNING (2–3 tháng)

## 3.1 Neural Network Cơ Bản

### 3.1.1 Kiến Trúc & Khái Niệm Nền Tảng

| Chủ đề | Chi tiết |
|---|---|
| **Perceptron** | Đơn vị cơ bản nhất, linear classifier |
| **Multi-Layer Perceptron (MLP)** | Fully connected layers, universal approximator |
| **Forward Pass** | Input → Hidden → Output, matrix multiplication |
| **Activation Functions** | ReLU, Sigmoid, Tanh, Leaky ReLU, GELU, Swish, Mish |
| **Loss Functions** | MSE, Cross-Entropy, Binary CE, Focal Loss, Huber |
| **Backpropagation** | Chain rule, gradient computation qua toàn mạng |
| **Weight Initialization** | Xavier/Glorot, He/Kaiming, Orthogonal |

### 3.1.2 Training Deep Networks — Các Vấn Đề & Giải Pháp

| Vấn đề | Giải pháp |
|---|---|
| **Vanishing Gradient** | ReLU, Residual connections, proper init, Batch Norm |
| **Exploding Gradient** | Gradient clipping, proper init, Batch Norm |
| **Overfitting** | Dropout, L2 reg, Data augmentation, Early stopping |
| **Slow Convergence** | Adam optimizer, Learning rate warmup, Batch Norm |
| **Internal Covariate Shift** | Batch Normalization, Layer Normalization |
| **Dead Neurons** | Leaky ReLU, PReLU, weight init |

### 3.1.3 Regularization trong Deep Learning

| Kỹ thuật | Mô tả |
|---|---|
| **Dropout** | Random zero-out neurons, rate 0.1–0.5 |
| **DropConnect** | Random zero-out weights |
| **Batch Normalization** | Normalize activations per batch |
| **Layer Normalization** | Normalize per sample (dùng trong Transformer) |
| **Weight Decay (L2)** | Penalize large weights |
| **Data Augmentation** | Tạo thêm data biến đổi |
| **Label Smoothing** | Soft targets thay vì hard 0/1 |
| **Mixup / CutMix** | Trộn samples/labels |
| **Early Stopping** | Dừng khi val loss tăng |
| **Stochastic Depth** | Random drop layers trong training |

---

## 3.2 Convolutional Neural Networks (CNN)

### 3.2.1 Kiến Trúc CNN

```mermaid
flowchart LR
    I["Input\nImage"] --> C1["Conv Layer\n+ ReLU"]
    C1 --> P1["Pooling\n(Max/Avg)"]
    P1 --> C2["Conv Layer\n+ ReLU"]
    C2 --> P2["Pooling"]
    P2 --> F["Flatten"]
    F --> FC["Fully\nConnected"]
    FC --> O["Output\n(Softmax)"]

    style I fill:#E3F2FD
    style C1 fill:#2196F3,color:#fff
    style C2 fill:#2196F3,color:#fff
    style P1 fill:#4CAF50,color:#fff
    style P2 fill:#4CAF50,color:#fff
    style FC fill:#FF9800,color:#fff
    style O fill:#F44336,color:#fff
```

### 3.2.2 Các Khái Niệm CNN

| Khái niệm | Mô tả |
|---|---|
| **Convolution** | Sliding filter/kernel, feature extraction |
| **Stride** | Bước nhảy của filter |
| **Padding** | Same (giữ size) vs Valid (không pad) |
| **Pooling** | Max Pooling, Average Pooling — downsampling |
| **Receptive Field** | Vùng input ảnh hưởng tới 1 neuron |
| **Feature Map** | Output sau convolution |
| **1×1 Convolution** | Channel mixing, dimensionality reduction |
| **Depthwise Separable Conv** | Hiệu quả hơn standard conv (MobileNet) |
| **Dilated/Atrous Convolution** | Tăng receptive field không tăng params |
| **Deformable Convolution** | Adaptive receptive field |

### 3.2.3 Tiến Hóa Kiến Trúc CNN

| Kiến trúc | Năm | Đổi mới chính | Params |
|---|:---:|---|---|
| **LeNet-5** | 1998 | CNN đầu tiên thực dụng | 60K |
| **AlexNet** | 2012 | ReLU, Dropout, GPU training | 60M |
| **VGGNet** (16/19) | 2014 | 3×3 filters xuyên suốt | 138M |
| **GoogLeNet/Inception** | 2014 | Inception module, 1×1 conv | 7M |
| **ResNet** | 2015 | Residual connections (skip) | 25M (50) |
| **DenseNet** | 2017 | Dense connections | 8M |
| **MobileNet** | 2017 | Depthwise separable conv | 3M |
| **EfficientNet** | 2019 | Compound scaling | 5–66M |
| **ConvNeXt** | 2022 | Modernized CNN, competitive với ViT | 29–350M |

---

## 3.3 Recurrent Neural Networks (RNN)

### 3.3.1 Kiến Trúc RNN

| Kiến trúc | Mô tả | Ưu/Nhược |
|---|---|---|
| **Vanilla RNN** | Hidden state truyền qua thời gian | Vanishing gradient, short memory |
| **LSTM** | Forget/Input/Output gates, cell state | Long-term dependencies, chậm |
| **GRU** | Update/Reset gates, đơn giản hơn LSTM | Gần như LSTM, nhanh hơn |
| **Bidirectional RNN** | Forward + Backward pass | Cần full sequence |
| **Deep RNN** | Stacked RNN layers | More capacity |
| **Seq2Seq** | Encoder-Decoder RNN | Machine translation |
| **Attention + RNN** | Weighted focus trên input | Pre-Transformer NLP |

### 3.3.2 Các Dạng Sequence

| Dạng | Input → Output | Ví dụ |
|---|---|---|
| **One-to-One** | 1 → 1 | Image classification |
| **One-to-Many** | 1 → Sequence | Image captioning |
| **Many-to-One** | Sequence → 1 | Sentiment analysis |
| **Many-to-Many** (same length) | Sequence → Sequence | POS tagging |
| **Many-to-Many** (different) | Sequence → Sequence | Translation |

---

## 3.4 Transformer Architecture

> [!IMPORTANT]
> Transformer là kiến trúc nền tảng của hầu hết mô hình AI hiện đại (GPT, BERT, ViT, Whisper, DALL-E, v.v.). Hiểu sâu Transformer là **bắt buộc**.

### 3.4.1 Cấu Trúc Transformer

```mermaid
flowchart TD
    subgraph Encoder["Encoder (N layers)"]
        E_SA["Multi-Head\nSelf-Attention"]
        E_AN1["Add & Norm"]
        E_FF["Feed-Forward\nNetwork"]
        E_AN2["Add & Norm"]
        E_SA --> E_AN1 --> E_FF --> E_AN2
    end

    subgraph Decoder["Decoder (N layers)"]
        D_MSA["Masked Multi-Head\nSelf-Attention"]
        D_AN1["Add & Norm"]
        D_CA["Cross-Attention\n(Encoder-Decoder)"]
        D_AN2["Add & Norm"]
        D_FF["Feed-Forward\nNetwork"]
        D_AN3["Add & Norm"]
        D_MSA --> D_AN1 --> D_CA --> D_AN2 --> D_FF --> D_AN3
    end

    INPUT["Input\nEmbedding\n+ Positional\nEncoding"] --> Encoder
    Encoder --> Decoder
    TARGET["Target\nEmbedding\n+ Positional\nEncoding"] --> Decoder
    Decoder --> LINEAR["Linear + Softmax"]

    style Encoder fill:#E3F2FD
    style Decoder fill:#FFF3E0
```

### 3.4.2 Các Thành Phần Chính

| Thành phần | Mô tả | Vai trò |
|---|---|---|
| **Self-Attention** | Q, K, V = input × W_q, W_k, W_v | Mỗi token "nhìn" mọi token khác |
| **Scaled Dot-Product Attention** | softmax(QK^T / √d_k) × V | Tính attention scores |
| **Multi-Head Attention** | Nhiều attention heads song song | Capture nhiều patterns |
| **Positional Encoding** | Sin/cos hoặc learned embeddings | Vị trí token trong sequence |
| **Feed-Forward Network** | 2 linear layers + activation | Non-linear transformation |
| **Layer Normalization** | Normalize per token | Ổn định training |
| **Residual Connection** | x + sublayer(x) | Gradient flow |
| **Causal Mask** | Mask future tokens trong decoder | Autoregressive generation |

### 3.4.3 Attention Variants

| Variant | Complexity | Mô tả |
|---|---|---|
| **Full Attention** | O(n²) | Standard, chính xác nhất |
| **Sparse Attention** | O(n√n) | Fixed patterns (GPT-3) |
| **Linear Attention** | O(n) | Kernel approximation |
| **Flash Attention** | O(n²) time, O(n) memory | IO-aware exact attention |
| **Multi-Query Attention (MQA)** | Shared K,V | Nhanh inference |
| **Grouped-Query Attention (GQA)** | Groups of K,V | Balance MQA và MHA |
| **Sliding Window Attention** | O(n×w) | Local attention (Mistral) |
| **Ring Attention** | Distributed | Sequence parallelism |

---

## 3.5 Frameworks Deep Learning

| Framework | Ưu điểm | Ecosystem |
|---|---|---|
| **PyTorch** | Dynamic graph, Pythonic, nghiên cứu | torchvision, torchaudio, HuggingFace |
| **TensorFlow / Keras** | Production-ready, TFLite, TF Serving | TF Hub, TF Extended (TFX) |
| **JAX** | Functional, XLA, vmap/jit/grad | Flax, Haiku, Optax |

> [!TIP]
> **Dự án Phase 3:**
> 1. **CNN**: Xây image classifier (CIFAR-10/100) từ scratch + fine-tune pretrained ResNet
> 2. **RNN/LSTM**: Sentiment analysis trên IMDB reviews
> 3. **Transformer**: Implement Transformer từ scratch theo paper "Attention is All You Need"
> 4. **Transfer Learning**: Fine-tune ViT trên custom dataset

---

# 🎯 PHASE 4 — LĨNH VỰC CHUYÊN SÂU (3–4 tháng)

> Chọn **ít nhất 1-2 lĩnh vực** để chuyên sâu.

## 4.1 Natural Language Processing (NLP)

### 4.1.1 Lộ Trình NLP

```mermaid
flowchart LR
    A["Text\nPreprocessing"] --> B["Word\nEmbeddings"]
    B --> C["RNN/LSTM\nfor NLP"]
    C --> D["Transformer\nModels"]
    D --> E["Large Language\nModels"]
    E --> F["Agents &\nRAG"]

    style A fill:#E3F2FD
    style B fill:#BBDEFB
    style C fill:#90CAF9
    style D fill:#64B5F6
    style E fill:#42A5F5,color:#fff
    style F fill:#1E88E5,color:#fff
```

### 4.1.2 NLP Cơ Bản → Nâng Cao

| Cấp độ | Chủ đề |
|---|---|
| **Cơ bản** | Tokenization (word, subword, BPE, WordPiece, SentencePiece), Stemming, Lemmatization, Stop words, POS Tagging, NER |
| **Embeddings** | Word2Vec (CBOW, Skip-gram), GloVe, FastText, ELMo |
| **Transformer NLP** | BERT, GPT, RoBERTa, XLNet, ALBERT, DistilBERT, DeBERTa, T5, BART |
| **Tasks** | Text Classification, NER, Question Answering, Summarization, Machine Translation, Semantic Similarity |
| **LLM** | GPT-4, Gemini, Claude, LLaMA, Mistral — Fine-tuning (LoRA, QLoRA), RLHF, DPO |
| **Advanced** | Retrieval-Augmented Generation (RAG), AI Agents, Tool Use, Function Calling, Multi-modal LLM |

### 4.1.3 LLM Fine-tuning Techniques

| Kỹ thuật | Mô tả | Khi nào dùng |
|---|---|---|
| **Full Fine-tuning** | Update tất cả weights | Có nhiều data + compute |
| **LoRA** | Low-rank adaptation matrices | Tiết kiệm memory |
| **QLoRA** | LoRA + 4-bit quantization | Consumer GPUs |
| **Prefix Tuning** | Trainable prefix tokens | Nhẹ, nhiều tasks |
| **Prompt Tuning** | Trainable soft prompts | Rất nhẹ |
| **Adapter Layers** | Insert small trainable modules | Modular fine-tuning |
| **RLHF** | Reinforcement Learning from Human Feedback | Alignment |
| **DPO** | Direct Preference Optimization | Simpler than RLHF |
| **ORPO** | Odds Ratio Preference Optimization | Mới, hiệu quả |

---

## 4.2 Computer Vision (CV)

### 4.2.1 Các Bài Toán CV

| Bài toán | Mô tả | Models |
|---|---|---|
| **Image Classification** | Phân loại ảnh | ResNet, EfficientNet, ViT |
| **Object Detection** | Vị trí + loại object | YOLO (v5→v11), DETR, Faster R-CNN |
| **Semantic Segmentation** | Phân loại từng pixel | U-Net, DeepLab, SegFormer |
| **Instance Segmentation** | Phân biệt từng object | Mask R-CNN, SAM |
| **Panoptic Segmentation** | Semantic + Instance | Panoptic FPN, Mask2Former |
| **Pose Estimation** | Keypoints cơ thể | OpenPose, MediaPipe, ViTPose |
| **Image Generation** | Tạo ảnh mới | Diffusion Models, GAN |
| **Super Resolution** | Tăng độ phân giải | ESRGAN, Real-ESRGAN |
| **OCR** | Nhận dạng chữ | Tesseract, PaddleOCR, TrOCR |
| **Video Understanding** | Phân tích video | SlowFast, TimeSformer, VideoMAE |
| **3D Vision** | Depth, point cloud, NeRF | DepthAnything, PointNet, 3D Gaussian Splatting |

### 4.2.2 Object Detection Deep Dive

| Family | Models | Đặc điểm |
|---|---|---|
| **Two-stage** | Faster R-CNN, Cascade R-CNN | Chính xác, chậm hơn |
| **One-stage** | YOLO series, SSD, RetinaNet | Nhanh, real-time |
| **Anchor-free** | CenterNet, FCOS, CornerNet | Không cần predefined anchors |
| **Transformer-based** | DETR, Deformable DETR, RT-DETR | End-to-end, no NMS |

---

## 4.3 Generative AI

### 4.3.1 Generative Models

```mermaid
flowchart TD
    GEN["Generative\nModels"] --> GAN["GANs"]
    GEN --> VAE["VAEs"]
    GEN --> DIFF["Diffusion\nModels"]
    GEN --> AR["Autoregressive\nModels"]
    GEN --> FLOW["Flow-based\nModels"]

    GAN --> DCGAN["DCGAN"]
    GAN --> StyleGAN["StyleGAN 2/3"]
    GAN --> CGAN["Conditional GAN\n(cGAN, Pix2Pix)"]
    GAN --> CycleGAN["CycleGAN"]

    DIFF --> DDPM["DDPM"]
    DIFF --> SD["Stable Diffusion\n1.5 / XL / 3"]
    DIFF --> DALLE["DALL-E 2/3"]
    DIFF --> IMAGEN["Imagen"]

    AR --> GPT["GPT Family"]
    AR --> LLAMA["LLaMA Family"]

    style GEN fill:#E91E63,color:#fff
    style DIFF fill:#9C27B0,color:#fff
```

### 4.3.2 Diffusion Models — Chi Tiết

| Khái niệm | Mô tả |
|---|---|
| **Forward Process** | Dần thêm Gaussian noise vào data |
| **Reverse Process** | Học denoise từng bước |
| **DDPM** | Denoising Diffusion Probabilistic Models |
| **DDIM** | Faster sampling, deterministic |
| **Latent Diffusion** | Diffuse trong latent space (Stable Diffusion) |
| **Classifier-Free Guidance** | Điều khiển generation quality vs diversity |
| **ControlNet** | Thêm spatial control (pose, edges, depth) |
| **IP-Adapter** | Image prompt thay cho text |
| **LoRA for Diffusion** | Fine-tune style/concept |
| **Consistency Models** | 1-step generation |
| **Flow Matching / Rectified Flow** | Stable Diffusion 3, simpler training |

---

## 4.4 Reinforcement Learning (RL)

### 4.4.1 Các Khái Niệm RL

| Khái niệm | Mô tả |
|---|---|
| **Agent, Environment, State, Action, Reward** | Các thành phần cơ bản |
| **Policy (π)** | Ánh xạ state → action |
| **Value Function V(s)** | Giá trị kỳ vọng từ state s |
| **Action-Value Q(s,a)** | Giá trị kỳ vọng action a tại state s |
| **Bellman Equation** | Recursive decomposition of value |
| **Exploration vs Exploitation** | ε-greedy, UCB, Thompson Sampling |
| **Discount Factor (γ)** | Trọng số reward tương lai |
| **Markov Decision Process (MDP)** | Framework toán học cho RL |

### 4.4.2 Thuật Toán RL

| Category | Algorithms | Mô tả |
|---|---|---|
| **Model-Free Value-Based** | Q-Learning, DQN, Double DQN, Dueling DQN, Rainbow | Học Q-function |
| **Model-Free Policy-Based** | REINFORCE, PPO, TRPO, A2C, A3C | Học policy trực tiếp |
| **Actor-Critic** | SAC, TD3, DDPG | Kết hợp value + policy |
| **Model-Based** | Dreamer, MuZero, World Models | Học environment model |
| **Offline RL** | CQL, IQL, Decision Transformer | Học từ static dataset |
| **Multi-Agent RL** | MADDPG, MAPPO, QMIX | Nhiều agents tương tác |
| **RLHF** | PPO + Reward Model | Align LLM theo preference |

**📚 Tài liệu RL:**
- *Reinforcement Learning: An Introduction* — Sutton & Barto (miễn phí online)
- OpenAI Spinning Up (tutorial)
- David Silver's RL Course (YouTube)

---

## 4.5 Audio & Speech

| Bài toán | Models |
|---|---|
| **Speech Recognition (ASR)** | Whisper, Wav2Vec 2.0, Conformer |
| **Text-to-Speech (TTS)** | Tacotron 2, VITS, Bark, XTTS |
| **Voice Cloning** | VALL-E, OpenVoice, RVC |
| **Music Generation** | MusicGen, AudioCraft, Jukebox |
| **Sound Classification** | Audio Spectrogram Transformer (AST) |
| **Speaker Verification** | ECAPA-TDNN, x-vectors |

---

## 4.6 Multimodal AI

| Mô hình | Khả năng |
|---|---|
| **CLIP** | Image-text matching, zero-shot classification |
| **BLIP-2** | Visual question answering, captioning |
| **LLaVA** | Multimodal LLM (image + text) |
| **Gemini** | Native multimodal (text, image, video, audio, code) |
| **GPT-4V/4o** | Multimodal understanding + generation |
| **ImageBind** | 6 modalities alignment |

---

## 4.7 Graph Neural Networks (GNN)

| Thuật toán | Mô tả | Use Case |
|---|---|---|
| **GCN** (Graph Convolutional Network) | Spectral-based convolution | Node classification |
| **GAT** (Graph Attention Network) | Attention trên edges | Social networks |
| **GraphSAGE** | Inductive learning, sampling | Large graphs |
| **GIN** (Graph Isomorphism Network) | Powerful graph classification | Molecular property |
| **MPNN** (Message Passing NN) | General framework | Drug discovery |

---

## 4.8 Time Series

| Phương pháp | Mô tả |
|---|---|
| **Classical** | ARIMA, SARIMA, Exponential Smoothing, Prophet |
| **ML-based** | XGBoost, LightGBM với lag features |
| **DL-based** | LSTM, Temporal Convolutional Network (TCN), Transformer (Informer, Autoformer, PatchTST, TimesFM) |
| **Probabilistic** | DeepAR, Temporal Fusion Transformer |
| **Foundation Models** | TimesFM (Google), Chronos (Amazon), Moirai |

> [!TIP]
> **Dự án Phase 4** (chọn theo hướng chuyên sâu):
> 1. **NLP**: Xây RAG system với LLM + Vector DB (ChromaDB/Pinecone)
> 2. **CV**: Object detection real-time với YOLOv8 + triển khai webcam
> 3. **GenAI**: Fine-tune Stable Diffusion LoRA với style riêng
> 4. **RL**: Train agent chơi game Atari / CartPole
> 5. **Multimodal**: Xây chatbot multimodal (text + image)

---

# ⚙️ PHASE 5 — MLOps & PRODUCTION (2–3 tháng)

## 5.1 MLOps Pipeline

```mermaid
flowchart LR
    DATA["Data\nPipeline"] --> TRAIN["Model\nTraining"]
    TRAIN --> EVAL["Evaluation\n& Validation"]
    EVAL --> REG["Model\nRegistry"]
    REG --> DEPLOY["Deployment"]
    DEPLOY --> MONITOR["Monitoring"]
    MONITOR --> RETRAIN["Retraining\nTrigger"]
    RETRAIN --> DATA

    style DATA fill:#4CAF50,color:#fff
    style TRAIN fill:#2196F3,color:#fff
    style EVAL fill:#FF9800,color:#fff
    style REG fill:#9C27B0,color:#fff
    style DEPLOY fill:#F44336,color:#fff
    style MONITOR fill:#607D8B,color:#fff
    style RETRAIN fill:#795548,color:#fff
```

## 5.2 Các Thành Phần MLOps

### 5.2.1 Data Pipeline

| Công cụ / Concept | Mục đích |
|---|---|
| **Data Versioning** | DVC, LakeFS |
| **Feature Store** | Feast, Tecton |
| **Data Validation** | Great Expectations, Pydantic |
| **ETL/ELT** | Apache Airflow, Prefect, Dagster |
| **Data Labeling** | Label Studio, Prodigy |
| **Data Formats** | Parquet, Arrow, Delta Lake |

### 5.2.2 Experiment Tracking & Model Management

| Công cụ | Mục đích |
|---|---|
| **MLflow** | Experiment tracking, model registry, deployment |
| **Weights & Biases (W&B)** | Experiment tracking, visualization |
| **Neptune.ai** | Experiment management |
| **DVC** | Data + model versioning |
| **Optuna / Ray Tune** | Hyperparameter optimization |

### 5.2.3 Model Deployment

| Phương pháp | Công cụ | Mô tả |
|---|---|---|
| **REST API** | FastAPI, Flask, Django | HTTP endpoint |
| **gRPC** | gRPC + Protobuf | High-performance, streaming |
| **Serverless** | AWS Lambda, GCP Cloud Functions | Pay-per-request |
| **Container** | Docker + Kubernetes | Scalable, production |
| **Model Serving** | TF Serving, TorchServe, Triton Inference Server | Optimized serving |
| **Edge Deployment** | TFLite, ONNX Runtime, CoreML | Mobile/IoT |
| **Streaming** | Kafka + ML, Flink | Real-time inference |

### 5.2.4 Model Optimization

| Kỹ thuật | Mô tả | Giảm |
|---|---|---|
| **Quantization** (INT8, INT4, FP16) | Giảm precision | 2–4× size, faster |
| **Pruning** | Loại bỏ weights nhỏ | Giảm computation |
| **Knowledge Distillation** | Student-teacher learning | Smaller model |
| **ONNX** | Framework-agnostic format | Portability |
| **TensorRT** | NVIDIA optimization | 2–5× faster GPU |
| **vLLM / TGI** | Optimized LLM serving | PagedAttention, continuous batching |
| **Speculative Decoding** | Draft + verify | Faster LLM generation |

### 5.2.5 Monitoring & Observability

| Aspect | Công cụ |
|---|---|
| **Data Drift** | Evidently AI, NannyML, Alibi Detect |
| **Model Performance** | Custom metrics dashboard |
| **System Metrics** | Prometheus + Grafana |
| **Logging** | ELK Stack, Datadog |
| **A/B Testing** | Custom, LaunchDarkly |
| **Shadow Deployment** | Traffic mirroring |

### 5.2.6 Cloud Platforms

| Platform | ML Service |
|---|---|
| **AWS** | SageMaker, Bedrock |
| **GCP** | Vertex AI, AI Platform |
| **Azure** | Azure ML Studio |
| **Databricks** | MLflow + Spark ML |

---

## 5.3 LLM in Production

| Chủ đề | Chi tiết |
|---|---|
| **Prompt Engineering** | System/User/Assistant roles, Few-shot, Chain-of-Thought, Tree-of-Thought |
| **RAG** (Retrieval-Augmented Generation) | Vector DB (ChromaDB, Pinecone, Weaviate, Qdrant), Chunking strategies, Hybrid search |
| **AI Agents** | LangChain, LlamaIndex, CrewAI, AutoGen |
| **Guardrails** | Input/output validation, NeMo Guardrails |
| **Evaluation** | RAGAS, DeepEval, human evaluation |
| **Cost Optimization** | Caching, routing, smaller models |

> [!TIP]
> **Dự án Phase 5:**
> 1. Xây ML pipeline hoàn chỉnh với MLflow + Docker + FastAPI
> 2. Deploy model lên cloud (GCP Vertex AI hoặc AWS SageMaker)
> 3. Xây RAG application production-ready với monitoring
> 4. Implement CI/CD cho ML model (GitHub Actions + DVC)

---

# 🔬 PHASE 6 — NGHIÊN CỨU & ĐỔI MỚI (Liên tục)

## 6.1 Xu Hướng Nghiên Cứu Hiện Tại (2024–2026)

| Lĩnh vực | Hướng nghiên cứu nóng |
|---|---|
| **Scaling Laws** | Chinchilla scaling, compute-optimal training |
| **Mixture of Experts (MoE)** | Mixtral, Switch Transformer, DeepSeek-MoE |
| **State Space Models** | Mamba, S4, Jamba — alternative to Transformer |
| **Long Context** | 1M+ tokens, Ring Attention, Infini-Attention |
| **Multimodal Foundation Models** | Gemini, GPT-4o, native multimodal |
| **AI Agents** | Planning, Tool Use, Multi-agent systems |
| **World Models** | Sora, Genie, video generation |
| **Reasoning** | Chain-of-Thought, o1-style reasoning, test-time compute |
| **Synthetic Data** | Model-generated training data |
| **Alignment & Safety** | Constitutional AI, RLHF, Red Teaming |
| **Efficient ML** | Quantization, pruning, distillation, on-device AI |
| **Geometric Deep Learning** | Equivariant networks, symmetry |
| **Scientific ML** | AlphaFold, protein design, materials science |
| **Embodied AI** | Robotics + LLM, RT-2, manipulation |

## 6.2 Cách Theo Dõi Nghiên Cứu

| Nguồn | Mô tả |
|---|---|
| **arXiv** (arxiv.org) | Preprints mới nhất |
| **Papers With Code** | Papers + code + benchmarks |
| **Hugging Face** | Models, datasets, spaces |
| **Google Scholar Alerts** | Theo dõi topic/author |
| **Twitter/X ML Community** | Tin tức nhanh |
| **Conferences** | NeurIPS, ICML, ICLR, CVPR, ACL, EMNLP |
| **Blogs** | Google AI, OpenAI, Meta AI, DeepMind |
| **YouTube** | Yannic Kilcher, Two Minute Papers, Andrej Karpathy |

## 6.3 Kỹ Năng Nghiên Cứu

| Kỹ năng | Chi tiết |
|---|---|
| **Đọc paper** | Abstract → Conclusion → Method → Experiments |
| **Reproduce paper** | Implement từ scratch để hiểu sâu |
| **Ablation study** | Hiểu contribution của từng component |
| **Experiment design** | Controlled experiments, proper baselines |
| **Scientific writing** | LaTeX, Overleaf, academic writing |

---

# 📚 TÀI NGUYÊN HỌC TẬP TỔNG HỢP

## Khóa Học Online

| Khóa học | Instructor | Mức độ | Miễn phí |
|---|---|:---:|:---:|
| **CS229: Machine Learning** | Andrew Ng (Stanford) | Cơ bản–TB | ✅ YouTube |
| **Machine Learning Specialization** | Andrew Ng (Coursera) | Cơ bản | Freemium |
| **Deep Learning Specialization** | Andrew Ng (Coursera) | Trung bình | Freemium |
| **CS231n: CNNs for Visual Recognition** | Stanford | Trung bình | ✅ YouTube |
| **CS224n: NLP with Deep Learning** | Stanford | Trung bình | ✅ YouTube |
| **CS285: Deep Reinforcement Learning** | UC Berkeley | Nâng cao | ✅ YouTube |
| **Fast.ai Practical DL** | Jeremy Howard | Thực hành | ✅ |
| **Full Stack Deep Learning** | FSDL Team | Production | ✅ |
| **Hugging Face NLP Course** | HuggingFace | Thực hành | ✅ |
| **Made With ML** | Goku Mohandas | MLOps | ✅ |

## Sách Kinh Điển

| Sách | Tác giả | Chủ đề |
|---|---|---|
| *An Introduction to Statistical Learning (ISLR)* | James, Witten, et al. | ML cơ bản (miễn phí) |
| *The Elements of Statistical Learning (ESL)* | Hastie, Tibshirani, Friedman | ML nâng cao (miễn phí) |
| *Pattern Recognition and Machine Learning* | Christopher Bishop | ML toàn diện |
| *Deep Learning* | Goodfellow, Bengio, Courville | DL toàn diện (miễn phí) |
| *Hands-On Machine Learning* | Aurélien Géron | Thực hành |
| *Dive into Deep Learning (d2l.ai)* | Nhiều tác giả | DL interactive (miễn phí) |
| *Speech and Language Processing* | Jurafsky & Martin | NLP (miễn phí draft) |
| *Probabilistic Machine Learning* | Kevin Murphy | ML nâng cao (miễn phí) |

## Datasets & Competitions

| Platform | Mô tả |
|---|---|
| **Kaggle** | Competitions, datasets, notebooks |
| **Hugging Face Datasets** | NLP, CV, Audio datasets |
| **UCI ML Repository** | Classic ML datasets |
| **Google Dataset Search** | Tìm kiếm datasets |
| **Papers With Code Datasets** | Benchmark datasets |

---

# 🗺️ TỔNG KẾT — BẢN ĐỒ KỸ NĂNG

```mermaid
flowchart TD
    START(("🚀 BẮT ĐẦU")) --> P1

    subgraph P1["PHASE 1 — NỀN TẢNG"]
        M["Toán\n(ĐSTT, GT, XS&TK)"]
        PY["Python\n+ Libraries"]
        DA["Data Analysis\n+ EDA"]
    end

    P1 --> P2

    subgraph P2["PHASE 2 — ML CỔ ĐIỂN"]
        SUP["Supervised\n(Regression +\nClassification)"]
        UNSUP["Unsupervised\n(Clustering +\nDim. Reduction)"]
        EVAL["Evaluation &\nFeature Eng."]
        ENSEM["Ensemble\nMethods"]
    end

    P2 --> P3

    subgraph P3["PHASE 3 — DEEP LEARNING"]
        NN["Neural Networks\n+ Training"]
        CNN_P["CNN"]
        RNN_P["RNN / LSTM"]
        TRANS["Transformer"]
    end

    P3 --> P4

    subgraph P4["PHASE 4 — CHUYÊN SÂU"]
        NLP_P["NLP &\nLLMs"]
        CV_P["Computer\nVision"]
        GENAI["Generative\nAI"]
        RL_P["Reinforcement\nLearning"]
        OTHER["Audio, GNN,\nTime Series,\nMultimodal"]
    end

    P4 --> P5

    subgraph P5["PHASE 5 — MLOps"]
        PIPE["Data &\nML Pipeline"]
        DEP["Deployment\n& Serving"]
        MON["Monitoring\n& Ops"]
    end

    P5 --> P6

    subgraph P6["PHASE 6 — NGHIÊN CỨU"]
        TREND["Xu hướng\nmới nhất"]
        PAPER["Đọc &\nReproduce\nPapers"]
    end

    style START fill:#E91E63,color:#fff
    style P1 fill:#E8F5E9
    style P2 fill:#E3F2FD
    style P3 fill:#FFF3E0
    style P4 fill:#F3E5F5
    style P5 fill:#FFEBEE
    style P6 fill:#ECEFF1
```

---

> [!IMPORTANT]
> **Nguyên tắc vàng:**
> 1. **70% thực hành, 30% lý thuyết** — Luôn code và xây dự án
> 2. **Đừng cố học hết** — Chọn 1-2 lĩnh vực chuyên sâu ở Phase 4
> 3. **Xây portfolio** — Mỗi phase cần ≥ 2 dự án trên GitHub
> 4. **Đọc paper** — Bắt đầu từ Phase 3, mỗi tuần 1-2 papers
> 5. **Community** — Tham gia Kaggle, Discord AI communities, meetups
> 6. **Consistency** — Học mỗi ngày 1-2 giờ tốt hơn sprint rồi nghỉ

---

*Roadmap được xây dựng và cập nhật — Tháng 11/2026*
