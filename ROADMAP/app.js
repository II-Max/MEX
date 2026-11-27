const ROADMAP_DATA = [
  {
    id: 1,
    tier: 1,
    badge: "Nền tảng • Khung gốc + Mở rộng",
    badgeType: "default",
    shortTitle: "Python & DL Frameworks",
    title: "1. Python & Hệ sinh thái tính toán khoa học",
    enTitle: "Python for Data Science & DL Frameworks",
    summary:
      "Xây dựng nền tảng lập trình khoa học dữ liệu bằng Python, đồng thời làm chủ hai hệ sinh thái học sâu cốt lõi là PyTorch và JAX để sẵn sàng cho nghiên cứu.",
    coreTitle: "Khung đề xuất",
    coreItems: [
      {
        id: "1-core-1",
        title: "Python, NumPy, Pandas, Matplotlib",
        desc: "Cú pháp Python cốt lõi, tính toán mảng vector hóa với NumPy, thao tác dữ liệu bảng bằng Pandas và vẽ biểu đồ nền tảng bằng Matplotlib.",
        keywords: ["Python", "NumPy", "Pandas", "Matplotlib"],
        details: {
          why: "Là ngôn ngữ và bộ công cụ nền móng cho toàn bộ pipeline xử lý dữ liệu, thử nghiệm nhanh và phân tích kết quả mô hình.",
          focus: [
            "Broadcasting, vectorization và thao tác tensor cơ bản trong NumPy.",
            "Làm sạch, lọc, gộp bảng (merge/groupby) với Pandas DataFrame.",
            "Trực quan hóa phân phối, xu hướng bằng Matplotlib."
          ]
        }
      }
    ],
    advTitle: "Kiến thức bổ sung",
    advItems: [
      {
        id: "1-adv-1",
        title: "Trực quan hóa dữ liệu với Seaborn",
        desc: "Kết hợp Seaborn cùng NumPy và Matplotlib để phân tích phân phối đa biến, ma trận tương quan và trực quan hóa thống kê.",
        keywords: ["Seaborn", "Statistical Viz", "EDA"],
        details: {
          why: "Giúp phát hiện nhanh cấu trúc ẩn, ngoại lai (outliers) và mối quan hệ phi tuyến trước khi chọn mô hình.",
          focus: [
            "Pairplot, heatmap tương quan, violin/box plots theo nhóm phân loại.",
            "Tùy biến figure/axes của Matplotlib kết hợp theme của Seaborn."
          ]
        }
      },
      {
        id: "1-adv-2",
        title: "Hai hệ sinh thái học sâu: PyTorch & JAX + Flax",
        desc: "PyTorch / PyTorch Lightning và JAX + Flax (kèm optax, equinox) cùng kỹ thuật biên dịch JIT để tăng tốc huấn luyện.",
        keywords: ["PyTorch", "PyTorch Lightning", "JAX", "Flax", "optax", "equinox", "JIT"],
        details: {
          why: "PyTorch thống trị công nghiệp & mã nguồn mở; JAX với functional transforms (grad, vmap, pmap, jit) rất mạnh trong nghiên cứu toán học liên tục và quy mô lớn.",
          focus: [
            "PyTorch Autograd, nn.Module, DataLoader và cấu trúc training loop chuẩn trong PyTorch Lightning.",
            "Lập trình hàm thuần túy (pure functions) & PRNG key trong JAX.",
            "Xây mô hình với Flax / Equinox, tối ưu hóa bằng Optax và tăng tốc bằng @jax.jit."
          ]
        }
      },
      {
        id: "1-adv-3",
        title: "Gỡ lỗi (Debugging) & Chuẩn hóa dự án nghiên cứu",
        desc: "Kỹ năng gỡ lỗi tensor shape/NaN gradients và tổ chức mã nguồn nghiên cứu tái lập được (reproducible) trong PyTorch/JAX.",
        keywords: ["Debugging", "Shape Checks", "NaN Detection", "Project Structure"],
        details: {
          why: "Lỗi im lặng (silent bugs) như broadcasting sai chiều hoặc gradient nổ/triệt tiêu tốn phần lớn thời gian nghiên cứu.",
          focus: [
            "Kiểm tra shape tường minh (einops/jaxtyping), gradient hooks & anomaly detection.",
            "Tách biệt config, data module, model, trainer và seed cố định để tái lập thí nghiệm."
          ]
        }
      }
    ]
  },
  {
    id: 2,
    tier: 1,
    badge: "Toán học • Nền tảng đến Nghiên cứu",
    badgeType: "default",
    shortTitle: "Toán học cho ML",
    title: "2. Toán học cho Học máy",
    enTitle: "Mathematics for ML — Nền tảng đến Nâng cao",
    summary:
      "Chuyển tiếp từ toán học nhập môn sang giải tích ngẫu nhiên, lý thuyết thông tin, phân rã tensor bậc cao và thuật toán lấy mẫu xác suất cho các mô hình sinh hiện đại.",
    coreTitle: "Khung đề xuất",
    coreItems: [
      {
        id: "2-core-1",
        title: "Linear Algebra, Probability, Statistics, Calculus",
        desc: "Không gian vector, ma trận, đạo hàm riêng, quy tắc chuỗi, phân phối xác suất cơ bản và ước lượng thống kê.",
        keywords: ["Linear Algebra", "Probability", "Statistics", "Calculus"],
        details: {
          why: "Mọi thuật toán ML từ hồi quy tuyến tính đến backpropagation đều vận hành trên các phép biến đổi đại số tuyến tính và tối ưu vi phân.",
          focus: [
            "Định lý Bayes, kỳ vọng, phương sai, ma trận hiệp phương sai.",
            "Gradient, Jacobian và quy tắc chuỗi (Chain rule)."
          ]
        }
      }
    ],
    advTitle: "Kiến thức bổ sung (Học sâu & Mô hình sinh hiện đại)",
    advItems: [
      {
        id: "2-adv-1",
        title: "Giải tích nâng cao & Phương trình vi phân (ODEs / SDEs)",
        desc: "Phương trình vi phân thường (ODEs), Phương trình vi phân ngẫu nhiên (SDEs / Itô SDEs), chuyển động Brown (Wiener process) và tích phân từng phần (integration by parts).",
        keywords: ["ODEs", "Itô SDEs", "Wiener Process", "Integration by Parts"],
        details: {
          why: "Là ngôn ngữ toán học trực tiếp đứng sau Diffusion Models, Score-based Generative Models, Neural ODEs và Flow Matching.",
          focus: [
            "Itô's Lemma, quá trình khuếch tán (drift & diffusion coefficients) và chuyển động Brown.",
            "Tích phân từng phần để biến đổi mục tiêu Score Matching thành Denoising Score Matching."
          ]
        }
      },
      {
        id: "2-adv-2",
        title: "Lý thuyết thông tin (Information Theory)",
        desc: "KL divergence, Fisher divergence và Mutual Information để đo khoảng cách và lượng thông tin chia sẻ giữa các phân phối xác suất.",
        keywords: ["KL Divergence", "Fisher Divergence", "Mutual Information"],
        details: {
          why: "Các hàm mất mát trong VAE, GAN, Diffusion và Học tự giám sát (Contrastive Learning) đều xuất phát từ việc tối thiểu/tối đa hóa các đại lượng này.",
          focus: [
            "Tính bất đối xứng của KL divergence (Forward KL vs Reverse KL).",
            "Fisher divergence làm nền tảng cho Score Matching.",
            "Mutual Information trong biểu diễn học sâu (InfoNCE)."
          ]
        }
      },
      {
        id: "2-adv-3",
        title: "Đại số tuyến tính & Tối ưu bậc hai",
        desc: "Phân rã giá trị kỳ dị (SVD), phân rã Tensor (Tucker decomposition) và ma trận Hessian (độ cong bậc hai).",
        keywords: ["SVD", "Tucker Decomposition", "Hessian Matrix"],
        details: {
          why: "SVD là nền tảng của LoRA, nén mô hình và PCA; Hessian giải thích hình học bề mặt loss (loss landscape) và độ ổn định tối ưu hóa.",
          focus: [
            "Xấp xỉ hạng thấp (low-rank approximation) qua SVD và nén trọng số đa chiều bằng Tucker decomposition.",
            "Trị riêng của Hessian, điểm yên ngựa (saddle points) và độ sắc nét của cực tiểu."
          ]
        }
      },
      {
        id: "2-adv-4",
        title: "Suy luận xác suất & Lấy mẫu (MCMC)",
        desc: "Định lý biến đổi biến liên tục (change-of-variables) và các thuật toán MCMC (Langevin dynamics, Hamiltonian Monte Carlo, Metropolis-Hastings).",
        keywords: ["Change-of-Variables", "MCMC", "Langevin Dynamics", "HMC", "Metropolis-Hastings"],
        details: {
          why: "Change-of-variables là cốt lõi của Normalizing Flows; Langevin dynamics kết nối trực tiếp lấy mẫu xác suất với Score-based Diffusion.",
          focus: [
            "Định thức Jacobian trong biến đổi mật độ xác suất liên tục.",
            "Cơ chế đề xuất & chấp nhận (Metropolis-Hastings), động lực học Langevin và HMC."
          ]
        }
      }
    ]
  },
  {
    id: 3,
    tier: 1,
    badge: "Học có giám sát • Tabular SOTA",
    badgeType: "default",
    shortTitle: "Supervised Learning",
    title: "3. Học có giám sát",
    enTitle: "Supervised Learning",
    summary:
      "Từ các mô hình hồi quy và phân loại kinh điển đến các mô hình cây nâng cao và thế hệ Tabular Foundation Models (TFMs) cho dữ liệu có cấu trúc.",
    coreTitle: "Khung đề xuất",
    coreItems: [
      {
        id: "3-core-1",
        title: "Linear Regression, Logistic Regression, Classification, Decision Trees",
        desc: "Hồi quy tuyến tính, hồi quy logistic cho phân loại nhị phân/đa lớp và cấu trúc phân tách của cây quyết định.",
        keywords: ["Linear Regression", "Logistic Regression", "Classification", "Decision Trees"],
        details: {
          why: "Giúp nắm vững khái niệm hàm mất mát, ranh giới quyết định (decision boundary) và khả năng giải thích mô hình.",
          focus: [
            "Least squares, hàm sigmoid/softmax và cross-entropy.",
            "Tiêu chí chia nhánh Gini impurity & Information Gain."
          ]
        }
      }
    ],
    advTitle: "Kiến thức bổ sung",
    advItems: [
      {
        id: "3-adv-1",
        title: "Mô hình mở rộng cho dữ liệu dạng bảng",
        desc: "Ridge Regression (chính quy hóa L2), Random Forest, CatBoost và các biến thể cây quyết định lai.",
        keywords: ["Ridge Regression", "Random Forest", "CatBoost", "Hybrid Trees"],
        details: {
          why: "Dữ liệu bảng (tabular data) ngoài thực tế thường có đặc trưng hạng mục phức tạp và tương quan đa cộng tuyến.",
          focus: [
            "Ridge Regression xử lý đa cộng tuyến bằng phạt L2.",
            "Bagging với Random Forest vs Ordered Boosting & xử lý categorical tự nhiên trong CatBoost."
          ]
        }
      },
      {
        id: "3-adv-2",
        title: "Tabular Foundation Models (TFMs)",
        desc: "Các mô hình nền tảng cho dữ liệu bảng như TabPFN và TabICL dùng In-Context Learning cho bài toán dự đoán có cấu trúc.",
        keywords: ["Tabular Foundation Models", "TabPFN", "TabICL", "In-Context Learning"],
        details: {
          why: "Mang sức mạnh pre-trained Transformer vào dữ liệu bảng, dự đoán tức thì qua một lần forward pass mà không cần huấn luyện lại từng bộ dữ liệu nhỏ.",
          focus: [
            "Prior-Data Fitted Networks (TabPFN) xấp xỉ suy luận Bayes trên dữ liệu tổng hợp.",
            "Tabular In-Context Learning (TabICL) mở rộng cho bảng kích thước lớn."
          ]
        }
      }
    ]
  },
  {
    id: 4,
    tier: 2,
    badge: "Không giám sát & Biểu diễn",
    badgeType: "default",
    shortTitle: "Unsupervised & Representation",
    title: "4. Học không giám sát & Học biểu diễn",
    enTitle: "Unsupervised & Representation Learning",
    summary:
      "Khám phá cấu trúc tiềm ẩn không nhãn: từ phân cụm, giảm chiều cổ điển đến nén không gian ngẫu nhiên, các họ Autoencoder thưa và học tự giám sát.",
    coreTitle: "Khung đề xuất",
    coreItems: [
      {
        id: "4-core-1",
        title: "K-Means, PCA, Hierarchical Clustering",
        desc: "Phân cụm theo tâm (K-Means), giảm chiều tuyến tính bảo toàn phương sai (PCA) và phân cụm phân cấp (Hierarchical Clustering).",
        keywords: ["K-Means", "PCA", "Hierarchical Clustering"],
        details: {
          why: "Là bộ công cụ nền tảng cho phân khúc dữ liệu, trực quan hóa và nén đặc trưng tuyến tính.",
          focus: [
            "Thuật toán lặp kỳ vọng-tối đa hóa cục bộ trong K-Means.",
            "Chiếu trực giao lên các thành phần chính của ma trận hiệp phương sai."
          ]
        }
      }
    ],
    advTitle: "Kiến thức bổ sung",
    advItems: [
      {
        id: "4-adv-1",
        title: "Đánh giá độ nhạy giảm chiều & Random Projection",
        desc: "Đánh giá độ nhạy của t-SNE, Multidimensional Scaling (MDS) và nén không gian biểu diễn bằng phép chiếu ngẫu nhiên (Random Projection).",
        keywords: ["t-SNE", "MDS", "Random Projection", "Johnson-Lindenstrauss"],
        details: {
          why: "Các phương pháp giảm chiều phi tuyến như t-SNE rất nhạy với siêu tham số (perplexity), dễ gây hiểu nhầm về khoảng cách toàn cục.",
          focus: [
            "Phân biệt bảo toàn cấu trúc cục bộ (t-SNE) vs khoảng cách cặp (MDS).",
            "Bổ đề Johnson-Lindenstrauss cho phép nén vector chiều cao bằng Random Projection."
          ]
        }
      },
      {
        id: "4-adv-2",
        title: "Autoencoders: DAE, Manifold-Matching & Sparse Autoencoders (SAEs)",
        desc: "Denoising Autoencoders (DAE), Manifold-Matching Autoencoders và Sparse Autoencoders (SAEs) dùng ràng buộc thưa L₁.",
        keywords: ["DAE", "Manifold-Matching AE", "Sparse Autoencoders", "L1 Sparsity"],
        details: {
          why: "SAEs với ràng buộc L₁ không chỉ học biểu diễn nén mà còn là công cụ chủ lực trong Mechanistic Interpretability (Bước 8) để tách đặc trưng đơn nghĩa.",
          focus: [
            "Khôi phục dữ liệu nhiễu (DAE) để học đa tạp dữ liệu (data manifold).",
            "Overcomplete latent space với phạt thưa L₁ trong SAEs."
          ]
        }
      },
      {
        id: "4-adv-3",
        title: "Học tự giám sát (Self-Supervised Learning)",
        desc: "Contrastive Learning (như SimCLR) và Masked Autoencoding để học biểu diễn tổng quát không cần nhãn thủ công.",
        keywords: ["Self-Supervised Learning", "Contrastive Learning", "SimCLR", "MAE"],
        details: {
          why: "Mở khóa khả năng tiền huấn luyện (pre-training) trên lượng dữ liệu khổng lồ chưa gán nhãn.",
          focus: [
            "Hàm mất mát tương phản InfoNCE giữa các cặp tăng cường (positive pairs) và negative pairs trong SimCLR.",
            "Che giấu ngẫu nhiên và tái tạo phần thiếu trong Masked Autoencoders (MAE)."
          ]
        }
      }
    ]
  },
  {
    id: 5,
    tier: 2,
    badge: "Tối ưu hóa & Đánh giá",
    badgeType: "default",
    shortTitle: "Optimization & Evaluation",
    title: "5. Tối ưu hóa mô hình & Đánh giá",
    enTitle: "Model Optimization & Evaluation",
    summary:
      "Hiểu sâu động lực học tối ưu mạng nơ-ron sâu, các kỹ thuật ổn định huấn luyện hiện đại và phương pháp đánh giá tin cậy vượt qua rò rỉ dữ liệu.",
    coreTitle: "Khung đề xuất",
    coreItems: [
      {
        id: "5-core-1",
        title: "Gradient Descent, Regularization, Cross-validation, Hyperparameter Tuning",
        desc: "Cơ chế hạ gradient, chính quy hóa chống quá khớp, kiểm định chéo và tìm kiếm siêu tham số.",
        keywords: ["Gradient Descent", "Regularization", "Cross-Validation", "Hyperparameter Tuning"],
        details: {
          why: "Đảm bảo mô hình hội tụ đúng hướng và tổng quát hóa tốt trên dữ liệu chưa từng thấy.",
          focus: [
            "Bias-Variance tradeoff, K-Fold Cross-Validation.",
            "Grid Search, Random Search và Bayesian Optimization."
          ]
        }
      }
    ],
    advTitle: "Kiến thức bổ sung",
    advItems: [
      {
        id: "5-adv-1",
        title: "Bộ tối ưu hiện đại: SGD, Adam & AdamW",
        desc: "So sánh SGD (+ Momentum), Adam và AdamW (tách rời weight decay khỏi cập nhật gradient thích ứng).",
        keywords: ["SGD", "Adam", "AdamW", "Decoupled Weight Decay"],
        details: {
          why: "Trong Adam chuẩn, L2 regularization bị chia tỷ lệ theo phương sai gradient; AdamW tách riêng weight decay nên là chuẩn mặc định để train Transformers/LLMs.",
          focus: [
            "Ước lượng moment bậc 1 và bậc 2 trong Adam.",
            "Tại sao AdamW tổng quát hóa tốt hơn Adam + L2."
          ]
        }
      },
      {
        id: "5-adv-2",
        title: "Kỹ thuật ổn định huấn luyện mạng sâu",
        desc: "Khởi tạo tham số (Initialization), Learning rate warm-up, Cosine warm-up scheduler, chuẩn hóa (LayerNorm, Pre-LayerNorm, QK normalization) và EMA.",
        keywords: ["Initialization", "LR Warm-up", "Cosine Scheduler", "Pre-LayerNorm", "QK Norm", "EMA"],
        details: {
          why: "Huấn luyện mạng rất sâu hoặc LLM dễ gặp bất ổn định gradient ở giai đoạn đầu hoặc tăng đột biến loss (loss spikes).",
          focus: [
            "Xavier/Kaiming initialization giữ ổn định phương sai tín hiệu qua các lớp.",
            "Pre-LayerNorm & QK-Norm ngăn attention logits bùng nổ.",
            "Exponential Moving Average (EMA) làm mượt trọng số cho suy luận và Diffusion."
          ]
        }
      },
      {
        id: "5-adv-3",
        title: "Đánh giá nâng cao: Double Descent & Uncertainty Quantification",
        desc: "Hiện tượng Double Descent, kiểm định chéo chống rò rỉ dữ liệu (leakage-free CV) và Định lượng độ bất định (Conformal Prediction).",
        keywords: ["Double Descent", "Leakage-free CV", "Uncertainty Quantification", "Conformal Prediction"],
        details: {
          why: "Lý thuyết cổ điển không giải thích được vì sao mạng quá tham số hóa (over-parameterized) vẫn tổng quát hóa tốt; đồng thời các hệ thống quan trọng cần đảm bảo mức độ tin cậy có bảo chứng toán học.",
          focus: [
            "Đường cong lỗi chữ U cổ điển vs vùng nội suy (interpolation threshold) trong Double Descent.",
            "Conformal Prediction tạo tập dự đoán có bảo chứng bao phủ xác suất (distribution-free coverage)."
          ]
        }
      }
    ]
  },
  {
    id: 6,
    tier: 2,
    badge: "Học sâu & Mô hình sinh",
    badgeType: "default",
    shortTitle: "Deep Learning & Modern Arch",
    title: "6. Học sâu & Kiến trúc hiện đại",
    enTitle: "Deep Learning & Modern Architectures",
    summary:
      "Làm chủ các kiến trúc thị giác, đồ thị, cơ chế Transformer chi tiết (ViT, MoE) và toàn cảnh các họ mô hình sinh từ Flow đến Diffusion & Score-based SDE.",
    coreTitle: "Khung đề xuất",
    coreItems: [
      {
        id: "6-core-1",
        title: "Neural Networks, Backpropagation, CNN, RNN, Transformers",
        desc: "Mạng đa tầng MLP, lan truyền ngược gradient, mạng tích chập (CNN), mạng hồi quy (RNN) và kiến trúc Transformer cơ bản.",
        keywords: ["Neural Networks", "Backpropagation", "CNN", "RNN", "Transformers"],
        details: {
          why: "Nắm vững tiến hóa kiến trúc cho dữ liệu phi cấu trúc (ảnh, chuỗi thời gian, văn bản).",
          focus: [
            "Computational graph & backpropagation qua các tầng.",
            "Tính bất biến dịch chuyển của CNN và xử lý tuần tự của RNN/LSTM."
          ]
        }
      }
    ],
    advTitle: "Kiến thức bổ sung",
    advItems: [
      {
        id: "6-adv-1",
        title: "Kiến trúc thị giác & đồ thị: ResNet, DenseNet, Inception & GNNs",
        desc: "Kết nối phần dư (ResNet), kết nối dày đặc (DenseNet), đa nhánh (Inception) và mạng nơ-ron đồ thị (GAT, GraphSAGE, R-GCN).",
        keywords: ["ResNet", "DenseNet", "Inception", "GNNs", "GAT", "GraphSAGE", "R-GCN"],
        details: {
          why: "Mở rộng học sâu sang dữ liệu phi Euclid (đồ thị xã hội, phân tử, tri thức đa quan hệ).",
          focus: [
            "Skip connections giải quyết suy thoái mạng sâu.",
            "Cơ chế truyền thông điệp (Message Passing), chú ý trên cạnh (GAT), lấy mẫu quy nạp (GraphSAGE) và đồ thị đa quan hệ (R-GCN)."
          ]
        }
      },
      {
        id: "6-adv-2",
        title: "Chi tiết Transformer: Attention, ViT & Mixture-of-Experts (MoE)",
        desc: "Scaled Dot-Product Attention, Multi-Head Attention, Positional Encoding, Vision Transformers (ViT) và kiến trúc Mixture-of-Experts (MoE).",
        keywords: ["Scaled Dot-Product", "Multi-Head Attention", "Positional Encoding", "ViT", "MoE"],
        details: {
          why: "Transformer + MoE là xương sống của hầu hết mô hình nền tảng đa phương thức và LLM dung lượng lớn.",
          focus: [
            "Công thức Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V.",
            "Chia ảnh thành patches trong ViT; Router & sparse expert activation trong MoE để tăng số tham số mà giữ chi phí tính toán thấp."
          ]
        }
      },
      {
        id: "6-adv-3",
        title: "Mô hình sinh hiện đại: EBM, Flows, AR & Diffusion / Score-Based",
        desc: "Energy-Based Models, Normalizing Flows, Autoregressive Models và đặc biệt là Diffusion & Score-Based Generative Models (Score Matching, DSM, DDPM, Reverse-time SDE, Probability Flow ODE).",
        keywords: ["EBM", "Normalizing Flows", "Autoregressive", "Score Matching", "DDPM", "Reverse-time SDE", "Probability Flow ODE"],
        details: {
          why: "Tổng hợp trực tiếp kiến thức Giải tích ngẫu nhiên & KL/Fisher divergence ở Bước 2 để tạo ra hình ảnh, âm thanh và cấu trúc phân tử độ trung thực cao.",
          focus: [
            "Ước lượng hàm điểm (Score function ∇_x log p(x)) bằng Denoising Score Matching.",
            "Khử nhiễu rời rạc DDPM vs khung thống nhất liên tục Reverse-time SDE và Probability Flow ODE."
          ]
        }
      }
    ]
  },
  {
    id: 7,
    tier: 3,
    badge: "Bước mới • Post-Training & Reasoning",
    badgeType: "new",
    shortTitle: "Post-Training & RL Alignment",
    title: "7. Tinh chỉnh mô hình lớn & Học tăng cường",
    enTitle: "Post-Training, Fine-Tuning & RL",
    summary:
      "Chuyển một mô hình nền tảng tiền huấn luyện (pre-trained) thành trợ lý tuân thủ chỉ dẫn và có năng lực suy luận logic/toán học sâu bằng PEFT và RL Alignment.",
    coreTitle: "Trọng tâm bước mới",
    coreItems: [
      {
        id: "7-core-1",
        title: "Supervised Fine-Tuning (SFT) & Kiểm soát Forgetting",
        desc: "Tinh chỉnh có giám sát trên tập dữ liệu chỉ dẫn (instruction tuning) đồng thời kiểm soát hiện tượng quên kiến thức (catastrophic forgetting).",
        keywords: ["SFT", "Instruction Tuning", "Catastrophic Forgetting"],
        details: {
          why: "SFT dạy mô hình định dạng hội thoại và tuân thủ yêu cầu, nhưng tinh chỉnh quá mức dễ làm suy giảm năng lực tổng quát sẵn có.",
          focus: [
            "Pha trộn dữ liệu tiền huấn luyện (replay/mixing), chuẩn hóa KL hoặc giới hạn tốc độ học nhỏ.",
            "Chất lượng và độ đa dạng dữ liệu SFT quan trọng hơn số lượng thô."
          ]
        }
      }
    ],
    advTitle: "Kỹ thuật tinh chỉnh tiết kiệm tham số & Căn chỉnh RL",
    advItems: [
      {
        id: "7-adv-1",
        title: "Parameter-Efficient Fine-Tuning (PEFT): LoRA",
        desc: "LoRA (Low-Rank Adaptation) và các phương pháp thích ứng hạng ma trận tiết kiệm bộ nhớ GPU khi tinh chỉnh mô hình tỷ tham số.",
        keywords: ["PEFT", "LoRA", "Low-Rank Adaptation", "W + BA"],
        details: {
          why: "Đóng băng trọng số gốc W và chỉ học hai ma trận hạng thấp A, B (ΔW = BA), giảm hàng chục lần bộ nhớ optimizer state.",
          focus: [
            "Chọn rank r, hệ số scaling α và các lớp target (Q, K, V, O, MLP).",
            "Gộp trọng số sau huấn luyện để không tăng độ trễ suy luận."
          ]
        }
      },
      {
        id: "7-adv-2",
        title: "RL Alignment: DPO, PPO & GRPO + RLVR",
        desc: "Căn chỉnh mô hình bằng DPO, PPO (Actor-Critic) và GRPO (Group Relative Policy Optimization) kết hợp RLVR (Reinforcement Learning with Verifiable Rewards) cho suy luận toán học/logic không cần mạng Critic.",
        keywords: ["DPO", "PPO", "GRPO", "RLVR", "Reasoning Alignment"],
        details: {
          why: "RLVR + GRPO là bước ngoặt giúp các mô hình suy luận (reasoning models) tự khám phá chuỗi suy luận dài (Chain-of-Thought) dựa trên phần thưởng kiểm chứng được (đúng/sai bài toán, unit test code).",
          focus: [
            "DPO tối ưu trực tiếp trên cặp ưa thích (chosen/rejected) không cần Reward Model tách rời.",
            "PPO dùng mạng Critic ước lượng baseline; GRPO thay mạng Critic bằng so sánh tương đối trong một nhóm mẫu (group relative advantage), tiết kiệm bộ nhớ lớn."
          ]
        }
      }
    ]
  },
  {
    id: 8,
    tier: 3,
    badge: "Bước mới • Interpretability & Safety",
    badgeType: "new",
    shortTitle: "Mech Interp & AI Safety",
    title: "8. Giải mã cơ chế & An toàn AI",
    enTitle: "Mechanistic Interpretability & AI Safety",
    summary:
      "Mở hộp đen mạng nơ-ron sâu để hiểu các mạch tính toán bên trong, giải nén khái niệm đa nghĩa và đảm bảo tính bền vững, bảo mật cũng như quyền riêng tư.",
    coreTitle: "Trọng tâm giải mã cơ chế",
    coreItems: [
      {
        id: "8-core-1",
        title: "Superposition, Polysemanticity & Sparse Autoencoders (SAEs)",
        desc: "Nghiên cứu hiện tượng Superposition và Polysemanticity; dùng Sparse Autoencoders (SAEs) để giải nén thành đặc trưng đơn nghĩa (monosemantic features).",
        keywords: ["Superposition", "Polysemanticity", "Sparse Autoencoders", "Monosemanticity"],
        details: {
          why: "Mạng nơ-ron nén nhiều khái niệm hơn số chiều không gian ẩn (superposition), khiến một nơ-ron phản ứng với nhiều khái niệm không liên quan (polysemanticity).",
          focus: [
            "Giả thuyết tuyến tính biểu diễn (Linear Representation Hypothesis).",
            "Huấn luyện SAE trên residual stream hoặc MLP activations để tách từ điển đặc trưng diễn giải được."
          ]
        }
      }
    ],
    advTitle: "Truy vết mạch & Bảo mật mô hình",
    advItems: [
      {
        id: "8-adv-1",
        title: "Truy vết mạch nơ-ron: TransformerLens & Activation Patching",
        desc: "Xác định nhân quả và truy vết các mạch tính toán (circuits) trong Transformer bằng thư viện TransformerLens hoặc kỹ thuật Activation Patching.",
        keywords: ["Circuits", "TransformerLens", "Activation Patching", "Causal Tracing"],
        details: {
          why: "Chuyển từ quan sát tương quan sang kiểm chứng nhân quả: thành phần attention head hay MLP nào thực sự quyết định kết quả suy luận.",
          focus: [
            "Can thiệp (intervene/patch) activation giữa clean run và corrupted run.",
            "Logit lens, attention pattern attribution và phát hiện induction heads."
          ]
        }
      },
      {
        id: "8-adv-2",
        title: "Độ tin cậy, An toàn & Quyền riêng tư (Adversarial, Verification, DP-SGD)",
        desc: "Tấn công đối nghịch (Adversarial attacks), kiểm chứng tính đúng đắn (formal verification) của mạng nơ-ron và huấn luyện bảo vệ quyền riêng tư (DP-SGD).",
        keywords: ["Adversarial Attacks", "Neural Verification", "DP-SGD", "Differential Privacy"],
        details: {
          why: "Ngăn mô hình bị đánh lừa bởi nhiễu nhỏ không thấy bằng mắt thường hoặc làm rò rỉ dữ liệu huấn luyện nhạy cảm.",
          focus: [
            "Tấn công đối nghịch (FGSM, PGD) & Adversarial Training.",
            "Cắt gradient theo từng mẫu (per-sample gradient clipping) + thêm nhiễu Gaussian trong DP-SGD."
          ]
        }
      }
    ]
  },
  {
    id: 9,
    tier: 3,
    badge: "Mở rộng bước 7 • Systems at Scale",
    badgeType: "scale",
    shortTitle: "ML Systems at Scale",
    title: "9. Kỹ thuật Hệ thống ML quy mô lớn",
    enTitle: "ML Engineering & Systems at Scale",
    summary:
      "Đưa mô hình từ phòng thí nghiệm ra vận hành quy mô cụm GPU: huấn luyện phân tán đa chiều và tối ưu thông lượng/độ trễ suy luận cho mô hình khổng lồ.",
    coreTitle: "Khung đề xuất",
    coreItems: [
      {
        id: "9-core-1",
        title: "Model Deployment, FastAPI, Docker, MLOps",
        desc: "Đóng gói mô hình thành dịch vụ API với FastAPI, container hóa bằng Docker và quản lý vòng đời triển khai MLOps.",
        keywords: ["Model Deployment", "FastAPI", "Docker", "MLOps"],
        details: {
          why: "Cầu nối cơ bản để biến mô hình nghiên cứu thành dịch vụ ổn định, dễ tái lập trên môi trường production.",
          focus: [
            "Tách biệt inference endpoint, schema validation (Pydantic) và container hóa GPU/CPU.",
            "Theo dõi thí nghiệm, versioning dữ liệu/mô hình và CI/CD."
          ]
        }
      }
    ],
    advTitle: "Kiến thức bổ sung quy mô lớn",
    advItems: [
      {
        id: "9-adv-1",
        title: "Huấn luyện phân tán: FSDP, Pipeline, Tensor & 3D Parallelism",
        desc: "Data Parallelism (FSDP), Pipeline Parallelism, Tensor Parallelism và kết hợp thành 3D Parallelism trên cụm nhiều node GPU.",
        keywords: ["FSDP", "Data Parallelism", "Pipeline Parallelism", "Tensor Parallelism", "3D Parallelism"],
        details: {
          why: "Mô hình hàng chục đến hàng trăm tỷ tham số không thể chứa vừa bộ nhớ của một GPU đơn lẻ.",
          focus: [
            "FSDP phân mảnh tham số, gradient và optimizer states (ZeRO-style).",
            "Tensor Parallelism chia nhỏ phép nhân ma trận nội tầng; Pipeline Parallelism chia các tầng qua nhiều GPU và giảm bubble overhead.",
            "Phối hợp cả 3 trục song song (3D Parallelism) tối ưu băng thông NVLink và InfiniBand."
          ]
        }
      },
      {
        id: "9-adv-2",
        title: "Tối ưu suy luận: Quantization, Pruning, Sparse Attention, Speculative Decoding & KV Cache",
        desc: "Lượng tử hóa (Quantization), Pruning, Sparse Attention (DisSparse, Twilight, SparDA), Speculative Decoding và quản lý bộ nhớ KV cache (PagedAttention).",
        keywords: ["Quantization", "Pruning", "DisSparse", "Twilight", "SparDA", "Speculative Decoding", "KV Cache", "PagedAttention"],
        details: {
          why: "Chi phí suy luận (đặc biệt giai đoạn decode của LLM bị giới hạn băng thông bộ nhớ) quyết định tính khả thi thực tế của sản phẩm AI.",
          focus: [
            "Giảm độ chính xác trọng số/activation (INT8, FP8, INT4) và cắt tỉa (Pruning).",
            "Giảm độ phức tạp attention ngữ cảnh dài bằng Sparse Attention (DisSparse, Twilight, SparDA).",
            "Speculative Decoding dùng mô hình nháp nhỏ sinh nhiều token để mô hình lớn kiểm chứng song song.",
            "PagedAttention phân trang bộ nhớ KV cache chống phân mảnh, tăng mạnh batch size phục vụ."
          ]
        }
      }
    ]
  }
];

const STORAGE_KEY = "ml_roadmap_progress_v1";
const THEME_KEY = "ml_roadmap_theme_v1";

let state = loadState();
let activeFilter = "all";
let searchQuery = "";

function loadState() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      return {
        checked: parsed.checked || {},
        collapsed: parsed.collapsed || {},
        notes: parsed.notes || {}
      };
    }
  } catch (e) {
    console.warn("Failed to read state", e);
  }
  return { checked: {}, collapsed: {}, notes: {} };
}

function saveState() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
  } catch (e) {
    console.warn("Failed to save state", e);
  }
}

function getAllItems(step) {
  return [...step.coreItems, ...step.advItems];
}

function getStepStats(step) {
  const items = getAllItems(step);
  const done = items.filter((it) => Boolean(state.checked[it.id])).length;
  const total = items.length;
  const pct = total ? Math.round((done / total) * 100) : 0;
  return { done, total, pct };
}

function getOverallStats() {
  let done = 0;
  let total = 0;
  let completedSteps = 0;
  ROADMAP_DATA.forEach((step) => {
    const s = getStepStats(step);
    done += s.done;
    total += s.total;
    if (s.done === s.total && s.total > 0) completedSteps += 1;
  });
  const pct = total ? Math.round((done / total) * 100) : 0;
  return { done, total, pct, completedSteps };
}

function escapeHtml(str) {
  return String(str)
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function highlight(text, query) {
  const safe = escapeHtml(text);
  if (!query) return safe;
  const escapedQuery = query.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
  const regex = new RegExp(`(${escapedQuery})`, "gi");
  return safe.replace(regex, "<mark>$1</mark>");
}

function itemMatchesSearch(item, q) {
  if (!q) return true;
  const haystack = [item.title, item.desc, ...(item.keywords || [])].join(" ").toLowerCase();
  return haystack.includes(q.toLowerCase());
}

function stepMatchesFilter(step) {
  if (activeFilter === "new") return step.id === 7 || step.id === 8;
  if (activeFilter === "scale") return step.id === 9;
  const stats = getStepStats(step);
  if (activeFilter === "done") return stats.done === stats.total && stats.total > 0;
  if (activeFilter === "todo") return stats.done < stats.total;
  return true;
}

function updateTopProgress() {
  const { done, total, pct, completedSteps } = getOverallStats();
  document.getElementById("progress-count").textContent = `${done} / ${total} mục`;
  document.getElementById("ring-pct").textContent = `${pct}%`;
  document.getElementById("ring-fill").setAttribute("stroke-dasharray", `${pct}, 100`);
  document.getElementById("completed-steps-badge").textContent = `${completedSteps}/9 xong`;
}

function renderPipelineStrip() {
  const container = document.getElementById("pipeline-strip");
  container.innerHTML = ROADMAP_DATA.map((step) => {
    const stats = getStepStats(step);
    const tierClass = `tier-${step.tier}-border`;
    let miniBadge = "";
    if (step.badgeType === "new") miniBadge = `<span class="pipe-mini-badge">Mới</span>`;
    if (step.badgeType === "scale") miniBadge = `<span class="pipe-mini-badge scale">Scale</span>`;

    return `
      <a class="pipe-node ${tierClass}" href="#step-${step.id}" data-step-jump="${step.id}">
        <div class="pipe-top">
          <span class="pipe-num">BƯỚC 0${step.id}</span>
          ${miniBadge}
        </div>
        <div class="pipe-title">${escapeHtml(step.shortTitle)}</div>
        <div class="pipe-bar">
          <div class="pipe-bar-fill" style="width: ${stats.pct}%"></div>
        </div>
      </a>
    `;
  }).join("");
}

function renderSideNav() {
  const list = document.getElementById("side-nav-list");
  list.innerHTML = ROADMAP_DATA.map((step) => {
    const stats = getStepStats(step);
    const tierColor =
      step.tier === 1 ? "var(--tier-1)" : step.tier === 2 ? "var(--tier-2)" : "var(--tier-3)";
    return `
      <a class="side-link" href="#step-${step.id}">
        <span class="side-link-left">
          <span class="side-dot" style="background: ${tierColor}"></span>
          <span class="side-link-title">${step.id}. ${escapeHtml(step.shortTitle)}</span>
        </span>
        <span class="side-pct">${stats.done}/${stats.total}</span>
      </a>
    `;
  }).join("");
}

function renderTopicItem(item, stepId) {
  const checked = Boolean(state.checked[item.id]);
  const chips = (item.keywords || [])
    .map((kw) => `<span class="kw-chip">${highlight(kw, searchQuery)}</span>`)
    .join("");

  return `
    <div class="topic-item ${checked ? "checked" : ""}" data-item-id="${item.id}">
      <label class="topic-check-label">
        <input type="checkbox" class="topic-checkbox" data-check-id="${item.id}" ${checked ? "checked" : ""} />
        <span class="topic-text">
          <span class="topic-title">${highlight(item.title, searchQuery)}</span>
          <span class="topic-desc">${highlight(item.desc, searchQuery)}</span>
          <span class="topic-chips">${chips}</span>
        </span>
      </label>
      <button type="button" class="detail-btn" data-detail-step="${stepId}" data-detail-item="${item.id}">
        Chi tiết
      </button>
    </div>
  `;
}

function renderRoadmap() {
  const stream = document.getElementById("roadmap-stream");
  const emptyState = document.getElementById("empty-state");
  const q = searchQuery.trim().toLowerCase();

  let visibleCount = 0;
  let matchingTopicsTotal = 0;

  const htmlParts = ROADMAP_DATA.map((step) => {
    if (!stepMatchesFilter(step)) return "";

    const stepHeaderMatch =
      !q ||
      step.title.toLowerCase().includes(q) ||
      step.enTitle.toLowerCase().includes(q) ||
      step.summary.toLowerCase().includes(q);

    let coreItems = activeFilter === "advanced" ? [] : step.coreItems;
    let advItems = activeFilter === "core" ? [] : step.advItems;

    if (q && !stepHeaderMatch) {
      coreItems = coreItems.filter((it) => itemMatchesSearch(it, q));
      advItems = advItems.filter((it) => itemMatchesSearch(it, q));
      if (coreItems.length === 0 && advItems.length === 0) return "";
    }

    visibleCount += 1;
    matchingTopicsTotal += coreItems.length + advItems.length;

    const stats = getStepStats(step);
    const isComplete = stats.done === stats.total && stats.total > 0;
    const isCollapsed = Boolean(state.collapsed[step.id]) && !q;
    const tierBg = `tier-${step.tier}-bg`;
    const badgeCls =
      step.badgeType === "new" ? "new" : step.badgeType === "scale" ? "scale" : "";

    const coreSection = coreItems.length
      ? `
        <div class="track-box core-box">
          <div class="track-box-header">
            <h4 class="track-box-title">
              ${escapeHtml(step.coreTitle)}
              <span class="track-tag core">Nền tảng định hướng</span>
            </h4>
          </div>
          <div class="topics-list">
            ${coreItems.map((it) => renderTopicItem(it, step.id)).join("")}
          </div>
        </div>
      `
      : "";

    const advSection = advItems.length
      ? `
        <div class="track-box advanced-box">
          <div class="track-box-header">
            <h4 class="track-box-title">
              ${escapeHtml(step.advTitle)}
              <span class="track-tag adv">Chuyên sâu &amp; Hệ thống</span>
            </h4>
          </div>
          <div class="topics-list">
            ${advItems.map((it) => renderTopicItem(it, step.id)).join("")}
          </div>
        </div>
      `
      : "";

    const noteVal = escapeHtml(state.notes[step.id] || "");

    return `
      <article id="step-${step.id}" class="step-card ${isComplete ? "is-complete" : ""} ${isCollapsed ? "collapsed" : ""}">
        <div class="step-header" data-toggle-step="${step.id}">
          <div class="step-header-left">
            <div class="step-number ${tierBg}">0${step.id}</div>
            <div>
              <div class="step-badges">
                <span class="step-badge ${badgeCls}">${escapeHtml(step.badge)}</span>
                ${isComplete ? '<span class="step-badge" style="color: var(--tier-1); border-color: var(--tier-1)">✓ Hoàn thành</span>' : ""}
              </div>
              <h3 class="step-title">${highlight(step.title, searchQuery)}</h3>
              <p class="step-en">${highlight(step.enTitle, searchQuery)}</p>
            </div>
          </div>

          <div class="step-header-right">
            <div class="step-progress-wrap">
              <span class="step-progress-text">${stats.done}/${stats.total} mục (${stats.pct}%)</span>
              <div class="step-progress-bar">
                <div class="step-progress-fill" style="width: ${stats.pct}%"></div>
              </div>
            </div>
            <button type="button" class="chevron-btn" aria-label="Thu gọn hoặc mở rộng bước ${step.id}">▾</button>
          </div>
        </div>

        <div class="step-body">
          <p class="step-summary">${highlight(step.summary, searchQuery)}</p>
          <div class="columns-split">
            ${coreSection}
            ${advSection}
          </div>
          <div class="step-footer">
            <div class="note-input-wrap">
              <span title="Ghi chú cá nhân">📝</span>
              <input
                type="text"
                class="note-input"
                data-note-step="${step.id}"
                value="${noteVal}"
                placeholder="Ghi chú cá nhân cho Bước ${step.id} (tài liệu, bài tập, link GitHub)..."
              />
            </div>
            <button type="button" class="btn-secondary" data-mark-step="${step.id}">
              ${isComplete ? "Bỏ đánh dấu bước này" : "Hoàn thành toàn bộ bước"}
            </button>
          </div>
        </div>
      </article>
    `;
  });

  stream.innerHTML = htmlParts.join("");
  emptyState.classList.toggle("hidden", visibleCount > 0);

  const searchCountEl = document.getElementById("search-count");
  searchCountEl.textContent = q ? `${matchingTopicsTotal} chủ đề` : "";

  updateTopProgress();
  renderPipelineStrip();
  renderSideNav();
}

function openDetailModal(stepId, itemId) {
  const step = ROADMAP_DATA.find((s) => s.id === Number(stepId));
  if (!step) return;
  const item = getAllItems(step).find((it) => it.id === itemId);
  if (!item) return;

  document.getElementById("modal-badge").textContent = `Bước ${step.id} • ${step.badge}`;
  document.getElementById("modal-title").textContent = item.title;
  document.getElementById("modal-subtitle").textContent = step.enTitle;

  const focusList = (item.details?.focus || [])
    .map((f) => `<li>${escapeHtml(f)}</li>`)
    .join("");
  const chips = (item.keywords || [])
    .map((kw) => `<span class="kw-chip">${escapeHtml(kw)}</span>`)
    .join("");

  const isChecked = Boolean(state.checked[item.id]);

  document.getElementById("modal-body").innerHTML = `
    <div class="modal-section">
      <h4>Tổng quan</h4>
      <p>${escapeHtml(item.desc)}</p>
    </div>
    <div class="modal-section">
      <h4>Vai trò trong lộ trình 1 → n</h4>
      <p>${escapeHtml(item.details?.why || "")}</p>
    </div>
    <div class="modal-section">
      <h4>Trọng tâm cần nắm</h4>
      <ul>${focusList}</ul>
    </div>
    <div class="modal-section">
      <h4>Từ khóa cốt lõi</h4>
      <div class="topic-chips" style="margin-top: 6px;">${chips}</div>
    </div>
    <div style="display:flex; justify-content:flex-end; gap:10px; margin-top:4px;">
      <button type="button" class="btn-primary" id="modal-toggle-check" data-item-id="${item.id}">
        ${isChecked ? "✓ Đã hoàn thành (Bấm để bỏ)" : "Đánh dấu đã hoàn thành"}
      </button>
    </div>
  `;

  document.getElementById("detail-modal").classList.remove("hidden");
}

function closeDetailModal() {
  document.getElementById("detail-modal").classList.add("hidden");
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  document.getElementById("theme-icon").textContent = theme === "dark" ? "☀️" : "🌙";
  localStorage.setItem(THEME_KEY, theme);
}

function bindEvents() {
  document.getElementById("search-input").addEventListener("input", (e) => {
    searchQuery = e.target.value;
    renderRoadmap();
  });

  document.getElementById("filter-pills").addEventListener("click", (e) => {
    const btn = e.target.closest(".pill");
    if (!btn) return;
    document.querySelectorAll(".pill").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    activeFilter = btn.dataset.filter;
    renderRoadmap();
  });

  document.getElementById("expand-all-btn").addEventListener("click", () => {
    state.collapsed = {};
    saveState();
    renderRoadmap();
  });

  document.getElementById("collapse-all-btn").addEventListener("click", () => {
    ROADMAP_DATA.forEach((s) => {
      state.collapsed[s.id] = true;
    });
    saveState();
    renderRoadmap();
  });

  document.getElementById("reset-progress-btn").addEventListener("click", () => {
    if (!confirm("Đặt lại toàn bộ tiến độ đánh dấu và ghi chú?")) return;
    state = { checked: {}, collapsed: {}, notes: {} };
    saveState();
    renderRoadmap();
  });

  document.getElementById("clear-filters-btn").addEventListener("click", () => {
    searchQuery = "";
    activeFilter = "all";
    document.getElementById("search-input").value = "";
    document.querySelectorAll(".pill").forEach((p) => {
      p.classList.toggle("active", p.dataset.filter === "all");
    });
    renderRoadmap();
  });

  document.getElementById("theme-toggle").addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme") || "dark";
    applyTheme(current === "dark" ? "light" : "dark");
  });

  // Event delegation on roadmap stream
  const stream = document.getElementById("roadmap-stream");

  stream.addEventListener("change", (e) => {
    const cb = e.target.closest("[data-check-id]");
    if (cb) {
      const id = cb.dataset.checkId;
      state.checked[id] = cb.checked;
      saveState();
      renderRoadmap();
    }
  });

  stream.addEventListener("input", (e) => {
    const note = e.target.closest("[data-note-step]");
    if (note) {
      state.notes[note.dataset.noteStep] = note.value;
      saveState();
    }
  });

  stream.addEventListener("click", (e) => {
    const detailBtn = e.target.closest("[data-detail-item]");
    if (detailBtn) {
      openDetailModal(detailBtn.dataset.detailStep, detailBtn.dataset.detailItem);
      return;
    }

    const markStepBtn = e.target.closest("[data-mark-step]");
    if (markStepBtn) {
      const stepId = Number(markStepBtn.dataset.markStep);
      const step = ROADMAP_DATA.find((s) => s.id === stepId);
      if (!step) return;
      const stats = getStepStats(step);
      const nextVal = !(stats.done === stats.total && stats.total > 0);
      getAllItems(step).forEach((it) => {
        state.checked[it.id] = nextVal;
      });
      saveState();
      renderRoadmap();
      return;
    }

    const header = e.target.closest("[data-toggle-step]");
    if (header) {
      const stepId = header.dataset.toggleStep;
      state.collapsed[stepId] = !state.collapsed[stepId];
      saveState();
      renderRoadmap();
    }
  });

  // Modal events
  document.getElementById("modal-close").addEventListener("click", closeDetailModal);
  document.getElementById("modal-backdrop").addEventListener("click", closeDetailModal);
  document.getElementById("modal-body").addEventListener("click", (e) => {
    const toggleBtn = e.target.closest("#modal-toggle-check");
    if (!toggleBtn) return;
    const id = toggleBtn.dataset.itemId;
    state.checked[id] = !state.checked[id];
    saveState();
    renderRoadmap();
    closeDetailModal();
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeDetailModal();
  });
}

(function init() {
  const savedTheme = localStorage.getItem(THEME_KEY) || "dark";
  applyTheme(savedTheme);
  bindEvents();
  renderRoadmap();
})();
