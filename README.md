# Hệ thống Phân loại Sản phẩm Thời trang Đa phương thức (Multi-Modal Fusion)

Đồ án cuối kỳ môn **Dữ liệu lớn (Big Data)** — Trường Đại học Công nghiệp TP.HCM (IUH).

## 1. Giới thiệu dự án

Trong thương mại điện tử, việc phân loại mục đích sử dụng của sản phẩm thời trang (*Casual, Ethnic, Formal, Sports*) thường gặp nhiều khó khăn nếu chỉ dựa vào một nguồn dữ liệu đơn lẻ (tiêu đề ngắn gọn, mơ hồ hoặc thiếu thông tin thị giác).

Dự án này xây dựng một hệ thống hoàn chỉnh kết hợp **Kỹ thuật Dữ liệu lớn (Big Data Engineering)** và **Học sâu Đa phương thức (Multi-Modal Deep Learning)**:
* **Xử lý & Quản trị dữ liệu lớn (Medallion Lakehouse):** Sử dụng **Apache PySpark** và **Delta Lake** (Bronze → Silver → Gold) trên Google Colab/Drive để làm sạch 43.982 bản ghi hợp lệ, chống rò rỉ dữ liệu (`split_ids.csv`, `seed=42`, tỷ lệ 70/15/15), phân vùng theo tập dữ liệu và tối ưu truy vấn bằng `OPTIMIZE ZORDER BY (label_idx)`.
* **Mô hình học sâu đa phương thức (Multi-Modal Fusion):** Kết hợp đồng thời 3 nguồn thông tin bằng chiến lược hợp nhất cấp trung (*Mid-Level Feature Concatenation*):
  * **Nhánh Hình ảnh:** ResNet-50 (trích xuất ngoại tuyến, 2048-d) → `LayerNorm(2048)`.
  * **Nhánh Văn bản:** DistilBERT `[CLS]` (trích xuất ngoại tuyến, 768-d) → `LayerNorm(768)`.
  * **Nhánh Dữ liệu bảng:** 7 thuộc tính metadata (One-Hot + StandardScaler, 245-d) → `Linear(245 → 64)` + `LayerNorm` + `ReLU` + `Dropout(0.3)`.
  * **Khối hợp nhất & Phân loại:** Nối vector `2880-d` → MLP (`512 → 256 → 4`), huấn luyện với `CrossEntropyLoss` có trọng số lớp căn bậc hai làm mịn (*Smoothed Square-Root Class Weights*) để xử lý mất cân bằng dữ liệu.

## 2. Thành viên thực hiện

| STT | Họ và tên | MSSV | Vai trò chính |
| :---: | :--- | :---: | :--- |
| 1 | **Nguyễn Vũ Hà** | 23705991 | Quản lý dự án (PM), Data Engineering (PySpark/Delta Lake), Evaluation, Ablation Study & Báo cáo |
| 2 | **Nguyễn Huỳnh Nhật Tân** | *(Điền MSSV)* | Deep Learning (PyTorch), Trích xuất đặc trưng, Huấn luyện & Tinh chỉnh Fusion, Demo & Slide |

## 3. Kết quả thực nghiệm (Tập Test độc lập — 6.598 mẫu)

| Mô hình | Accuracy | Macro Precision | Macro Recall | Macro F1-Score |
| :--- | :---: | :---: | :---: | :---: |
| Text Baseline (Đơn phương thức) | 0.9210 | 0.8252 | 0.9092 | 0.8623 |
| Multi-Modal Fusion (Không `articleType`) | 0.9371 | 0.8729 | 0.9070 | 0.8889 |
| Ablation 1 (Image + Text) | 0.9465 | 0.9050 | 0.8984 | 0.9016 |
| Ablation 2 (Image + Tabular) | 0.9488 | 0.9061 | 0.9054 | 0.9057 |
| Ablation 3 (Text + Tabular) | 0.9557 | 0.9036 | 0.9317 | 0.9170 |
| **Ablation 4 (Full Fusion — Đề xuất)** | **0.9583** | **0.9253** | **0.9164** | **0.9207** |

**Điểm nổi bật:** Mô hình **Full Fusion** vượt trội **+3,73%** Accuracy và **+5,84%** Macro F1-Score so với Text Baseline, khắc phục chính xác **364 trường hợp** mà mô hình chỉ dùng văn bản dự đoán sai.

## 4. Cấu trúc thư mục

```text
Multimodal-Fusion/
├── docs/               # Data Contract, sơ đồ kiến trúc Big Data & Multi-Modal
├── etl/                # Notebook PySpark ETL & Delta Lake (Bronze → Silver → Gold)
├── src/                # Mã nguồn PyTorch (dataset, extract_features, models, train, evaluate)
├── notebooks/          # Các notebook EDA, Baselines, Fusion & Ablation Study
├── results/            # Bảng tổng hợp metrics.csv và biểu đồ phân tích lỗi
├── app/                # Ứng dụng Demo (Gradio/Streamlit)
├── requirements.txt    # Danh sách thư viện cần thiết
└── README.md