# Preparing Dataset — Bộ dữ liệu ảnh–văn bản thời trang cho Mini-CLIP

Repository này chứa **pipeline chuẩn bị dữ liệu** dùng để xây dựng bộ dữ liệu ảnh–caption thời trang
cho dự án [Mini-CLIP](https://github.com/Nekoartisan/Mini-CLIP) (truy xuất ảnh–văn bản bằng học tương
phản). Pipeline tổng hợp ảnh và caption thời trang từ các nguồn công khai, làm sạch và chuẩn hóa,
lọc bỏ các cặp ảnh–caption liên kết yếu, chuẩn hóa caption nhiễu bằng LLM, và tạo ra các tập
`train` / `val` / `test` cuối cùng để đưa vào mô hình.

> **Về dung lượng.** Ảnh thô và bộ dữ liệu đầy đủ có dung lượng lớn nên được lưu trên Kaggle (xem link
> ở cuối). Repo này chỉ chứa **mã nguồn và hướng dẫn** để tái lập bộ dữ liệu, kèm các file CSV điểm số
> trung gian.

---

## Tổng quan pipeline

```
[Ảnh Kaggle]              [Hugging Face: Marqo/fashion200k]
      │                              │
      ▼                              ▼
 làm sạch ảnh &            lọc format + tính hợp lệ
 resize 224×224            của caption
 (kg_*.jpg)                        │
                                   ▼
                         chấm điểm tương đồng
                         FashionCLIP (ảnh ↔ caption)
                                   │
                                   ▼
                         lọc theo ngưỡng điểm
                         (giữ score > 0.25 → 0.28)
                                   │
                                   ▼
                         chuẩn hóa caption bằng
                         DeepSeek (dài → ngắn gọn)
                                   │
                                   ▼
                         chia 80 / 10 / 10
                         train.csv / val.csv / test.csv
```

Mỗi ảnh được đặt tiền tố theo nguồn (`kg_` cho Kaggle, `hf_` cho Hugging Face) để có thể gộp các tập
mà không trùng tên file. Tất cả ảnh được mã hóa lại về `224×224` RGB JPEG — kích thước đầu vào chuẩn
của CLIP / ResNet / ViT.

---

## Cấu trúc repository

| Đường dẫn | Vai trò |
|-----------|---------|
| `Kaggle/Dataset_kagglehub.py` | Tải dataset `tuannguyenvananh/fashion-crawled-images` qua `kagglehub`. |
| `Kaggle/Image_processing.py` | Làm sạch và resize ảnh Kaggle về `224×224` (xử lý mode P/RGBA/CMYK, ghép phần trong suốt lên nền trắng), song song hóa bằng `ProcessPoolExecutor`; xuất `kg_{idx}.jpg` và ghi log ảnh lỗi vào `failed_images_kaggle.txt`. |
| `Hugging_face/Dataset_hf.py` | Tải `Marqo/fashion200k`, lọc caption hợp lệ, chấm điểm từng cặp ảnh–caption bằng **FashionCLIP** (`patrickjohncyh/fashion-clip`), giữ các cặp trên ngưỡng tương đồng, resize/xuất ảnh (`hf_{idx}.jpg`) và ghi `score_hf.csv`. |
| `Hugging_face/score_hf.csv` | Kết quả từng cặp: `image_path`, `caption`, `similarity_score`. |
| `Hugging_face/error.csv` | Các dòng bị loại khi kiểm tra format/caption/ảnh. |
| `Deepseek_caption.py` | Viết lại các caption quá dài (> 30 từ) thành câu tiếng Anh ngắn gọn, trung thực (20–30 từ) qua API DeepSeek, với prompt chống "bịa" nghiêm ngặt; caption ngắn giữ nguyên. Chạy song song, có retry. |
| `Read_scores.py` | Phân tích phân bố điểm tương đồng và tách thành nhóm *loại bỏ* (< 0.25) và nhóm *cần xem lại* (0.25–0.28) để kiểm tra chất lượng. |
| `separable_test_ml.py` | Giữ các cặp chất lượng cao (score > 0.28) thành `samples_for_test.csv` — nguồn dữ liệu để train/đánh giá mô hình. |
| `separate_train_val_test.py` | Xáo trộn (`random_state=42`) và chia dữ liệu **80 / 10 / 10** thành `train.csv`, `val.csv`, `test.csv`. |

---

## Chi tiết các bước xử lý

1. **Thu thập & chuẩn hóa ảnh.** Ảnh Kaggle được tải về và, cùng với ảnh Fashion200k từ Hugging Face,
   được chuyển RGB và resize về `224×224` (Lanczos, JPEG). Ảnh hỏng/không đọc được sẽ được ghi log và
   loại bỏ.

2. **Lọc caption hợp lệ.** Caption được viết thường, bỏ dấu nháy và khoảng trắng thừa. Loại các caption
   quá ngắn hoặc chỉ gồm token vô nghĩa (`the`, `a`, `product`, `item`, `image`, `photo`, `picture`,
   `untitled`).

3. **Chấm điểm tương đồng FashionCLIP.** Với mỗi cặp ảnh–caption, embedding FashionCLIP được chuẩn hóa
   L2 và tính cosine similarity theo batch trên GPU/MPS/CPU. Điểm này đo mức độ caption thực sự khớp
   với ảnh.

4. **Lọc theo ngưỡng.** Lọc cặp theo điểm tương đồng — cắt sơ bộ ở **0.25** và cắt chặt hơn ở **0.28**
   cho tập huấn luyện cuối — để loại các nhãn dương nhiễu/không khớp gây hại cho học tương phản.

5. **Chuẩn hóa caption (LLM).** Các mô tả Fashion200k dài, dạng tag được DeepSeek viết lại thành câu
   ngắn, tự nhiên, đúng sự thật. Prompt cấm thêm bất kỳ thuộc tính nào không có trong văn bản gốc
   (không bịa màu sắc, chất liệu, họa tiết...).

6. **Chia train / val / test.** Dữ liệu sau xử lý được xáo trộn với seed cố định và chia 80 / 10 / 10
   thành các file CSV có cột `image_filename`/`image_path` và `caption`, sẵn sàng cho `MiniCLIPDataset`
   trong repository Mini-CLIP.

---

## Cài đặt

```bash
pip install kagglehub datasets transformers torch pillow pandas tqdm openai
```

Một số script gọi API bên ngoài (DeepSeek). Hãy cung cấp khóa API qua **biến môi trường**, không
hardcode trực tiếp trong mã nguồn.

---

## Dataset

Do dung lượng lớn, dataset được lưu trên Kaggle:

👉 [Link đến dataset Kaggle](https://www.kaggle.com/your-dataset-link)

Repo này chỉ chứa code, các CSV điểm số trung gian và hướng dẫn tái lập bộ dữ liệu.
