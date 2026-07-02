from datasets import load_dataset
import pandas as pd
from PIL import Image
import io
import os
import torch
import shutil
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from transformers import CLIPProcessor, CLIPModel

# ==========================================
#       CẤU HÌNH THÔNG SỐ VÀ ĐẦU RA
# ==========================================
TARGET_SIZE = (224, 224) # Kích thước chuẩn cho các mô hình Vision (CLIP, ResNet, ViT)
OUTPUT_DIR = "Hugging_face/images"
CSV_OUTPUT_PATH = "Hugging_face/score_hf.csv"
THRESHOLD = 0.25

# Xóa toàn bộ thư mục output cũ (nếu có) trước khi tạo lại từ đầu
if os.path.exists(OUTPUT_DIR):
    shutil.rmtree(OUTPUT_DIR)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Tạo thư mục chứa ảnh nếu chưa có
os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================================
#    KIỂM TRA ĐỊNH DẠNG VÀ LỌC CAPTION
# =========================================
def is_valid_caption(caption):
    '''
        Hàm để check caption có ý nghĩa không
    '''
    caption = str(caption).strip().lower()

    # Quá ngắn đến mức không thể chứa thông tin (ví dụ dưới 3 ký tự hoặc chỉ có 1 từ vô nghĩa)
    if len(caption) < 4:
        return False
    
    # Danh sách các từ khóa rác, không mang giá trị phân loại thời trang
    trash_words = ["the", "a", "product", "item", "image", "photo", "picture", "untitled"]
    if caption in trash_words:
        return False
    
    return True

print("Đang tải dataset Marqo/fashion200k...")
ds = load_dataset("Marqo/fashion200k")
df = ds['data'].to_pandas()

errors = []

# Khởi tạo list lưu index sạch
valid_indices = []

for idx, row in tqdm(df.iterrows(), total=len(df), desc="Checking Format"):
    caption_raw = row['text']
    img_dict = row['image']

    # Check caption
    if not isinstance(caption_raw, str) or caption_raw.strip() == "":
        errors.append((idx, "Caption is not valid"))
        continue

    # Clean caption
    caption_clean = caption_raw.strip().lower()
    caption_clean = caption_clean.strip("'")
    caption_clean = caption_clean.strip('"')
    caption_clean = caption_clean.replace('"', '')
    caption_clean = ' '.join(caption_clean.split())

    # Check valid caption 
    if not is_valid_caption(caption_clean):
        errors.append((idx, "Caption is not valid"))
        continue

    # Check image
    try:
        img = Image.open(io.BytesIO(img_dict['bytes']))
        img.verify()   # Kiểm tra xem ảnh có hợp lệ
        valid_indices.append(idx)
        df.at[idx, 'text'] = caption_clean
    except Exception as e:
        errors.append((idx, f"Image error: {e}"))

# xuất kết quả ra file CSV
errors_df = pd.DataFrame(errors, columns=['row_index', 'error'])
errors_df.to_csv("Hugging_face/error.csv", index=False)

# Lọc bỏ dòng lỗi, lấy các dòng hợp lệ
df_valid = df.loc[valid_indices].reset_index(drop=True)
print(f"\nSố lượng mẫu hợp lệ Format đưa vào mô hình: {len(df_valid)}")


# =========================================================================================
#    DÙNG MÔ HÌNH FASHION-CLIP ĐỂ TÍNH ĐỘ TƯƠNG QUAN VÀ TÍNH ĐIỂM CÁC CẶP CAPTION-IMAGE
# =========================================================================================

# Tự động nhận diện phần cứng tối ưu nhất hiện có (CUDA, MPS của Mac hoặc CPU)
device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print(f"Thiết bị đang sử dụng để tính toán: {device}")

model_name = "patrickjohncyh/fashion-clip"
model = CLIPModel.from_pretrained(model_name).to(device)
processor = CLIPProcessor.from_pretrained(model_name)

# Xây dựng Dataset và Dataloader
class FashionDataset(Dataset):
    def __init__(self, dataframe):
        self.df = dataframe

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        return idx, row['image']['bytes'], row['text']
    
def collate_fn(batch):
    images = []
    texts = []
    indices = []
    for idx, img_bytes, text in batch:
        try:
            # Đảm bảo ảnh ở định dạng RGB trước khi tokenize
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            images.append(img)
            texts.append(text)
            indices.append(idx)
        except Exception:
            continue  # Bỏ qua nếu có lỗi phát sinh đột xuất khi đọc ảnh
    
    # Ép các ảnh và text trong batch về cùng kích thước ma trận phù hợp với mô hình
    inputs = processor(text=texts, images=images, return_tensors="pt", padding=True, truncation=True, max_length=77)
    return inputs, texts, indices

# Điều chỉnh Batch size phù hợp với cấu hình của máy:
BATCH_SIZE = 128 
df_valid = df_valid.reset_index(drop=True)
dataset = FashionDataset(df_valid)
dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn, num_workers=0)

# Trích xuất và tính điểm
model.eval()
similarity_scores = [None] * len(df_valid)

print("Bắt đầu quét qua dữ liệu và tính độ tương đồng.")
with torch.no_grad():
    for batch_inputs, batch_texts, batch_indices in tqdm(dataloader):
        # Đẩy toàn bộ tensor của batch vào thiết bị xử lý (GPU/CPU)
        inputs = {k: v.to(device) for k, v in batch_inputs.items()}
        
        # Trích xuất đặc trưng vector (Embeddings) của Ảnh và Text
        outputs = model(**inputs)
        image_embeds = outputs.image_embeds
        text_embeds = outputs.text_embeds
        
        # Chuẩn hóa vector về dạng L2 Norm để tính chính xác hệ số Cosine
        image_embeds = image_embeds / image_embeds.norm(p=2, dim=-1, keepdim=True)
        text_embeds = text_embeds / text_embeds.norm(p=2, dim=-1, keepdim=True)
        
        # Nhân ma trận cặp tương ứng (Element-wise) để lấy Cosine Similarity của từng cặp ảnh-caption
        similarity = (image_embeds * text_embeds).sum(dim=-1).cpu().tolist()
        
        # Gắn điểm về đúng vị trí index gốc trong df_valid
        for i, score in zip(batch_indices, similarity):
            similarity_scores[i] = score

# Gắn điểm vào df_valid
df_valid['similarity_score'] = similarity_scores

# Loại các dòng bị lỗi đọc ảnh ngay tại bước tính embedding (nếu có)
n_before = len(df_valid)
df_valid = df_valid[df_valid['similarity_score'].notna()].reset_index(drop=True)
print(f"Loại bỏ {n_before - len(df_valid)} dòng do lỗi đọc ảnh khi tính embedding.")

# Loại bỏ các mẫu có điểm dưới ngưỡng (< 0.25)
df_valid = df_valid[df_valid['similarity_score'] > THRESHOLD].reset_index(drop=True)
print(f"Số mẫu còn lại sau khi lọc score > {THRESHOLD}: {len(df_valid)}")

# =================================
#    ĐỒNG BỘ SIZE & XUẤT DỮ LIỆU
# =================================
# df_final = df_valid.copy()
final_metadata = []

print(f"Bắt đầu đồng bộ Resize {TARGET_SIZE} và xuất ảnh ra '{OUTPUT_DIR}'...")
for idx, row in tqdm(df_valid.iterrows(), total=len(df_valid), desc="Exporting Images"):
    try:
        # Đọc ảnh và chuyển hệ màu
        img = Image.open(io.BytesIO(row['image']['bytes']))
        if img.mode != 'RGB':
            img = img.convert('RGB')
            
        # Resize với LANCZOS
        img_resized = img.resize(TARGET_SIZE, Image.Resampling.LANCZOS)
        
        # Đặt tên file là index hiện tại để dễ tracking
        filename = f"hf_{idx}.jpg"   # prefix hf_ để tránh trùng với dataset khác
        save_path = os.path.join(OUTPUT_DIR, filename)
        
        # Lưu file
        img_resized.save(save_path, format="JPEG", quality=95)
        
        # Ghi nhận metadata cho CSV
        final_metadata.append({
            'image_path': os.path.join(OUTPUT_DIR, filename),
            'caption': row['text'],
            'similarity_score': row['similarity_score']
        })
        
    except Exception as e:
        print(f"Lỗi khi xuất ảnh tại index {idx}: {e}")

# Lưu CSV
metadata_df = pd.DataFrame(final_metadata)
metadata_df.to_csv(CSV_OUTPUT_PATH, index=False)

print(f"\nHOÀN TẤT!")
print(f"Tổng mẫu xuất ra : {len(metadata_df):,}")
print(f"Thư mục ảnh : {os.path.abspath(OUTPUT_DIR)}/")
print(f"File CSV : {CSV_OUTPUT_PATH}")





