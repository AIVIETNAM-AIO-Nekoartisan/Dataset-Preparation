import os
import kagglehub

print("🚀 Bắt đầu tải dataset từ Kaggle (Vui lòng đợi)...")
# Tải phiên bản mới nhất của dataset
download_path = kagglehub.dataset_download("tuannguyenvananh/fashion-crawled-images")

print("\n" + "="*50)
print("✅ TẢI THÀNH CÔNG!")
print(f"📍 Đường dẫn thư mục Kaggle lưu trên máy bạn:\n   {download_path}")
print("="*50)

# Kiểm tra nhanh cấu trúc bên trong bộ dữ liệu vừa tải
print("\n🔍 Cấu trúc bề nổi của dataset gồm:")
try:
    items = os.listdir(download_path)
    for item in items[:10]:  # In thử tối đa 10 mục đầu tiên
        item_path = os.path.join(download_path, item)
        if os.path.isdir(item_path):
            print(f" 📁 [Thư mục con] -> {item}")
        else:
            print(f" 📄 [File]        -> {item}")
    if len(items) > 10:
        print(" ... và một số file/thư mục khác.")
except Exception as e:
    print(f"Không thể quét thư mục: {e}")