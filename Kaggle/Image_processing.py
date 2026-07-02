from PIL import Image
import os
import shutil
import time
import warnings
from tqdm import tqdm
from concurrent.futures import ProcessPoolExecutor

# ==========================================
#       CẤU HÌNH THÔNG SỐ VÀ ĐẦU RA
# ==========================================
TARGET_SIZE = (224, 224) # Kích thước chuẩn cho các mô hình Vision (CLIP, ResNet, ViT)
INPUT_DIR = r"C:\Users\Admin\.cache\kagglehub\datasets\tuannguyenvananh\fashion-crawled-images\versions\1\images"
OUTPUT_DIR = "Kaggle/img_clean/"
LOG_FILE = "Kaggle/failed_images_kaggle.txt"

# Danh sách lưu các file bị lỗi cấu trúc dữ liệu
failed_images = []

# ==========================================
#   HÀM XỬ LÝ VÀ TÁI TẠO CẤU TRÚC THƯ MỤC
# ==========================================
def clean_and_resize_image(image_info):
    """
    Nhận vào tuple (idx, full_input_path, output_dir, target_size).
    Tên file output: kg_{idx}.jpg — đồng bộ với cách đặt tên hf_{idx}.jpg của HuggingFace.
    Trả về (True, output_filename) nếu thành công, (False, error_msg) nếu lỗi.
    """
    idx, full_input_path, output_dir, target_size = image_info

    output_filename  = f"kg_{idx}.jpg"
    full_output_path = os.path.join(output_dir, output_filename)

    # Nếu file đã tồn tại trong thư mục output thì sẽ dừng lại
    if os.path.exists(full_output_path):
        return True, None

    try:
        # Tắt các PIL warning không ảnh hưởng đến chất lượng output:
        # - Palette images with Transparency
        # - Corrupt EXIF data
        warnings.filterwarnings("ignore", category=UserWarning, module="PIL")
        warnings.filterwarnings("ignore", category=UserWarning, module="PIL.TiffImagePlugin")

        with Image.open(full_input_path) as img:
            # Xử lý đúng các trường hợp mode đặc biệt trước khi convert RGB:
            # - Mode P (Palette) với transparency → convert RGBA trước để giữ alpha đúng
            # - Mode RGBA → dán lên nền trắng trước khi convert RGB (tránh viền đen)
            # - Các mode còn lại (L, CMYK, ...) → convert thẳng sang RGB
            if img.mode == 'P':
                img = img.convert('RGBA')

            if img.mode == 'RGBA':
                background = Image.new('RGB', img.size, (255, 255, 255))
                background.paste(img, mask=img.split()[3])   # dùng kênh alpha làm mask
                img = background
            elif img.mode != 'RGB':
                img = img.convert('RGB')

            img = img.resize(target_size, Image.Resampling.LANCZOS)
            img.save(full_output_path, format="JPEG", quality=90, optimize=True)
        return True, None
    except Exception as e:
        return False, f"[idx={idx}] {full_input_path}: {str(e)}"

# ==========================================
# TIẾN TRÌNH CHÍNH
# ==========================================
if __name__ == "__main__":
    if not os.path.exists(INPUT_DIR):
        print(f"Lỗi: Không tìm thấy thư mục gốc '{INPUT_DIR}'")
        exit()

    # Xóa toàn bộ thư mục output cũ (nếu có) trước khi tạo lại từ đầu
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Đang quét toàn bộ thư mục ảnh...")
    start_scan = time.time()

    all_image_paths  = []
    valid_extensions = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

    for root, dirs, files in os.walk(INPUT_DIR):
        for file in sorted(files):              # sort để index ổn định giữa các lần chạy
            if file.lower().endswith(valid_extensions):
                all_image_paths.append(os.path.join(root, file))

    print(f"Quét xong trong {time.time() - start_scan:.2f} giây.")
    print(f"Tìm thấy {len(all_image_paths)} ảnh.")

    if not all_image_paths:
        print("Không có ảnh nào để xử lý.")
        exit()

    # Đóng gói thành tuple để truyền vào ProcessPoolExecutor
    # (idx, full_input_path, output_dir, target_size)
    tasks = [
        (idx, path, OUTPUT_DIR, TARGET_SIZE)
        for idx, path in enumerate(all_image_paths)
    ]

    num_workers = min(12, os.cpu_count())
    batch_size = 20000  # Xử lý theo lô để giải phóng RAM

    success_count = 0
    failed_logs = []

    print(f"Bắt đầu xử lý ảnh bằng ProcessPoolExecutor ({num_workers} cores)...")
    start_process = time.time()

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        for i in range(0, len(all_image_paths), batch_size):
            batch = tasks[i:i+batch_size]
            current_batch_num = (i // batch_size) + 1
            total_batches = (len(tasks) + batch_size - 1) // batch_size
            
            print(f"\nĐang xử lý Batch {current_batch_num}/{total_batches} (Ảnh {i} -> {i + len(batch) - 1})")
            
            results = list(tqdm(
                executor.map(clean_and_resize_image, batch), 
                total=len(batch), 
                desc=f"Tiến độ Batch {current_batch_num}"
            ))
            
            # Gom kết quả từ Batch vừa chạy xong
            for success, err_msg in results:
                if success:
                    success_count += 1
                if err_msg:
                    failed_logs.append(err_msg)
                    
            # Tự động giải phóng bớt bộ nhớ list kết quả của batch cũ
            del results

    # ==========================================
    # GHI LOG LỖI VÀ TỔNG KẾT
    # ==========================================
    if failed_logs:
        with open(LOG_FILE, "w", encoding="utf-8") as f:
            for log in failed_logs:
                f.write(log + "\n")
        print(f"\nPhát hiện {len(failed_logs)} ảnh lỗi. Chi tiết đã được ghi vào file '{LOG_FILE}'")

    total_duration = time.time() - start_process
    avg = total_duration / len(all_image_paths) if all_image_paths else 0

    print("\n" + "=" * 60)
    print("=== HOÀN TẤT TIỀN XỬ LÝ DỮ LIỆU ===")
    print("=" * 60)
    print(f"Thư mục đầu ra: {os.path.abspath(OUTPUT_DIR)}")
    print(f"Tên file: gh_0.jpg → gh_{len(all_image_paths)-1}.jpg")
    print(f"Thành công: {success_count:,} / {len(all_image_paths):,} ảnh")
    print(f"Thất bại: {len(failed_logs):,} ảnh")
    print(f"Tổng thời gian chạy: {total_duration:.2f} giây (Trung bình: {avg:.4f}s/ảnh)")
    print("=" * 60)

    # ==========================================
    # XOÁ CÁC FILE OUTPUT TƯƠNG ỨNG VỚI LOG LỖI
    # ==========================================
    if failed_logs:
        deleted_count = 0
        for log in failed_logs:
            if "idx=" in log:
                try:
                    idx_str = log.split("idx=")[1].split("]")[0]
                    idx = int(idx_str)
                    output_filename = f"kg_{idx}.jpg"
                    file_path = os.path.join(OUTPUT_DIR, output_filename)
                    if os.path.exists(file_path):
                        os.remove(file_path)
                        deleted_count += 1
                except Exception as e:
                    print(f"⚠️ Không thể xoá file từ log: {log} ({e})")

        print(f"\n🧹 Đã xoá {deleted_count} file lỗi khỏi thư mục output.")
