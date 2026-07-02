import pandas as pd

df = pd.read_csv("fashion_similarity_scores.csv")

print(df['similarity_score'].describe())

# Tạo nhóm "Cần loại bỏ/Sửa" (Dưới 0.25)
# Đây thường là những cặp không liên quan, rác dữ liệu hoặc ảnh bị lỗi
low_score_df = df[df['similarity_score'] < 0.25]
low_score_df.to_csv('check_score_0.25.csv', index_label='original_index')

# Tạo nhóm "Cần kiểm tra kỹ" (Từ 0.25 đến 0.28)
# Đây là vùng "nhạy cảm", mô hình đang phân vân, cần xem lại để hiểu tại sao
suspicious_df = df[(df['similarity_score'] >= 0.25) & (df['similarity_score'] <= 0.28)]
suspicious_df.to_csv('check_score_0.25_0.28.csv', index_label='original_index')

# In ra thông báo để bạn biết đã trích xuất được bao nhiêu mẫu
print(f"Số lượng mẫu dưới 0.25: {len(low_score_df)}")
print(f"Số lượng mẫu từ 0.25 đến 0.28: {len(suspicious_df)}")
