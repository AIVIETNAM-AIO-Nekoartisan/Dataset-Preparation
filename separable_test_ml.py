import pandas as pd

df = pd.read_csv("cleaned_fashion_dataset/final_captions.csv")

print(df['similarity_score'].describe())

# Tạo nhóm "Cần loại bỏ/Sửa" (Dưới 0.25)
# Đây thường là những cặp không liên quan, rác dữ liệu hoặc ảnh bị lỗi
high_score_df = df[df['similarity_score'] > 0.28]
high_score_df.to_csv('cleaned_fashion_dataset/samples_for_test.csv', index=False)


# In ra thông báo để bạn biết đã trích xuất được bao nhiêu mẫu
print(f"Số lượng mẫu trên 0.28: {len(high_score_df)}")

