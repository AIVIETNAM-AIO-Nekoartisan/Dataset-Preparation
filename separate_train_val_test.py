import pandas as pd
import numpy as np

# xáo trộn dữ liệu để đảm bảo tính ngẫu nhiên
high_score_df = pd.read_csv('cleaned_fashion_dataset/samples_for_test.csv')
high_score_df = high_score_df.sample(frac=1, random_state=42).reset_index(drop=True)

# Xác định điểm cắt (split point)
train_end = int(len(high_score_df) * 0.8)
val_end = int(len(high_score_df) * 0.9)

# Chia tập dữ liệu
train_df = high_score_df.iloc[:train_end]
val_df = high_score_df.iloc[train_end:val_end]
test_df = high_score_df.iloc[val_end:]

# Xuất file
train_df.to_csv('cleaned_fashion_dataset/ML_test/train.csv')
val_df.to_csv('cleaned_fashion_dataset/ML_test/val.csv')
test_df.to_csv('cleaned_fashion_dataset/ML_test/test.csv')

print(f"Tổng số mẫu: {len(high_score_df)}")
print(f"Train: {len(train_df)}")
print(f"Validation: {len(val_df)}")
print(f"Test: {len(test_df)}")