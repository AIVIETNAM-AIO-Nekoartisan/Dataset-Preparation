import os
import pandas as pd
from openai import OpenAI
from tqdm import tqdm
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# ==========================================
#          CẤU HÌNH API DEEPSEEK
# ==========================================
# API key is read from the DEEPSEEK_API_KEY environment variable (không hardcode secret)
MAX_WORKERS = 50   # Số request chạy song song cùng lúc
RETRY_LIMIT = 3   # Số lần thử lại nếu bị lỗi

client = OpenAI(
    api_key=os.environ["DEEPSEEK_API_KEY"],
    base_url="https://api.deepseek.com"
)

# ==========================================
#     HÀM RÚT GỌN CAPTION QUA API
# ==========================================
def summarize_caption_deepseek(idx, long_caption):
    prompt = f"""
    You are a strict fashion data annotator. Your job is to rewrite and summarize the following product description into a concise English sentence of 20 to 30 words.

    STRICT GUIDELINES:
    1. Extract and include ONLY the following features IF AND ONLY IF they are explicitly mentioned in the original text:
       - Color
       - Clothing type
       - Pattern or Material
       - Text or Slogan printed on the item
       - Design details (form, cut, accessories)
    2. CRITICAL WARNING: If any of the features above are NOT present in the original description, DO NOT invent, assume, or add them. Absolutely NO hallucinations.
    3. Output format: A single factual descriptive sentence. No introductory phrases (e.g., "This is a..."), no explanations, no chat filler.
    4. Language: English.

    Original description: {long_caption}
    """

    for attempt in range(RETRY_LIMIT):
        try:
            response = client.chat.completions.create(
                model="deepseek-chat",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant specialized in fashion description."},
                    {"role": "user", "content": prompt}
                ],
                max_tokens=60,
                temperature=0.3
            )
            return idx, response.choices[0].message.content.strip().lower()
        except Exception as e:
            print(f"[idx={idx}] Lỗi lần {attempt+1}: {e}")
            time.sleep(1 * (attempt + 1))  

    # Sau RETRY_LIMIT lần vẫn lỗi → giữ nguyên caption gốc
    return idx, long_caption


# ==========================================
#          CHẠY XỬ LÝ TRÊN DỮ LIỆU
# ==========================================
df = pd.read_csv("fashion_similarity_scores.csv")
df["text"] = df["text"].astype(str)

# Tách thành 2 nhóm: cần gọi API và không cần
mask_long = df["text"].apply(lambda x: len(x.split()) > 30)
df_long = df[mask_long]
df_short = df[~mask_long]

print(f"Caption > 30 từ (cần gọi API): {len(df_long)}")
print(f"Caption ≤ 30 từ (giữ nguyên): {len(df_short)}")

# Kết quả lưu dạng dict: {idx: new_caption}
results = {}

print(f"Bắt đầu chuẩn hóa caption song song ({MAX_WORKERS} workers)...")

with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
    futures = {
        executor.submit(summarize_caption_deepseek, idx, row["text"]): idx
        for idx, row in df_long.iterrows()
    }

    for future in tqdm(as_completed(futures), total=len(futures)):
        idx, new_caption = future.result()
        results[idx] = new_caption

# Gắn kết quả vào DataFrame
df["cleaned_caption"] = df["text"].str.lower()          
for idx, new_caption in results.items():
    df.at[idx, "cleaned_caption"] = new_caption       # ghi đè các dòng đã được tóm tắt

df.to_csv("fashion_summarized.csv", index=False)
print("Hoàn tất! Đã lưu tại 'fashion_summarized.csv'")
