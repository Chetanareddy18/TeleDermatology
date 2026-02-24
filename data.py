import os
import pandas as pd
import shutil
from sklearn.model_selection import train_test_split

BASE_DIR = "data"
IMG_DIR1 = os.path.join(BASE_DIR, "HAM10000_images_part_1")
IMG_DIR2 = os.path.join(BASE_DIR, "HAM10000_images_part_2")
METADATA_PATH = os.path.join(BASE_DIR, "HAM10000_metadata.csv")

OUTPUT_DIR = "dataset"

# 1️⃣ Load metadata
df = pd.read_csv(METADATA_PATH)

print("Total samples:", len(df))
print("Classes:\n", df["dx"].value_counts())

# 2️⃣ Keep only required columns
df = df[["image_id", "dx"]]

# 3️⃣ Stratified split
train_df, temp_df = train_test_split(
    df,
    test_size=0.3,
    stratify=df["dx"],
    random_state=42
)

val_df, test_df = train_test_split(
    temp_df,
    test_size=0.5,
    stratify=temp_df["dx"],
    random_state=42
)

print("Train:", len(train_df))
print("Val:", len(val_df))
print("Test:", len(test_df))

# 4️⃣ Create folder structure
for split in ["train", "val", "test"]:
    for cls in df["dx"].unique():
        os.makedirs(os.path.join(OUTPUT_DIR, split, cls), exist_ok=True)

# 5️⃣ Copy images
def copy_images(dataframe, split):
    for _, row in dataframe.iterrows():
        img_name = row["image_id"] + ".jpg"
        label = row["dx"]

        src_path = os.path.join(IMG_DIR1, img_name)
        if not os.path.exists(src_path):
            src_path = os.path.join(IMG_DIR2, img_name)

        dst_path = os.path.join(OUTPUT_DIR, split, label, img_name)

        shutil.copy(src_path, dst_path)

copy_images(train_df, "train")
copy_images(val_df, "val")
copy_images(test_df, "test")

print("✅ Dataset prepared successfully!")
