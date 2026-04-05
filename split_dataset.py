import os
import shutil
import random

# ========================
# PATHS
# ========================
SOURCE = "datasets/combined"
DEST = "datasets"

# SPLIT RATIO
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# ========================
# CREATE FOLDERS
# ========================
for split in ["train", "val", "test"]:
    split_path = os.path.join(DEST, split)
    os.makedirs(split_path, exist_ok=True)

# ========================
# PROCESS EACH CLASS
# ========================
classes = os.listdir(SOURCE)

for cls in classes:
    class_path = os.path.join(SOURCE, cls)

    if not os.path.isdir(class_path):
        continue

    images = os.listdir(class_path)
    random.shuffle(images)

    total = len(images)

    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    train_imgs = images[:train_end]
    val_imgs = images[train_end:val_end]
    test_imgs = images[val_end:]

    # CREATE CLASS FOLDERS
    for split in ["train", "val", "test"]:
        os.makedirs(os.path.join(DEST, split, cls), exist_ok=True)

    # COPY FILES
    for img in train_imgs:
        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(DEST, "train", cls, img)
        )

    for img in val_imgs:
        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(DEST, "val", cls, img)
        )

    for img in test_imgs:
        shutil.copy(
            os.path.join(class_path, img),
            os.path.join(DEST, "test", cls, img)
        )

    print(f"✅ {cls} -> train:{len(train_imgs)} val:{len(val_imgs)} test:{len(test_imgs)}")

print("\n🎉 Dataset splitting DONE!")