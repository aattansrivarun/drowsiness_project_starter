import os
import shutil
import random

SOURCE_DIR = "datasets/MRL"
OUTPUT_DIR = "data"
CLASSES = {"openEyes": "alert", "closedEyes": "drowsy"}

SPLIT_RATIO = 0.8  # 80% train, 20% val

def prepare_dataset():
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)
    for split in ["train", "val"]:
        for cls in CLASSES.values():
            os.makedirs(os.path.join(OUTPUT_DIR, split, cls), exist_ok=True)

    for src_cls, dst_cls in CLASSES.items():
        src_path = os.path.join(SOURCE_DIR, src_cls)
        images = os.listdir(src_path)
        random.shuffle(images)

        split_idx = int(len(images) * SPLIT_RATIO)
        train_imgs = images[:split_idx]
        val_imgs = images[split_idx:]

        for img in train_imgs:
            shutil.copy(os.path.join(src_path, img),
                        os.path.join(OUTPUT_DIR, "train", dst_cls, img))
        for img in val_imgs:
            shutil.copy(os.path.join(src_path, img),
                        os.path.join(OUTPUT_DIR, "val", dst_cls, img))

        print(f"{dst_cls}: {len(train_imgs)} train, {len(val_imgs)} val")

if __name__ == "__main__":
    prepare_dataset()
    print("✅ Dataset prepared at", OUTPUT_DIR)
