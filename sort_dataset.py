from pathlib import Path
import shutil

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
IMAGES_PATH = PROJECT_DIR / "train_images"
LABELS_PATH = PROJECT_DIR / "train.csv"
OUTPUT_PATH = PROJECT_DIR / "dataset" / "train"
NUM_CLASSES = 5


def sort_dataset() -> None:
    if not IMAGES_PATH.exists():
        raise FileNotFoundError(f"Images directory not found: {IMAGES_PATH}")
    if not LABELS_PATH.exists():
        raise FileNotFoundError(f"Labels file not found: {LABELS_PATH}")

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(LABELS_PATH)

    for class_index in range(NUM_CLASSES):
        (OUTPUT_PATH / str(class_index)).mkdir(parents=True, exist_ok=True)

    missing_images = []

    for _, row in df.iterrows():
        img_name = f"{row['id_code']}.png"
        label = str(row["diagnosis"])
        src = IMAGES_PATH / img_name
        dst = OUTPUT_PATH / label / img_name

        if src.exists():
            shutil.copy2(src, dst)
        else:
            missing_images.append(img_name)

    print("Dataset sorted successfully!")
    if missing_images:
        print(f"Skipped {len(missing_images)} missing images.")


if __name__ == "__main__":
    sort_dataset()
