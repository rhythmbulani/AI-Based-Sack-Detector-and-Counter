import os
import random
import shutil
import yaml
from ultralytics import YOLO
import cv2

# ======================
# CONFIG (WINDOWS SAFE)
# ======================
MODEL_PATH = r"C:\Users\rhyth\Desktop\sack project\best.pt"
RAW_IMAGES_DIR = r"C:\Users\rhyth\Desktop\sack project\images"
OUTPUT_DIR = r"C:\Users\rhyth\Desktop\sack project\output_images"

# 🔹 Folder for images WITH boxes
BOXED_OUTPUT_DIR = r"C:\Users\rhyth\Desktop\sack project\output"

CLASS_NAMES = ["sack"]

# 🔽 Lower confidence for auto-labeling
CONF_THRESHOLD = 0.10
TRAIN_SPLIT = 0.8
IMG_EXTENSIONS = (".jpg", ".png", ".jpeg")

# ======================
# SETUP FOLDERS
# ======================
paths = {
    "images_train": os.path.join(OUTPUT_DIR, "images", "train"),
    "images_val": os.path.join(OUTPUT_DIR, "images", "val"),
    "labels_train": os.path.join(OUTPUT_DIR, "labels", "train"),
    "labels_val": os.path.join(OUTPUT_DIR, "labels", "val"),
}

for p in paths.values():
    os.makedirs(p, exist_ok=True)

os.makedirs(BOXED_OUTPUT_DIR, exist_ok=True)

# ======================
# LOAD MODEL
# ======================
model = YOLO(MODEL_PATH)

# ======================
# LOAD IMAGES
# ======================
images = [
    f for f in os.listdir(RAW_IMAGES_DIR)
    if f.lower().endswith(IMG_EXTENSIONS)
]

if len(images) == 0:
    raise RuntimeError("❌ No images found in RAW_IMAGES_DIR")

random.shuffle(images)

split_idx = int(len(images) * TRAIN_SPLIT)
train_images = images[:split_idx]
val_images = images[split_idx:]

# ======================
# FUNCTION: DRAW BOXES
# ======================
def draw_boxes(img, results):
    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls = int(box.cls[0])
        conf = float(box.conf[0])

        label = f"{CLASS_NAMES[cls]} {conf:.2f}"

        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(
            img,
            label,
            (x1, max(y1 - 10, 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

    return img

# ======================
# FUNCTION: PROCESS IMAGES
# ======================
def process_images(image_list, img_out, lbl_out):
    for img_name in image_list:
        img_path = os.path.join(RAW_IMAGES_DIR, img_name)
        img = cv2.imread(img_path)

        if img is None:
            print(f"⚠️ Skipping unreadable image: {img_name}")
            continue

        h, w, _ = img.shape

        # 🔹 Correct YOLOv8 inference
        results = model.predict(
            source=img,
            conf=CONF_THRESHOLD,
            verbose=False
        )[0]

        # Copy original image
        shutil.copy(img_path, os.path.join(img_out, img_name))

        # Create label file
        label_file = os.path.join(
            lbl_out, os.path.splitext(img_name)[0] + ".txt"
        )

        with open(label_file, "w") as f:
            if results.boxes is not None and len(results.boxes) > 0:
                for box in results.boxes:
                    cls = int(box.cls[0])
                    x1, y1, x2, y2 = box.xyxy[0]

                    x_center = ((x1 + x2) / 2) / w
                    y_center = ((y1 + y2) / 2) / h
                    bw = (x2 - x1) / w
                    bh = (y2 - y1) / h

                    f.write(
                        f"{cls} {x_center:.6f} {y_center:.6f} "
                        f"{bw:.6f} {bh:.6f}\n"
                    )

        # 🔹 ALWAYS save boxed image
        boxed_img = img.copy()

        if results.boxes is not None and len(results.boxes) > 0:
            boxed_img = draw_boxes(boxed_img, results)
            print(f"✔ Detections found: {img_name}")
        else:
            print(f"⚠ No detections: {img_name}")

        save_path = os.path.join(BOXED_OUTPUT_DIR, img_name)
        cv2.imwrite(save_path, boxed_img)

        if not os.path.exists(save_path):
            print(f"❌ Failed to save boxed image: {img_name}")

# ======================
# RUN AUTO-LABELING
# ======================
process_images(
    train_images,
    paths["images_train"],
    paths["labels_train"]
)

process_images(
    val_images,
    paths["images_val"],
    paths["labels_val"]
)

# ======================
# CREATE data.yaml
# ======================
data_yaml = {
    "path": OUTPUT_DIR,
    "train": "images/train",
    "val": "images/val",
    "nc": len(CLASS_NAMES),
    "names": CLASS_NAMES
}

with open(os.path.join(OUTPUT_DIR, "data.yaml"), "w") as f:
    yaml.dump(data_yaml, f, sort_keys=False)

print("\n✅ YOLO dataset created successfully!")
print(f"📁 Training dataset: {OUTPUT_DIR}")
print(f"🖼 Boxed images saved to: {BOXED_OUTPUT_DIR}")
