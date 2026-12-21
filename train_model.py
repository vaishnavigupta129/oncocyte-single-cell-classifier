import os
import random
import time
import cv2
import numpy as np
import joblib
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import regionprops, label
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    accuracy_score,
    confusion_matrix,
    recall_score,
)

DATASET_DIR = "dataset"
CATEGORIES = ["Normal", "Malignant"]
IMG_SIZE = 128
MAX_IMAGES_PER_CLASS = 1500
RANDOM_SEED = 42
VALID_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def extract_otsu_cancer_features(img_path):
    img = cv2.imread(img_path)
    if img is None:
        return None, None

    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. Pure Otsu Thresholding + Connected Components (regionprops)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    lbl = label(thresh)
    props = regionprops(lbl)

    if len(props) > 0:
        main_prop = max(props, key=lambda r: r.area)
        area = float(main_prop.area)
        perimeter = float(main_prop.perimeter)
        eccentricity = float(main_prop.eccentricity)
        solidity = float(main_prop.solidity)
        circularity = float((4 * np.pi * area) / (perimeter ** 2)) if perimeter > 0 else 0.0
    else:
        area, perimeter, eccentricity, solidity, circularity = 0.0, 0.0, 0.0, 0.0, 0.0

    # 2. Color Moments & GLCM Texture Features (15 features total)
    mean_bgr = cv2.mean(img)[:3]
    std_bgr = np.std(img, axis=(0, 1))

    glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    contrast = float(graycoprops(glcm, "contrast")[0, 0])
    homogeneity = float(graycoprops(glcm, "homogeneity")[0, 0])
    energy = float(graycoprops(glcm, "energy")[0, 0])
    correlation = float(graycoprops(glcm, "correlation")[0, 0])

    feature_vector = np.hstack([
        mean_bgr, std_bgr, contrast, homogeneity, energy, correlation,
        area, perimeter, circularity, eccentricity, solidity
    ])

    metrics = {
        "area": area,
        "perimeter": perimeter,
        "circularity": circularity,
        "eccentricity": eccentricity,
        "solidity": solidity,
        "contrast": contrast,
        "homogeneity": homogeneity
    }

    return feature_vector, metrics


def prepare_and_train():
    start_t = time.perf_counter()
    rng = random.Random(RANDOM_SEED)
    X, y = [], []

    print("[*] Extracting 15 Morphological & GLCM Biomarkers (Pure Otsu)...")

    for label_idx, category in enumerate(CATEGORIES):
        folder_path = os.path.join(DATASET_DIR, category)
        if not os.path.exists(folder_path):
            print(f"[!] Warning: Folder '{folder_path}' not found.")
            continue

        image_files = [
            f for f in os.listdir(folder_path)
            if os.path.isfile(os.path.join(folder_path, f))
            and f.lower().endswith(VALID_EXTENSIONS)
        ]
        rng.shuffle(image_files)

        if MAX_IMAGES_PER_CLASS is not None:
            image_files = image_files[:MAX_IMAGES_PER_CLASS]

        loaded_count = 0
        total_files = len(image_files)
        for idx, img_name in enumerate(image_files, start=1):
            img_path = os.path.join(folder_path, img_name)
            feats, _ = extract_otsu_cancer_features(img_path)
            if feats is not None and np.all(np.isfinite(feats)):
                X.append(feats)
                y.append(label_idx)
                loaded_count += 1

            if idx % 300 == 0 or idx == total_files:
                print(f"    [{category}] {idx}/{total_files} processed ({time.perf_counter() - start_t:.1f}s)")

        print(f"    - Loaded {loaded_count} images for '{category}'")

    X = np.array(X, dtype=np.float64)
    y = np.array(y, dtype=np.int64)

    if len(X) == 0:
        print("[!] No valid images found in dataset directory.")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    print("[*] Training Cancer Cell Diagnostic Classifier (Random Forest - 15 Features)...")
    clf = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        class_weight="balanced",
        random_state=RANDOM_SEED,
        n_jobs=-1
    )
    clf.fit(X_train, y_train)

    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    mal_recall = recall_score(y_test, preds, pos_label=1, zero_division=0)

    print(f"[+] Model Accuracy         : {acc * 100:.2f}%")
    print(f"[+] Malignant Recall (Sens): {mal_recall * 100:.2f}%")
    print("Confusion Matrix (rows=Actual [Normal, Malignant], cols=Pred [Normal, Malignant]):")
    print(confusion_matrix(y_test, preds))
    print(classification_report(y_test, preds, target_names=CATEGORIES, zero_division=0))

    joblib.dump(clf, "cancer_classifier.pkl")
    print(f"[+] Model saved as 'cancer_classifier.pkl' in {time.perf_counter() - start_t:.1f}s")


if __name__ == "__main__":
    prepare_and_train()