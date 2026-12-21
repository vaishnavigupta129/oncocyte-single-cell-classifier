import os
import csv
from pathlib import Path
import joblib

from app import (
    CATEGORIES,
    determine_specific_disease,
    extract_otsu_cancer_features,
)

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def run_batch_processing(
    input_dir: str,
    model_path: str = "cancer_classifier.pkl",
    output_csv: str = "oncocyte_batch_report.csv",
    recursive: bool = False,
) -> None:
    folder = Path(input_dir)
    if not folder.exists() or not folder.is_dir():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Trained model '{model_path}' not found. Run train_model.py first."
        )

    model = joblib.load(model_path)

    iterator = folder.rglob("*") if recursive else folder.iterdir()
    image_files = sorted(
        p for p in iterator if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    )

    if not image_files:
        print(f"[!] No supported image files found in: {input_dir}")
        return

    fieldnames = [
        "file_name",
        "relative_path",
        "status",
        "classification",
        "confidence_pct",
        "condition_profile",
        "screening_insight",
        "area",
        "perimeter",
        "circularity",
        "solidity",
        "eccentricity",
        "glcm_contrast",
        "glcm_homogeneity",
    ]

    rows = []
    for img_path in image_files:
        rel_path = str(img_path.relative_to(folder))
        try:
            feats, metrics = extract_otsu_cancer_features(str(img_path))
            if feats is None or metrics is None:
                rows.append({
                    "file_name": img_path.name,
                    "relative_path": rel_path,
                    "status": "FAILED_READ_OR_PROCESS",
                })
                print(f"[!] Failed to process: {rel_path}")
                continue

            pred = int(model.predict([feats])[0])
            confidence = float(model.predict_proba([feats])[0][pred] * 100.0)
            category = CATEGORIES[pred]
            disease_name, disease_desc = determine_specific_disease(category, metrics)

            rows.append({
                "file_name": img_path.name,
                "relative_path": rel_path,
                "status": "OK",
                "classification": category,
                "confidence_pct": round(confidence, 2),
                "condition_profile": disease_name,
                "screening_insight": disease_desc,
                "area": round(metrics["area"], 2),
                "perimeter": round(metrics["perimeter"], 2),
                "circularity": round(metrics["circularity"], 4),
                "solidity": round(metrics["solidity"], 4),
                "eccentricity": round(metrics["eccentricity"], 4),
                "glcm_contrast": round(metrics["contrast"], 2),
                "glcm_homogeneity": round(metrics["homogeneity"], 4),
            })
            print(f"[OK] {rel_path} -> {category} ({confidence:.2f}%) | {disease_name}")

        except Exception as exc:
            rows.append({
                "file_name": img_path.name,
                "relative_path": rel_path,
                "status": f"ERROR: {exc}",
            })
            print(f"[ERR] {rel_path} -> {exc}")

    with open(output_csv, mode="w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[DONE] Processed {len(image_files)} image(s). Report saved to: {os.path.abspath(output_csv)}")


if __name__ == "__main__":
    target_folder = input("Enter folder path containing cell images: ").strip().strip('"')
    scan_subfolders = input("Include subfolders? (y/n) [n]: ").strip().lower() == "y"
    run_batch_processing(target_folder, recursive=scan_subfolders)