import os
import shutil

# Target directory paths
RAW_DIR = "raw_dataset"
TARGET_DIR = "dataset"

# Binary target keyword mapping (Metaplastic is intentionally excluded)
CLASS_MAPPING = {
    "Normal": [
        "normal",
        "benign",
        "superficial",
        "superficiel",   # Herlev spelling variation
        "intermediate",  # Herlev / SIPaKMeD
        "columnar",      # Herlev class 3
        "parabasal",     # SIPaKMeD Normal
        "healthy"
    ],
    "Malignant": [
        "malignant",
        "cancerous",
        "dysplasia",
        "dysplastic",    # Herlev classes 4, 5, 6
        "carcinoma",     # Herlev class 7
        "koilocytotic",  # SIPaKMeD Malignant
        "dyskeratotic",  # SIPaKMeD Malignant
        "all"
    ]
}

VALID_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def resolve_category(folder_name, full_path):
    """Match class using immediate folder name first, then full relative path."""
    folder_lower = folder_name.lower()
    for category, keywords in CLASS_MAPPING.items():
        if any(kw in folder_lower for kw in keywords):
            return category

    path_lower = full_path.lower()
    for category, keywords in CLASS_MAPPING.items():
        if any(kw in path_lower for kw in keywords):
            return category

    return None


def organize():
    print("[*] Creating output directory structure...")
    for category in ["Normal", "Malignant"]:
        os.makedirs(os.path.join(TARGET_DIR, category), exist_ok=True)

    file_counts = {"Normal": 0, "Malignant": 0}
    skipped_zero_byte = 0
    skipped_unmapped = 0

    print("[*] Scanning downloaded raw images (Herlev + SIPaKMeD)...")
    for root, dirs, files in os.walk(RAW_DIR):
        folder_name = os.path.basename(root)
        assigned_category = resolve_category(folder_name, root)

        if not assigned_category:
            for file in files:
                if file.lower().endswith(VALID_EXTENSIONS):
                    skipped_unmapped += 1
            continue

        safe_prefix = folder_name.lower().replace(" ", "_") if folder_name else "img"

        for file in files:
            if file.lower().endswith(VALID_EXTENSIONS):
                src_file_path = os.path.join(root, file)

                # Skip zero-byte / empty files
                if os.path.getsize(src_file_path) == 0:
                    skipped_zero_byte += 1
                    continue

                unique_filename = f"{safe_prefix}_{file}"
                dest_file_path = os.path.join(TARGET_DIR, assigned_category, unique_filename)

                # Avoid accidental overwrite if identical prefixed filename appears twice
                if os.path.exists(dest_file_path):
                    base, ext = os.path.splitext(unique_filename)
                    idx = 1
                    while os.path.exists(os.path.join(TARGET_DIR, assigned_category, f"{base}_{idx}{ext}")):
                        idx += 1
                    dest_file_path = os.path.join(TARGET_DIR, assigned_category, f"{base}_{idx}{ext}")

                shutil.copy2(src_file_path, dest_file_path)
                file_counts[assigned_category] += 1

    print("\n[+] Dataset Organization Complete!")
    print(f"    - Total 'Normal' Single-Cell Images    : {file_counts['Normal']}")
    print(f"    - Total 'Malignant' Single-Cell Images : {file_counts['Malignant']}")
    print(f"    - Total Organized Images               : {sum(file_counts.values())}")
    if skipped_zero_byte > 0:
        print(f"    - Skipped Zero-Byte Files              : {skipped_zero_byte}")
    if skipped_unmapped > 0:
        print(f"    - Skipped Unmapped/Excluded Images     : {skipped_unmapped} (e.g., Metaplastic)")


if __name__ == "__main__":
    organize()