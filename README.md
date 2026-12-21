# OncoCyte — Single-Cell Histopathology Normal vs. Malignant Classifier

A single-cell histopathology screening pipeline that scans individual cell images, extracts **15 morphological and texture features** via OpenCV & Otsu thresholding, and classifies cells as **Normal** or **Malignant** using a **150-tree Random Forest** model (`cancer_classifier.pkl`), along with batch CSV reporting (`oncocyte_batch_report.csv`).

## Repository Structure

```text
├── app.py                     # Main application / inference entry point
├── train_model.py             # Training script (15-feature Random Forest)
├── batch_process.py           # Batch evaluation & CSV report generator
├── cancer_classifier.pkl      # Trained Random Forest (n_estimators=150, 15 features)
├── oncocyte_batch_report.csv  # Sample batch screening report (4,598 records)
├── requirements.txt           # Sanitized Python dependencies
├── .gitignore                 # Ignores .env, caches, and raw image datasets
└── README.md
```

## Model & Pipeline Constraints

* **Feature Sync:** Keep `extract_otsu_cancer_features` strictly at **15 features** across `app.py`, `batch_process.py`, and `train_model.py` to avoid shape/feature-mismatch errors.
* **Model Compatibility:** `cancer_classifier.pkl` is a scikit-learn `RandomForestClassifier` (`n_estimators=150`, trained on 15 features). Match your `scikit-learn` version (`>=1.9.1`) when loading it.
* **Security:** Never commit `.env` files or API keys.

## Datasets

Raw histopathology images (`.bmp`, `.tif`, etc.) are excluded from GitHub via `.gitignore` to keep the repository lightweight.

* **SIPaKMeD Dataset (Kaggle):** [marinaeplissiti/sipakmed](https://www.kaggle.com/datasets/marinaeplissiti/sipakmed)
* **Herlev Dataset (Kaggle):** [yuvrajsinhachowdhury/herlev-dataset](https://www.kaggle.com/datasets/yuvrajsinhachowdhury/herlev-dataset)
* **Expected Format:** Single-cell microscopy images organized by class or batch folder, evaluated into `oncocyte_batch_report.csv`.

## Setup & Local Run

```bash
pip install -r requirements.txt
python app.py
```

## Future Changes / Roadmap

* **Multi-Class Subtyping:** Expand beyond binary Normal vs. Malignant screening to distinguish dysplasia grades and specific cell subtypes.
* **Deep Learning Comparison:** Benchmark the 15-feature Random Forest baseline against CNN / Vision Transformer models while keeping a lightweight CPU fallback.
* **Calibration & Thresholding:** Add probability calibration, ROC-AUC/PR curves, and configurable sensitivity thresholds for screening triage.
* **Artifact Hosting:** Move large model binaries or updated datasets to GitHub Releases or Hugging Face Hub if files grow past repo limits.
* **UI & Reporting Polish:** Add automated PDF/CSV export summaries, slide-level aggregation, and input-validation checks for non-microscopic uploads.

## Team & Contributors

* Lead / Maintainer: `@vaishnavigupta129`
* Teammates: `@rishita086`
