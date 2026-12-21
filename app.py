import os
import re
import cv2
import numpy as np
import joblib
import threading
import pyttsx3
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk
from fpdf import FPDF
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import regionprops, label

# App Constants
CATEGORIES = ["Normal", "Malignant"]
IMG_SIZE = 128


def clean_pdf_text(text):
    """Ensure text only contains Latin-1 safe characters for standard FPDF Arial font."""
    if text is None:
        return ""
    return str(text).encode("latin-1", errors="replace").decode("latin-1")


# Voice TTS Engine Helper
def speak_async(text):
    def run_speech():
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", 165)
            engine.setProperty("volume", 0.9)
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print(f"[!] TTS Error: {e}")

    threading.Thread(target=run_speech, daemon=True).start()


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


def determine_specific_disease(category, metrics):
    """Infers cervical cell sub-type / screening insight based on extracted biomarkers."""
    if category == "Normal":
        if metrics["circularity"] >= 0.65 and metrics["homogeneity"] >= 0.15:
            return (
                "Normal Superficial / Intermediate Epithelial Cell",
                "Regular nuclear shape and uniform chromatin texture typical of healthy cervical cells."
            )
        else:
            return (
                "Normal Epithelial Cell (Parabasal / Columnar Variant)",
                "Benign cellular classification with mild shape or stain variation."
            )
    else:
        if metrics["circularity"] < 0.50 and metrics["contrast"] > 120:
            return (
                "High-Grade Dysplasia / Carcinoma In Situ Profile",
                "Irregular nuclear contour and elevated GLCM contrast indicating coarse chromatin texture."
            )
        elif metrics["area"] > 2200 or metrics["solidity"] < 0.75:
            return (
                "Dysplastic / Atypical Cervical Cell",
                "Increased nuclear size or reduced solidity/boundary regularity detected."
            )
        else:
            return (
                "Malignant / Abnormal Cytopathology Profile",
                "Abnormal morphological and texture features flagged for pathologist review."
            )


class InteractiveCancerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("ONCOCYTE : Single-Cell Oncology Diagnostic System")
        self.root.geometry("1150x740")
        self.root.configure(bg="#0D1117")

        self.model = joblib.load("cancer_classifier.pkl") if os.path.exists("cancer_classifier.pkl") else None
        self.current_img_path = None
        self.overlay_enabled = tk.BooleanVar(value=False)
        self.voice_enabled = tk.BooleanVar(value=True)
        self.last_result = None

        self.setup_ui()

        if self.voice_enabled.get():
            speak_async("Single Cell Oncology Diagnostic Engine initialized and ready.")

    def setup_ui(self):
        # Header Bar
        header = tk.Frame(self.root, bg="#161B22", height=60)
        header.pack(fill="x", side="top")

        tk.Label(
            header,
            text="ONCOCYTE : SINGLE-CELL DIAGNOSTIC SYSTEM",
            font=("Segoe UI", 16, "bold"),
            fg="#FF5252",
            bg="#161B22"
        ).pack(side="left", padx=20, pady=12)

        tk.Checkbutton(
            header,
            text="Voice Announcements",
            variable=self.voice_enabled,
            bg="#161B22",
            fg="#00E5FF",
            selectcolor="#0D1117",
            activebackground="#161B22",
            activeforeground="#00E5FF",
            font=("Segoe UI", 10, "bold")
        ).pack(side="right", padx=20)

        # Main Workspace Notebook (Tabs)
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill="both", expand=True, padx=15, pady=10)

        self.diag_tab = tk.Frame(self.notebook, bg="#0D1117")
        self.notebook.add(self.diag_tab, text=" Diagnostic & Disease Scanner ")

        self.chat_tab = tk.Frame(self.notebook, bg="#0D1117")
        self.notebook.add(self.chat_tab, text=" AI Oncology Assistant ")

        self.build_diagnostic_tab()
        self.build_chatbot_tab()

    def build_diagnostic_tab(self):
        content = tk.Frame(self.diag_tab, bg="#0D1117")
        content.pack(fill="both", expand=True, padx=10, pady=10)

        # Left Panel (Viewer + Controls)
        left = tk.Frame(content, bg="#161B22", width=480, bd=1, relief="solid")
        left.pack(side="left", fill="both", expand=True, padx=(0, 10))

        self.img_label = tk.Label(
            left,
            text="Upload Single-Cell Microscopic Scan\nSupported Formats: PNG, JPG, JPEG, BMP, TIF",
            font=("Segoe UI", 11),
            fg="#7D8590",
            bg="#161B22"
        )
        self.img_label.pack(fill="both", expand=True, padx=10, pady=10)

        controls = tk.Frame(left, bg="#161B22")
        controls.pack(fill="x", padx=15, pady=10)

        tk.Button(
            controls,
            text="Select Cell Scan",
            font=("Segoe UI", 10, "bold"),
            bg="#00E5FF",
            fg="#000000",
            command=self.upload_image,
            bd=0,
            pady=8,
            cursor="hand2"
        ).pack(side="left", fill="x", expand=True, padx=(0, 10))

        tk.Checkbutton(
            controls,
            text="Nuclear Boundary Overlay",
            variable=self.overlay_enabled,
            bg="#161B22",
            fg="#00E5FF",
            selectcolor="#0D1117",
            activebackground="#161B22",
            activeforeground="#00E5FF",
            font=("Segoe UI", 9, "bold"),
            command=self.refresh_image_view
        ).pack(side="right")

        # Right Panel (Analytics, Biomarkers & Specific Disease Output)
        right = tk.Frame(content, bg="#161B22", width=520, bd=1, relief="solid")
        right.pack(side="right", fill="both", expand=True, padx=(10, 0))

        tk.Label(
            right,
            text="HISTOPATHOLOGY CLASSIFICATION",
            font=("Segoe UI", 11, "bold"),
            fg="#8B949E",
            bg="#161B22"
        ).pack(anchor="w", padx=20, pady=(12, 2))

        self.badge = tk.Label(
            right,
            text="AWAITING INPUT SCAN",
            font=("Segoe UI", 12, "bold"),
            fg="#888888",
            bg="#21262D",
            pady=8
        )
        self.badge.pack(fill="x", padx=20, pady=5)

        disease_card = tk.LabelFrame(
            right,
            text=" Identified Condition / Screening Insight ",
            font=("Segoe UI", 10, "bold"),
            fg="#00E5FF",
            bg="#161B22"
        )
        disease_card.pack(fill="x", padx=20, pady=6)

        self.disease_lbl = tk.Label(
            disease_card,
            text="Condition: --\nInsight  : Select scan and run analysis.",
            font=("Segoe UI", 10),
            fg="#E6EDF3",
            bg="#161B22",
            justify="left",
            wraplength=450
        )
        self.disease_lbl.pack(anchor="w", padx=10, pady=6)

        self.conf_lbl = tk.Label(
            right,
            text="Diagnostic Confidence: -- %",
            font=("Segoe UI", 10),
            fg="#C9D1D9",
            bg="#161B22"
        )
        self.conf_lbl.pack(anchor="w", padx=20, pady=2)

        self.progress = ttk.Progressbar(right, orient="horizontal", mode="determinate", length=400)
        self.progress.pack(fill="x", padx=20, pady=5)

        bio_frame = tk.LabelFrame(
            right,
            text=" Extracted Morphological & GLCM Biomarkers ",
            font=("Segoe UI", 10, "bold"),
            fg="#FF5252",
            bg="#161B22"
        )
        bio_frame.pack(fill="x", padx=20, pady=8)

        self.bio_lbl = tk.Label(
            bio_frame,
            text="Area            : --\nPerimeter       : --\nCircularity     : --\nSolidity        : --\nEccentricity    : --\nGLCM Contrast   : --\nGLCM Homogeneity: --",
            font=("Consolas", 9),
            fg="#C9D1D9",
            bg="#161B22",
            justify="left"
        )
        self.bio_lbl.pack(anchor="w", padx=10, pady=6)

        btn_frame = tk.Frame(right, bg="#161B22")
        btn_frame.pack(fill="x", padx=20, pady=(5, 12))

        self.analyze_btn = tk.Button(
            btn_frame,
            text="RUN DIAGNOSTIC ANALYSIS",
            font=("Segoe UI", 10, "bold"),
            bg="#1E2640",
            fg="#38BDF8",
            activebackground="#2563EB",
            activeforeground="#FFFFFF",
            disabledforeground="#4B5563",
            command=self.analyze,
            bd=1,
            relief="solid",
            highlightthickness=1,
            highlightbackground="#0284C7",
            pady=9,
            state="disabled",
            cursor="hand2"
        )
        self.analyze_btn.pack(fill="x", pady=(0, 8))

        self.pdf_btn = tk.Button(
            btn_frame,
            text="EXPORT DIAGNOSTIC PDF REPORT",
            font=("Segoe UI", 10, "bold"),
            bg="#132A24",
            fg="#34D399",
            activebackground="#059669",
            activeforeground="#FFFFFF",
            disabledforeground="#4B5563",
            command=self.export_pdf,
            bd=1,
            relief="solid",
            highlightthickness=1,
            highlightbackground="#10B981",
            pady=8,
            state="disabled",
            cursor="hand2"
        )
        self.pdf_btn.pack(fill="x")

        def on_enter_analyze(e):
            if self.analyze_btn["state"] != "disabled":
                self.analyze_btn.config(bg="#2563EB", fg="#FFFFFF")

        def on_leave_analyze(e):
            if self.analyze_btn["state"] != "disabled":
                self.analyze_btn.config(bg="#1E2640", fg="#38BDF8")

        def on_enter_pdf(e):
            if self.pdf_btn["state"] != "disabled":
                self.pdf_btn.config(bg="#059669", fg="#FFFFFF")

        def on_leave_pdf(e):
            if self.pdf_btn["state"] != "disabled":
                self.pdf_btn.config(bg="#132A24", fg="#34D399")

        self.analyze_btn.bind("<Enter>", on_enter_analyze)
        self.analyze_btn.bind("<Leave>", on_leave_analyze)
        self.pdf_btn.bind("<Enter>", on_enter_pdf)
        self.pdf_btn.bind("<Leave>", on_leave_pdf)

    def build_chatbot_tab(self):
        chat_frame = tk.Frame(self.chat_tab, bg="#0D1117")
        chat_frame.pack(fill="both", expand=True, padx=15, pady=15)

        self.chat_display = tk.Text(
            chat_frame,
            bg="#161B22",
            fg="#E6EDF3",
            font=("Segoe UI", 10),
            wrap="word",
            state="disabled",
            bd=1,
            relief="solid"
        )
        self.chat_display.pack(fill="both", expand=True, padx=5, pady=(5, 10))

        input_row = tk.Frame(chat_frame, bg="#0D1117")
        input_row.pack(fill="x", padx=5, pady=5)

        self.chat_entry = tk.Entry(
            input_row,
            bg="#161B22",
            fg="#FFFFFF",
            font=("Segoe UI", 11),
            insertbackground="#FFFFFF",
            bd=1,
            relief="solid"
        )
        self.chat_entry.pack(side="left", fill="x", expand=True, padx=(0, 10), ipady=6)
        self.chat_entry.bind("<Return>", lambda event: self.send_chat_message())

        send_btn = tk.Button(
            input_row,
            text="Send Query",
            font=("Segoe UI", 10, "bold"),
            bg="#00E5FF",
            fg="#000000",
            command=self.send_chat_message,
            bd=0,
            padx=15,
            pady=6,
            cursor="hand2"
        )
        send_btn.pack(side="right")

        self.append_chat(
            "Oncology Assistant",
            "Hello! I am your AI Single-Cell Assistant. Ask me about cell circularity, solidity, GLCM contrast/homogeneity, Otsu segmentation, or PDF report export."
        )

    def append_chat(self, sender, text):
        self.chat_display.config(state="normal")
        color = "#00E5FF" if sender == "Oncology Assistant" else "#7C4DFF"
        self.chat_display.insert("end", f"{sender}: ", ("bold", color))
        self.chat_display.insert("end", f"{text}\n\n")
        self.chat_display.tag_config(color, foreground=color, font=("Segoe UI", 10, "bold"))
        self.chat_display.config(state="disabled")
        self.chat_display.see("end")

    def send_chat_message(self):
        query = self.chat_entry.get().strip()
        if not query:
            return

        self.append_chat("You", query)
        self.chat_entry.delete(0, "end")

        response = self.get_bot_response(query.lower())
        self.append_chat("Oncology Assistant", response)

        if self.voice_enabled.get():
            speak_async(response)

    def get_bot_response(self, text):
        if re.search(r"\b(hello|hi|hey|greetings)\b", text):
            return "Greetings! How can I assist you with single-cell cytopathology screening today?"
        elif "histopathol" in text or "cytopathol" in text or "disorder" in text:
            return "Cytopathology and histopathology examine cell and tissue structures under a microscope to detect abnormal nuclear size, irregular shape, or coarse chromatin texture."
        elif "otsu" in text or "segment" in text or "contour" in text:
            return "Otsu thresholding automatically separates dark-stained cellular regions from the background so the largest nucleus boundary can be measured and overlaid."
        elif "circularity" in text or "shape" in text or "roundness" in text:
            return "Circularity (4*pi*Area / Perimeter^2) measures roundness. Values closer to 1.0 indicate rounder shapes, while lower values indicate irregular or folded boundaries."
        elif "solidity" in text or "area" in text or "perimeter" in text or "eccentricity" in text:
            return "Area and Perimeter measure cell/nucleus size and border length, Solidity checks compactness against the convex hull, and Eccentricity measures elongation."
        elif "glcm" in text or "texture" in text or "contrast" in text or "homogeneity" in text:
            return "GLCM (Gray-Level Co-occurrence Matrix) measures pixel intensity relationships. Higher contrast indicates sharper local intensity differences, while higher homogeneity indicates smoother texture."
        elif "pdf" in text or "report" in text or "export" in text or "save" in text:
            return "Select a cell image, click 'RUN DIAGNOSTIC ANALYSIS', and then click 'EXPORT DIAGNOSTIC PDF REPORT' to save a summary report."
        else:
            return "I can explain Otsu segmentation, Circularity, Solidity, Eccentricity, GLCM texture features, or PDF reporting."

    def upload_image(self):
        file_path = filedialog.askopenfilename(
            filetypes=[("Image Files", "*.png;*.jpg;*.jpeg;*.bmp;*.tif;*.tiff")]
        )
        if file_path:
            self.current_img_path = file_path
            self.refresh_image_view()
            self.analyze_btn.config(state="normal", bg="#1E2640", fg="#38BDF8")
            self.pdf_btn.config(state="disabled")
            self.badge.config(text="SCAN LOADED - READY FOR ANALYSIS", fg="#00E5FF", bg="#21262D")
            self.progress["value"] = 0
            if self.voice_enabled.get():
                speak_async("Image loaded successfully.")

    def refresh_image_view(self):
        if not self.current_img_path:
            return

        img = cv2.imread(self.current_img_path)
        if img is None:
            return

        img = cv2.resize(img, (300, 300))

        # Pure Otsu Boundary Overlay
        if self.overlay_enabled.get():
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, contours, -1, (0, 255, 255), 2)

        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        tk_img = ImageTk.PhotoImage(pil_img)
        self.img_label.config(image=tk_img, text="")
        self.img_label.image = tk_img

    def analyze(self):
        if not self.model:
            messagebox.showerror("Error", "Model 'cancer_classifier.pkl' not found. Please run train_model.py first.")
            return

        self.progress["value"] = 20
        self.root.update_idletasks()

        feats, metrics = extract_otsu_cancer_features(self.current_img_path)
        if feats is None:
            messagebox.showerror("Error", "Failed to process image.")
            self.progress["value"] = 0
            return

        self.progress["value"] = 70
        self.root.update_idletasks()

        pred = int(self.model.predict([feats])[0])
        prob = float(self.model.predict_proba([feats])[0][pred] * 100.0)
        category = CATEGORIES[pred]

        disease_name, disease_desc = determine_specific_disease(category, metrics)

        self.progress["value"] = 100

        color = "#FF1744" if category == "Malignant" else "#00E676"
        self.badge.config(text=f"CLASSIFICATION: {category.upper()}", fg="#000000", bg=color)
        self.disease_lbl.config(text=f"Condition: {disease_name}\nInsight  : {disease_desc}")
        self.conf_lbl.config(text=f"Diagnostic Confidence: {prob:.2f}%")

        self.bio_lbl.config(
            text=f"Area            : {metrics['area']:.1f} px\n"
                 f"Perimeter       : {metrics['perimeter']:.2f} px\n"
                 f"Circularity     : {metrics['circularity']:.3f}\n"
                 f"Solidity        : {metrics['solidity']:.3f}\n"
                 f"Eccentricity    : {metrics['eccentricity']:.3f}\n"
                 f"GLCM Contrast   : {metrics['contrast']:.2f}\n"
                 f"GLCM Homogeneity: {metrics['homogeneity']:.3f}"
        )

        self.last_result = {
            "category": category,
            "disease_name": disease_name,
            "disease_desc": disease_desc,
            "confidence": prob,
            "metrics": metrics
        }
        self.pdf_btn.config(state="normal", bg="#132A24", fg="#34D399")

        if self.voice_enabled.get():
            speech_msg = (
                f"Analysis complete. Scan classified as {category}. "
                f"Confidence is {prob:.1f} percent."
            )
            speak_async(speech_msg)

    def export_pdf(self):
        if not self.last_result:
            return

        save_path = filedialog.asksaveasfilename(defaultextension=".pdf", filetypes=[("PDF files", "*.pdf")])
        if not save_path:
            return

        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", "B", 16)
        pdf.cell(0, 10, clean_pdf_text("Single-Cell Cytopathology Diagnostic Report"), ln=True, align="C")
        pdf.ln(6)

        pdf.set_font("Arial", size=11)
        pdf.cell(0, 8, clean_pdf_text(f"Sample File       : {os.path.basename(self.current_img_path)}"), ln=True)
        pdf.cell(0, 8, clean_pdf_text(f"Primary Diagnosis : {self.last_result['category']}"), ln=True)
        pdf.cell(0, 8, clean_pdf_text(f"Condition Profile : {self.last_result['disease_name']}"), ln=True)
        pdf.cell(0, 8, clean_pdf_text(f"Confidence Score  : {self.last_result['confidence']:.2f}%"), ln=True)
        pdf.ln(4)

        if self.current_img_path and os.path.exists(self.current_img_path):
            pdf.set_font("Arial", "B", 12)
            pdf.cell(0, 8, clean_pdf_text("Scanned Microscopic Cell Patch:"), ln=True)

            current_y = pdf.get_y()
            pdf.image(self.current_img_path, x=15, y=current_y + 2, w=50, h=50)
            pdf.set_y(current_y + 58)
            pdf.ln(4)

        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, clean_pdf_text("Screening Insight:"), ln=True)
        pdf.set_font("Arial", size=10)
        pdf.multi_cell(0, 6, clean_pdf_text(self.last_result["disease_desc"]))
        pdf.ln(4)

        pdf.set_font("Arial", "B", 12)
        pdf.cell(0, 8, clean_pdf_text("Extracted Morphological & GLCM Biomarkers:"), ln=True)
        pdf.set_font("Arial", size=10)
        for k, v in self.last_result["metrics"].items():
            pdf.cell(0, 7, clean_pdf_text(f" - {k.replace('_', ' ').title()}: {v:.3f}"), ln=True)

        pdf.ln(4)
        pdf.set_font("Arial", "I", 9)
        pdf.multi_cell(
            0,
            5,
            clean_pdf_text("Disclaimer: Academic / decision-support screening output only; not a standalone medical diagnosis.")
        )

        pdf.output(save_path)
        messagebox.showinfo("Success", f"Diagnostic PDF saved at:\n{save_path}")
        if self.voice_enabled.get():
            speak_async("PDF report saved successfully.")


if __name__ == "__main__":
    root = tk.Tk()
    app = InteractiveCancerApp(root)
    root.mainloop()