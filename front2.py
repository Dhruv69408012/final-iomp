import os
import math
import io
import cv2
import json
import numpy as np
from typing import List, Optional, Tuple
from PIL import Image, ImageTk, ImageDraw
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import shutil

import pandas as pd
import base64
import boto3
lambda_client = boto3.client('lambda')
from concurrent.futures import ThreadPoolExecutor, as_completed


# --- Config ---
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}
SNIP_TARGET_SIZE: Tuple[int, int] = (256, 256)
MORPHED_DIR = os.path.join(os.getcwd(), "morphed_outputs")
JSON_OUTPUT_PATH = os.path.join(os.getcwd(), "predictions.json")
MODEL_PATH = r"C:\Users\dhruv\OneDrive\Desktop\TS and IOMP\IOMP\main\checking\of.keras"  # 🔹 Change this to your .keras model path
LABELS = ["CL", "F", "LA", "LR", "NO", "NR", "OL", "PS"]  # 🔹 Your model classes
os.makedirs(MORPHED_DIR, exist_ok=True)

# --- Angle segments ---
ANGLES = [
    {"start_angle": 330, "end_angle": 30, "name": "Head, Brain & CNS"},
    {"start_angle": 30, "end_angle": 45, "name": "Eyes & Nose"},
    {"start_angle": 45, "end_angle": 60, "name": "Mouth & Jaws"},
    {"start_angle": 60, "end_angle": 75, "name": "Tonsils & Throat"},
    {"start_angle": 75, "end_angle": 90, "name": "Thyroid & Vocal Cords"},
    {"start_angle": 90, "end_angle": 105, "name": "Upper Back"},
    {"start_angle": 105, "end_angle": 130, "name": "Lower Back"},
    {"start_angle": 130, "end_angle": 145, "name": "Urinary Bladder"},
    {"start_angle": 145, "end_angle": 160, "name": "Genitals & Prostate (Uterus)"},
    {"start_angle": 160, "end_angle": 175, "name": "Kidneys & Adrenals"},
    {"start_angle": 175, "end_angle": 190, "name": "Legs & Hips"},
    {"start_angle": 190, "end_angle": 210, "name": "Testis / Ovaries / Fallopians"},
    {"start_angle": 210, "end_angle": 225, "name": "Pancreas"},
    {"start_angle": 225, "end_angle": 240, "name": "Gallbladder & Liver (Spleen)"},
    {"start_angle": 240, "end_angle": 270, "name": "Ribs & Breast (Heart)"},
    {"start_angle": 270, "end_angle": 300, "name": "Lungs"},
    {"start_angle": 300, "end_angle": 315, "name": "Neck, Shoulder & Mastoid"},
    {"start_angle": 315, "end_angle": 330, "name": "Ear & Cerebellum"},
]



EXCEL_PATH = "iridology_signs_disease_associations.xlsx"

# 1. Load your mapping file once
def load_iridology_mapping():
    df = pd.read_excel(EXCEL_PATH)
    df.columns = df.columns.str.strip().str.lower()
    return df

# 2. Interpret predictions


def interpret_predictions(pred_json_path, excel_path, output_path="final_interpretation.json"):
    # Load predictions
    with open(pred_json_path, "r") as f:
        predictions = json.load(f)
    
    # Load Excel (multi-row mapping)
    df = pd.read_excel(excel_path)
    df.columns = [c.strip().lower() for c in df.columns]

    required_cols = {"code", "zone", "conditions"}
    if not required_cols.issubset(df.columns):
        raise ValueError(f"Excel must contain columns: {required_cols}")

    # Normalize whitespace in strings
    df["code"] = df["code"].astype(str).str.strip()
    df["zone"] = df["zone"].astype(str).str.strip()
    df["conditions"] = df["conditions"].astype(str).str.strip()

    results = []
    for pred in predictions:
        seg_num = int(str(pred["file"]).split("_seg")[1].split("_")[0])
        region_name = ANGLES[seg_num - 1]["name"] if seg_num <= len(ANGLES) else "Unknown Region"
        label = str(pred["prediction"]).strip()

        # Match both Code and Zone
        match = df[(df["code"] == label) & (df["zone"].str.lower() == region_name.lower())]

        if not match.empty:
            condition = match.iloc[0]["conditions"]
        else:
            condition = "No matching condition found"

        results.append({
            "index": pred["index"],
            "file": pred["file"],
            "region": region_name,
            "predicted_label": label,
            "condition": condition
        })

    # Save interpreted results
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    print(f"✅ Final interpretation saved to {output_path}")
    return results

# --- Helper functions ---
def create_circular_mask(h, w, center=None, radius=None):
    if center is None:
        center = (w // 2, h // 2)
    if radius is None:
        radius = min(center[0], center[1], w - center[0], h - center[1])
    Y, X = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((X - center[0]) ** 2 + (Y - center[1]) ** 2)
    mask = dist_from_center <= radius
    return mask.astype(np.uint8) * 255


def morph_segment(img_path: str, output_dir: str) -> List[str]:
    """Apply morph to each angular segment and save images."""
    img = cv2.imread(img_path)
    if img is None:
        print(f"⚠️ Could not read {img_path}")
        return []

    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    output_paths = []

    for i, seg_info in enumerate(ANGLES, start=1):
        start = seg_info["start_angle"]
        end = seg_info["end_angle"]
        if end < start:
            end += 360
        segment_angle = end - start
        if segment_angle <= 0:
            continue

        step_count = max(1, int(60 // segment_angle))
        blended = img.astype(np.float32)

        for s in range(1, step_count):
            rotation_angle = segment_angle * s + 0.5
            rot_mat = cv2.getRotationMatrix2D(center, rotation_angle, 1.0)
            rotated = cv2.warpAffine(img, rot_mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
            blended += rotated.astype(np.float32)

        blended = cv2.normalize(blended, None, 0, 255, cv2.NORM_MINMAX)
        blended = blended.astype(np.uint8)
        mask = create_circular_mask(h, w, center)
        masked = cv2.bitwise_and(blended, blended, mask=mask)

        if i != 1:
            final_rot_mat = cv2.getRotationMatrix2D(center, start, 1.0)
            masked = cv2.warpAffine(masked, final_rot_mat, (w, h),
                                    flags=cv2.INTER_LINEAR,
                                    borderMode=cv2.BORDER_CONSTANT,
                                    borderValue=(0, 0, 0))

        h_half = h // 2
        top_half = masked[:h_half, :]

        out_path = os.path.join(output_dir, f"{os.path.basename(img_path).split('.')[0]}_seg{i:02d}_morphed.png")
        cv2.imwrite(out_path, top_half)
        output_paths.append(out_path)

    return output_paths


def invoke_lambda_for_image(seg_path: str, lambda_name: str) -> dict:
    """Send one image to AWS Lambda and return the prediction."""
    with open(seg_path, "rb") as f:
        img_bytes = f.read()

    payload = {
        "filename": os.path.basename(seg_path),
        "image_bytes": base64.b64encode(img_bytes).decode("utf-8")
    }

    response = lambda_client.invoke(
        FunctionName=lambda_name,
        InvocationType="RequestResponse",
        Payload=json.dumps(payload)
    )

    response_payload = json.loads(response["Payload"].read())

    return {
        "file": os.path.basename(seg_path),
        "prediction": response_payload.get("prediction", "unknown")
    }


def predict_segments(segment_paths: List[str], lambda_name: str, max_workers: int = 5) -> List[dict]:
    """Send each image to a Lambda function using threads and save results to JSON."""

    results = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(invoke_lambda_for_image, path, lambda_name): idx
            for idx, path in enumerate(segment_paths, start=1)
        }

        for future in as_completed(futures):
            idx = futures[future]
            try:
                result = future.result()
                result["index"] = idx
                results.append(result)
            except Exception as e:
                results.append({
                    "index": idx,
                    "file": os.path.basename(segment_paths[idx - 1]),
                    "prediction": "error",
                    "error": str(e)
                })

    # Save to JSON
    with open(JSON_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print(f"✅ Predictions saved to {JSON_OUTPUT_PATH}")
    return results

# --- Tkinter App ---
class ImageSnipperApp:
    def __init__(self, root: tk.Tk, images_dir: str) -> None:
        self.root = root
        self.root.title("Snip + Morph + Predict Tool")

        self.images_dir = images_dir
        self.image_paths: List[str] = self._discover_images(images_dir)
        if not self.image_paths:
            messagebox.showerror("No Images", f"No images found in directory: {images_dir}")
            self.root.destroy()
            return

        self.current_index: int = 0
        self.original_image: Optional[Image.Image] = None
        self.display_image: Optional[Image.Image] = None
        self.tk_image: Optional[ImageTk.PhotoImage] = None
        self.snips: List[Image.Image] = []
        self.center_point: Optional[Tuple[int, int]] = None
        self.radius_point: Optional[Tuple[int, int]] = None
        self.display_scale: float = 1.0

        self._build_ui()
        self._load_image(self.current_index)

    def _discover_images(self, directory: str) -> List[str]:
        return [
            os.path.join(directory, name)
            for name in sorted(os.listdir(directory))
            if os.path.splitext(name)[1].lower() in SUPPORTED_EXTENSIONS
        ]

    def _build_ui(self) -> None:
        top = ttk.Frame(self.root)
        top.pack(side=tk.TOP, fill=tk.X, padx=8, pady=6)

        self.next_btn = ttk.Button(top, text="Next ▶", command=self.next_image)
        self.next_btn.pack(side=tk.LEFT, padx=(8, 0))

        self.clear_btn = ttk.Button(top, text="Clear Points", command=self.clear_points)
        self.clear_btn.pack(side=tk.LEFT, padx=(10, 0))

        self.morph_btn = ttk.Button(top, text="⚙ Morph + Predict", command=self.morph_and_predict)
        self.morph_btn.pack(side=tk.LEFT, padx=(20, 0))

        self.info_label = ttk.Label(top, text="Click center, then radius")
        self.info_label.pack(side=tk.RIGHT)

        self.canvas = tk.Canvas(self.root, background="#111", highlightthickness=0)
        self.canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.canvas.bind("<Button-1>", self._on_canvas_click)

        self.thumb_frame = ttk.LabelFrame(self.root, text="Generated Snips")
        self.thumb_frame.pack(fill=tk.X, pady=(6, 0), padx=8)
        self.thumb_canvas = tk.Canvas(self.thumb_frame, height=140)
        self.thumb_canvas.pack(side=tk.LEFT, fill=tk.X, expand=True)
        self.thumb_scroll = ttk.Scrollbar(self.thumb_frame, orient="horizontal", command=self.thumb_canvas.xview)
        self.thumb_scroll.pack(side=tk.BOTTOM, fill=tk.X)
        self.thumb_canvas.configure(xscrollcommand=self.thumb_scroll.set)
        self.thumb_container = ttk.Frame(self.thumb_canvas)
        self.thumb_canvas.create_window((0, 0), window=self.thumb_container, anchor="nw")

        self.status = ttk.Label(self.root, text="", anchor=tk.W)
        self.status.pack(side=tk.BOTTOM, fill=tk.X)

    def _load_image(self, index: int) -> None:
        self.current_index = max(0, min(index, len(self.image_paths) - 1))
        path = self.image_paths[self.current_index]
        self.original_image = Image.open(path).convert("RGBA")
        self._fit_and_show_on_canvas()
        self.snips.clear()
        self._update_thumbnails()
        self.clear_points(update_canvas=False)
        self._update_status()

    def _fit_and_show_on_canvas(self) -> None:
        img = self.original_image
        if img is None:
            return
        self.root.update_idletasks()
        w, h = img.size
        max_w = self.canvas.winfo_width() or 800
        max_h = self.canvas.winfo_height() or 600
        scale = min(max_w / w, max_h / h, 1.0)
        self.display_scale = scale
        display = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        self.tk_image = ImageTk.PhotoImage(display)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor=tk.NW, image=self.tk_image)

    def _on_canvas_click(self, event: tk.Event) -> None:
        if self.original_image is None:
            return
        x, y = int(event.x / self.display_scale), int(event.y / self.display_scale)
        if self.center_point is None:
            self.center_point = (x, y)
            self._draw_overlay()
            self.info_label.config(text="Now click the radius point")
        elif self.radius_point is None:
            self.radius_point = (x, y)
            self._draw_overlay()
            self._create_snip()
            self.info_label.config(text="Click new center to add another snip")
        else:
            self.clear_points(update_canvas=False)
            self.center_point = (x, y)
            self._draw_overlay()

    def _draw_overlay(self) -> None:
        self._fit_and_show_on_canvas()
        if self.center_point:
            cx, cy = int(self.center_point[0] * self.display_scale), int(self.center_point[1] * self.display_scale)
            self.canvas.create_oval(cx - 3, cy - 3, cx + 3, cy + 3, outline="#00FF88", width=2)
        if self.center_point and self.radius_point:
            r = int(math.hypot(self.radius_point[0] - self.center_point[0], self.radius_point[1] - self.center_point[1]))
            cx, cy = int(self.center_point[0] * self.display_scale), int(self.center_point[1] * self.display_scale)
            r_scaled = int(r * self.display_scale)
            self.canvas.create_oval(cx - r_scaled, cy - r_scaled, cx + r_scaled, cy + r_scaled, outline="#00FF88", width=2)

    def clear_points(self, update_canvas=True) -> None:
        self.center_point = None
        self.radius_point = None
        if update_canvas:
            self._draw_overlay()

    def _create_snip(self) -> None:
        if not (self.center_point and self.radius_point):
            return
        cx, cy = self.center_point
        r = int(math.hypot(self.radius_point[0] - cx, self.radius_point[1] - cy))
        img = self.original_image
        mask = Image.new("L", img.size, 0)
        ImageDraw.Draw(mask).ellipse((cx - r, cy - r, cx + r, cy + r), fill=255)
        result = Image.new("RGBA", img.size, (0, 0, 0, 0))
        result.paste(img, (0, 0), mask)
        snip = result.crop((cx - r, cy - r, cx + r, cy + r))
        snip = self._resize_with_padding(snip, SNIP_TARGET_SIZE)
        self.snips.append(snip)
        self._update_thumbnails()
        self.clear_points()

    def _resize_with_padding(self, img: Image.Image, target_size: Tuple[int, int]) -> Image.Image:
        tw, th = target_size
        scale = min(tw / img.width, th / img.height)
        new_w, new_h = int(img.width * scale), int(img.height * scale)
        resized = img.resize((new_w, new_h), Image.LANCZOS)
        canvas = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
        canvas.paste(resized, ((tw - new_w) // 2, (th - new_h) // 2), resized)
        return canvas

    def _update_thumbnails(self) -> None:
        for widget in self.thumb_container.winfo_children():
            widget.destroy()
        for i, snip in enumerate(self.snips):
            tk_img = ImageTk.PhotoImage(snip)
            lbl = ttk.Label(self.thumb_container, image=tk_img)
            lbl.image = tk_img
            lbl.grid(row=0, column=i, padx=5, pady=5)
        self.thumb_container.update_idletasks()
        self.thumb_canvas.configure(scrollregion=self.thumb_canvas.bbox("all"))

    def morph_and_predict(self) -> None:
        if not self.snips:
            messagebox.showinfo("No Snips", "No snips available for morphing.")
            return

        saved_paths = []
        for i, snip in enumerate(self.snips):
            snip_path = os.path.join(MORPHED_DIR, f"snip_{i+1}.png")
            snip.save(snip_path)
            saved_paths.extend(morph_segment(snip_path, MORPHED_DIR))

        # 1️⃣ Predict all morphed segments
        LAMBDA_NAME = "predict-lambda"

        results = predict_segments(saved_paths, LAMBDA_NAME)


        # 2️⃣ Interpret results using the Excel mapping
        try:
            interpreted = interpret_predictions(JSON_OUTPUT_PATH, EXCEL_PATH)

            summary_text = "\n".join(
                [
                    f"{r['region']}: {r['predicted_label']} → {r['condition']}"
                    for r in interpreted
                ]
            )
            messagebox.showinfo(
                "Interpretation Complete",
                f"✅ Morphed & predicted {len(results)} segments.\n\n"
                f"Interpretation saved to 'final_interpretation.json'.\n\n"
                f"Summary:\n{summary_text}"
            )
        except Exception as e:
            messagebox.showerror(
                "Interpretation Error", f"Predictions done, but failed to interpret:\n{e}"
            )
            print(f"❌ Interpretation Error: {e}")

        print(f"✅ All done! Predictions saved to {JSON_OUTPUT_PATH}")

    def next_image(self) -> None:
        self._load_image((self.current_index + 1) % len(self.image_paths))

    def _update_status(self) -> None:
        name = os.path.basename(self.image_paths[self.current_index])
        self.status.config(text=f"{name} | {len(self.snips)} snips created")


# --- Run App ---
if __name__ == "__main__":
    root = tk.Tk()
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    messagebox.showinfo("Select Images", "Please select one or more image files to start.")
    file_paths = filedialog.askopenfilenames(
        title="Select Images",
        filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp *.tiff *.webp")]
    )

    if not file_paths:
        messagebox.showerror("No Images Selected", "You must select at least one image to continue.")
        root.destroy()
        exit()

    import tempfile
    temp_dir = os.path.join(tempfile.gettempdir(), "image_snipper_data")
    os.makedirs(temp_dir, exist_ok=True)

    for path in file_paths:
        try:
            shutil.copy(path, temp_dir)
        except Exception as e:
            print(f"⚠️ Skipped {path}: {e}")

    app = ImageSnipperApp(root, images_dir=temp_dir)
    root.mainloop()
