import cv2
import numpy as np
import subprocess
import tempfile
import os

from typing import List, Tuple

# Remove easyocr-related types


def get_tesseract_boxes(
    image_path: str, tesseract_path: str = r"C:\Program Files\Tesseract-OCR\tesseract.exe", lang: str = "chi_sim"
):
    # Create a temporary file for tesseract output
    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as temp:
        temp_path = temp.name
    try:
        # Run tesseract with the "tsv" output format
        cmd = [tesseract_path, image_path, temp_path[:-4], "-l", lang, "--psm", "6", "tsv"]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        # Read the tsv output
        tsv_path = temp_path[:-4] + ".tsv"
        boxes = []
        with open(tsv_path, encoding="utf-8") as f:
            lines = f.readlines()[1:]  # skip header
            for line in lines:
                parts = line.strip().split("\t")
                if len(parts) >= 11 and parts[0] != "":
                    try:
                        left = int(parts[6])
                        top = int(parts[7])
                        width = int(parts[8])
                        height = int(parts[9])
                        text = parts[11]
                        if text.strip() != "":
                            boxes.append(((left, top, left + width, top + height), text))
                    except Exception:
                        continue
        os.remove(tsv_path)
        return boxes
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def remove_text(input_path: str, output_path: str) -> None:
    print(f"[INFO]: Input image is {input_path}.")
    img = cv2.imread(input_path)
    mask = np.ones((img.shape[0], img.shape[1]), dtype=np.uint8) * 255
    boxes = get_tesseract_boxes(input_path)
    # Draw bounding boxes for debugging
    debug_img = img.copy()
    for (left, top, right, bottom), _ in boxes:
        cv2.rectangle(debug_img, (left, top), (right, bottom), (0, 0, 255), 2)
    cv2.imwrite("debug_boxes.png", debug_img)
    for (left, top, right, bottom), _ in boxes:
        crop = img[top:bottom, left:right]
        if crop.size == 0:
            continue
        crop = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        crop = cv2.threshold(crop, 155, 255, cv2.THRESH_BINARY)[1]
        crop = cv2.morphologyEx(crop, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        crop = cv2.erode(crop, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)))
        mask[top:bottom, left:right] = crop
    cv2.xphoto.inpaint(src=img, mask=mask, dst=img, algorithmType=cv2.xphoto.INPAINT_FSR_FAST)
    cv2.imwrite(output_path, img)
    print(f"[INFO]: Output is written to {output_path}.")
    print(f"[INFO]: Debug bounding boxes image saved as debug_boxes.png.")


def main() -> None:
    input_path: str = "Screenshot 2025-04-23 121756.png"
    output_path: str = "output.png"
    remove_text(input_path, output_path)

if __name__ == "__main__":
    main()