import logging

import av
import cv2
import numpy as np
from paddleocr import PaddleOCR
from paddleocr.ppocr.utils.logging import get_logger
from tqdm import tqdm

logger = get_logger()
logger.setLevel(logging.WARNING)

ocr = PaddleOCR(lang="ch")

def get_opacity_kernel(opacity: float) -> int:
    kernel_size = int(101 * opacity)
    kernel_size = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
    if kernel_size < 1:
        kernel_size = 1
    return kernel_size

def get_boxes(image_path, lang: str = "ch", padding: int = 20):
    result = ocr.ocr(image_path, cls=False, rec=False)

    result = result[0]
    if result is None:
        return []
    boxes = []
    for line in result:
        pts = np.array(line, np.int32)
        expanded_pts = pts + np.array([[-padding, -padding], [padding, -padding], [padding, padding], [-padding, padding]])
        boxes.append(expanded_pts.reshape((-1, 1, 2)))
    return boxes


def remove_text(input_path: str, output_path: str, opacity: float = 1.0) -> None:
    print(f"[INFO]: Input image is {input_path}.")
    img = cv2.imread(input_path)
    boxes = get_boxes(input_path)

    debug_img = img.copy()
    for pts in boxes:
        cv2.polylines(debug_img, [pts], isClosed=True, color=(0, 255, 0), thickness=2)

        # Create mask from polygon
        mask = np.zeros(img.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [pts], 255)

        raduis = get_opacity_kernel(opacity)
        blurred = cv2.GaussianBlur(img, (raduis, raduis), 0)
        if opacity > 0:
            mask = mask.astype(np.uint8)
            img = np.where(mask[:, :, None].astype(bool), blurred, img)

    cv2.imwrite("debug_boxes.png", debug_img)
    cv2.imwrite(output_path, img)
    print(f"[INFO]: Output is written to {output_path}.")
    print(f"[INFO]: Debug bounding boxes image saved as debug_boxes.png.")


def process_video(input_video: str, output_video: str, opacity: float = 1.0) -> None:
    input_container = av.open(input_video)
    video_stream = next(s for s in input_container.streams if s.type == "video")

    frame_rate = (
        video_stream.average_rate
        if hasattr(video_stream, "average_rate") and video_stream.average_rate is not None
        else 30
    )

    output_container = av.open(output_video, mode="w")
    output_stream = output_container.add_stream("h264", rate=frame_rate)
    output_stream.width = video_stream.width
    output_stream.height = video_stream.height
    output_stream.pix_fmt = video_stream.pix_fmt

    total_frames = video_stream.frames

    for frame in tqdm(input_container.decode(video=0), total=total_frames, desc="Processing video"):
        img = frame.to_ndarray(format="bgr24")

        processed_frame = img.copy()
        boxes = get_boxes(img)

        debug_img = img.copy()
        for pts in boxes:
            cv2.polylines(debug_img, [pts], isClosed=True, color=(0, 255, 0), thickness=2)

            mask = np.zeros(img.shape[:2], dtype=np.uint8)
            cv2.fillPoly(mask, [pts], 255)

            raduis = get_opacity_kernel(opacity)
            blurred = cv2.GaussianBlur(img, (raduis, raduis), 0)
            if opacity > 0:
                mask = mask.astype(np.uint8)
                processed_frame = np.where(mask[:, :, None].astype(bool), blurred, processed_frame)

        processed_frame = av.VideoFrame.from_ndarray(processed_frame, format="bgr24")

        for packet in output_stream.encode(processed_frame):
            output_container.mux(packet)

    for packet in output_stream.encode():
        output_container.mux(packet)

    input_container.close()
    output_container.close()


def main() -> None:
    # Video processing
    input_video: str = "input.mp4"
    output_video: str = "output.mp4"
    process_video(input_video, output_video, opacity=1.0)


if __name__ == "__main__":
    main()
