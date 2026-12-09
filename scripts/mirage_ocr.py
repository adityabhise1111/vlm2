
import cv2
import argparse
import json
import time

from pathlib import Path
from cactus import Mirage


# ==========================================
# PROJECT DIRECTORIES
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ASSETS_DIR = PROJECT_ROOT / "assets"
OUTPUT_DIR = PROJECT_ROOT / "output"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_text_regions(result):
    """
    Extract OCR text records from Mirage's response.
    """

    if isinstance(result, str):
        result = json.loads(result)

    if not isinstance(result, dict):
        raise ValueError("Unexpected Mirage response format")

    # Check common OCR response keys.
    for key in ("text", "texts", "text_regions", "text_lines"):
        if isinstance(result.get(key), list):
            return result[key]

    # Handle nested responses.
    for key in ("result", "data", "output"):
        nested = result.get(key)

        if isinstance(nested, dict):
            for text_key in (
                "text", "texts", "text_regions", "text_lines"
            ):
                if isinstance(nested.get(text_key), list):
                    return nested[text_key]

    return []


def draw_ocr(frame, text_regions):
    """
    Draw bounding boxes and recognized text on the frame.
    """

    height, width = frame.shape[:2]

    for item in text_regions:

        if not isinstance(item, dict):
            continue

        bbox = item.get("bbox")

        if bbox is None:
            continue

        if isinstance(bbox, dict):
            x1 = bbox.get("x1", bbox.get("x0", 0))
            y1 = bbox.get("y1", bbox.get("y0", 0))
            x2 = bbox.get("x2", bbox.get("x1", 0))
            y2 = bbox.get("y2", bbox.get("y1", 0))

        elif isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            x1, y1, x2, y2 = bbox

        else:
            continue

        try:
            coordinates = [float(v) for v in (x1, y1, x2, y2)]
        except (TypeError, ValueError):
            continue

        x1, y1, x2, y2 = coordinates

        # Mirage coordinates use a 0-1000 scale.
        if max(abs(v) for v in coordinates) <= 1000:
            x1 = int(x1 / 1000 * width)
            x2 = int(x2 / 1000 * width)
            y1 = int(y1 / 1000 * height)
            y2 = int(y2 / 1000 * height)
        else:
            x1, y1, x2, y2 = map(int, coordinates)

        x1 = max(0, min(width - 1, x1))
        x2 = max(0, min(width - 1, x2))
        y1 = max(0, min(height - 1, y1))
        y2 = max(0, min(height - 1, y2))

        if x2 <= x1 or y2 <= y1:
            continue

        # Extract recognized text.
        recognized_text = str(
            item.get("text")
            or item.get("value")
            or item.get("content")
            or "Text"
        )

        # Draw OCR region.
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 255),
            2
        )

        # Draw recognized text label.
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.5
        thickness = 2

        # Keep labels manageable on screen.
        display_text = recognized_text.replace("\n", " ")[:60]

        (text_width, text_height), baseline = cv2.getTextSize(
            display_text,
            font,
            font_scale,
            thickness
        )

        label_y = max(text_height + 8, y1)

        label_x2 = min(
            width - 1,
            x1 + text_width + 8
        )

        cv2.rectangle(
            frame,
            (x1, label_y - text_height - 8),
            (label_x2, label_y + baseline),
            (0, 255, 255),
            -1
        )

        cv2.putText(
            frame,
            display_text,
            (x1 + 4, label_y - 4),
            font,
            font_scale,
            (0, 0, 0),
            thickness
        )

    return frame


def main():

    parser = argparse.ArgumentParser(
        description="Mirage OCR on video"
    )

    # Same input as object detection script.
    parser.add_argument(
        "--input",
        default=str(ASSETS_DIR / "test.mp4"),
        help="Input video path"
    )

    # Different output filename.
    parser.add_argument(
        "--output",
        default=str(OUTPUT_DIR / "mirage_ocr.mp4"),
        help="Output OCR video path"
    )

    parser.add_argument(
        "--sample-fps",
        type=float,
        default=2.0,
        help="Number of video frames to analyze per second"
    )

    parser.add_argument(
        "--max-text-lines",
        type=int,
        default=50
    )

    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input video not found: {input_path}"
        )

    if args.sample_fps <= 0:
        raise ValueError("--sample-fps must be greater than zero")

    print("\nInitializing Mirage OCR...")
    vision = Mirage()
    print("Mirage initialized.")

    cap = cv2.VideoCapture(str(input_path))

    if not cap.isOpened():
        raise RuntimeError(
            "Could not open video. Check its codec or format."
        )

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0 or width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Invalid video metadata")

    duration = total_frames / fps

    interval = max(1, round(fps / args.sample_fps))
    actual_sample_fps = fps / interval

    print("\nVideo information")
    print("---------------------------")
    print(f"Input: {input_path}")
    print(f"Resolution: {width}x{height}")
    print(f"Original FPS: {fps:.2f}")
    print(f"Duration: {duration:.2f} seconds")
    print(f"Total frames: {total_frames}")
    print(f"Inference FPS: {actual_sample_fps:.2f}")
    print(f"Output: {output_path}")
    print("---------------------------")

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create output video")

    frame_number = 0
    current_text_regions = []
    inference_count = 0
    total_inference_time = 0

    json_output_path = OUTPUT_DIR / "mirage_ocr_result.json"

    print("\nStarting OCR...\n")

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            # Run OCR on selected frames.
            if frame_number % interval == 0:

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                start_time = time.perf_counter()

                result = vision.describe(
                    rgb_frame,
                    sections=["text"],
                    fields=["bbox", "score"],
                    max_text_lines=args.max_text_lines
                )

                inference_time = time.perf_counter() - start_time

                total_inference_time += inference_time
                inference_count += 1

                current_text_regions = extract_text_regions(result)

                print(
                    f"Frame {frame_number}/{total_frames} | "
                    f"Text regions: {len(current_text_regions)} | "
                    f"Inference: {inference_time * 1000:.0f} ms"
                )

                # Save first raw OCR response.
                if inference_count == 1:

                    with open(
                        json_output_path,
                        "w",
                        encoding="utf-8"
                    ) as file:

                        json.dump(
                            result,
                            file,
                            indent=2,
                            ensure_ascii=False,
                            default=str
                        )

            # Draw the most recent OCR regions.
            annotated_frame = draw_ocr(
                frame,
                current_text_regions
            )

            writer.write(annotated_frame)

            frame_number += 1

    finally:
        cap.release()
        writer.release()

    print("\nOCR completed!")
    print("---------------------------")
    print(f"Output video: {output_path}")
    print(f"Debug JSON: {json_output_path}")
    print(f"Frames processed: {frame_number}")
    print(f"Mirage inferences: {inference_count}")

    if inference_count:
        print(
            "Average inference time: "
            f"{(total_inference_time / inference_count) * 1000:.0f} ms"
        )

    print("---------------------------")


if __name__ == "__main__":
    main()
