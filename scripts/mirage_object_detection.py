
import cv2
import numpy as np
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

# Create output folder automatically
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_objects(result):
    """
    Extract object records from Mirage's structured response.
    """
    if isinstance(result, str):
        result = json.loads(result)

    if not isinstance(result, dict):
        raise ValueError("Unexpected Mirage response format")

    if isinstance(result.get("objects"), list):
        return result["objects"]

    # Handle a possible nested response.
    for key in ("result", "data", "output"):
        nested = result.get(key)
        if isinstance(nested, dict):
            if isinstance(nested.get("objects"), list):
                return nested["objects"]

    return []


def draw_detections(frame, objects, min_confidence):
    """
    Draw Mirage bounding boxes and labels on a video frame.
    """

    height, width = frame.shape[:2]

    for obj in objects:

        if not isinstance(obj, dict):
            continue

        bbox = obj.get("bbox")

        if bbox is None:
            continue

        # Mirage uses coordinates from 0 to 1000.
        if isinstance(bbox, dict):
            x1 = bbox.get("x1", bbox.get("x0", 0))
            y1 = bbox.get("y1", bbox.get("y0", 0))
            x2 = bbox.get("x2", bbox.get("x1", 0))
            y2 = bbox.get("y2", bbox.get("y1", 0))

        elif isinstance(bbox, (list, tuple)) and len(bbox) == 4:
            x1, y1, x2, y2 = bbox

        else:
            continue

        # Handle malformed coordinates.
        try:
            coordinates = [float(v) for v in (x1, y1, x2, y2)]
        except (TypeError, ValueError):
            continue

        # Convert normalized coordinates to pixels.
        x1, y1, x2, y2 = coordinates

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

        label = str(
            obj.get("name")
            or obj.get("label")
            or obj.get("class")
            or "Object"
        )

        score = obj.get("score", obj.get("confidence"))

        try:
            score = float(score) if score is not None else None
        except (TypeError, ValueError):
            score = None

        if score is not None and score < min_confidence:
            continue

        # Draw bounding rectangle.
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 255),
            2
        )

        # Draw label.
        if score is not None:
            text = f"{label} {score * 100:.0f}%"
        else:
            text = label

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        thickness = 2

        (text_width, text_height), baseline = cv2.getTextSize(
            text, font, font_scale, thickness
        )

        label_y = max(text_height + 8, y1)

        cv2.rectangle(
            frame,
            (x1, label_y - text_height - 8),
            (min(width - 1, x1 + text_width + 8), label_y + baseline),
            (0, 255, 255),
            -1
        )

        cv2.putText(
            frame,
            text,
            (x1 + 4, label_y - 4),
            font,
            font_scale,
            (0, 0, 0),
            thickness
        )

    return frame


def main():

    parser = argparse.ArgumentParser(
        description="Mirage object detection on video"
    )

    # Input defaults to assets/test.mp4
    parser.add_argument(
        "--input",
        default=str(ASSETS_DIR / "test.mp4"),
        help="Input video path"
    )

    # Output defaults to output/mirage_detection.mp4
    parser.add_argument(
        "--output",
        default=str(OUTPUT_DIR / "mirage_detection.mp4"),
        help="Output annotated video path"
    )

    parser.add_argument(
        "--sample-fps",
        type=float,
        default=2.0,
        help="Number of video frames to analyze per second"
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Minimum displayed detection score"
    )

    parser.add_argument(
        "--max-objects",
        type=int,
        default=30
    )

    args = parser.parse_args()

    input_path = Path(args.input).resolve()
    output_path = Path(args.output).resolve()

    # Ensure output directory exists, including custom output paths.
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input video not found: {input_path}\n"
            f"Place your video inside: {ASSETS_DIR}"
        )

    if args.sample_fps <= 0:
        raise ValueError("--sample-fps must be greater than zero")

    print("\nInitializing Mirage...")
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

    # Select the frame interval for Mirage inference.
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
    current_objects = []
    inference_count = 0
    total_inference_time = 0

    # JSON debug output inside output folder.
    json_output_path = OUTPUT_DIR / "mirage_first_result.json"

    print("\nStarting object detection...\n")

    try:
        while True:

            success, frame = cap.read()

            if not success:
                break

            # Run Mirage on selected frames.
            if frame_number % interval == 0:

                # OpenCV uses BGR; Mirage expects RGB.
                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                start_time = time.perf_counter()

                result = vision.describe(
                    rgb_frame,
                    sections=["objects"],
                    fields=["bbox", "score"],
                    conf=args.conf,
                    max_objects=args.max_objects
                )

                inference_time = time.perf_counter() - start_time

                total_inference_time += inference_time
                inference_count += 1

                current_objects = extract_objects(result)

                print(
                    f"Frame {frame_number}/{total_frames} | "
                    f"Objects: {len(current_objects)} | "
                    f"Inference: {inference_time * 1000:.0f} ms"
                )

                # Save the first response for debugging.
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

            # Draw the most recent detections on this frame.
            annotated_frame = draw_detections(
                frame,
                current_objects,
                args.conf
            )

            writer.write(annotated_frame)

            frame_number += 1

    finally:
        cap.release()
        writer.release()

    print("\nDetection completed!")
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
