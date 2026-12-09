
import argparse
import json
import textwrap
import cv2
import numpy as np

from pathlib import Path
from datetime import timedelta
from cactus import Mirage


# ==================================================
# PROJECT PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ASSETS_DIR = PROJECT_ROOT / "assets"
OUTPUT_DIR = PROJECT_ROOT / "output"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==================================================
# JSON RESPONSE HELPERS
# ==================================================

def normalize_result(result):
    """Convert Mirage output into a Python dictionary."""

    if isinstance(result, str):
        try:
            result = json.loads(result)
        except json.JSONDecodeError:
            return {}

    return result if isinstance(result, dict) else {}


def find_nested_value(data, keys):
    """Find the first matching key recursively."""

    if isinstance(data, dict):
        for key in keys:
            if key in data and data[key] is not None:
                return data[key]

        for value in data.values():
            found = find_nested_value(value, keys)
            if found is not None:
                return found

    elif isinstance(data, list):
        for item in data:
            found = find_nested_value(item, keys)
            if found is not None:
                return found

    return None


def collect_text(data, accepted_keys):
    """Collect useful natural-language descriptions."""

    results = []

    if isinstance(data, dict):
        for key, value in data.items():

            if key.lower() in accepted_keys:

                if isinstance(value, str) and value.strip():
                    results.append(value.strip())

                elif isinstance(value, list):
                    for item in value:
                        if isinstance(item, str) and item.strip():
                            results.append(item.strip())

                        elif isinstance(item, dict):
                            results.extend(
                                collect_text(item, accepted_keys)
                            )

                elif isinstance(value, dict):
                    results.extend(
                        collect_text(value, accepted_keys)
                    )

            elif isinstance(value, (dict, list)):
                results.extend(
                    collect_text(value, accepted_keys)
                )

    elif isinstance(data, list):
        for item in data:
            results.extend(
                collect_text(item, accepted_keys)
            )

    # Remove duplicate descriptions.
    unique = []
    for item in results:
        if item not in unique:
            unique.append(item)

    return unique


def get_activity_description(result):
    """
    Prefer explicit event/action descriptions.
    Fall back to scene description.
    Never invent an activity.
    """

    event_text = collect_text(
        result,
        {
            "events",
            "event",
            "action",
            "activity",
            "description",
            "summary",
            "text"
        }
    )

    if event_text:
        return " | ".join(event_text[:3])

    scene_text = collect_text(
        result,
        {
            "scene",
            "description",
            "summary",
            "caption"
        }
    )

    if scene_text:
        return " | ".join(scene_text[:2])

    reasoning = find_nested_value(
        result,
        ["reasoning"]
    )

    if isinstance(reasoning, str) and reasoning.strip():
        return reasoning.strip()

    # Fallback: describe detected object names only.
    objects = extract_objects(result)

    names = [
        str(obj.get("name", "")).strip()
        for obj in objects
        if obj.get("name")
    ]

    if names:
        return "Visible objects: " + ", ".join(names[:8])

    return "No clear scene description available."


# ==================================================
# OBJECT EXTRACTION
# ==================================================

def extract_objects(result):

    objects = result.get("objects")

    if isinstance(objects, list):
        return objects

    for key in ("result", "data", "output"):
        nested = result.get(key)

        if isinstance(nested, dict):
            found = extract_objects(nested)

            if found:
                return found

    return []


# ==================================================
# OBJECT LABELS
# ==================================================

def get_object_label(obj):

    name = str(obj.get("name", "Object")).upper()

    score = obj.get("score")

    label = name

    if isinstance(score, (int, float)):
        label += f" {score:.2f}"

    return label


# ==================================================
# BOUNDING BOX CONVERSION
# ==================================================

def convert_bbox(bbox, width, height):

    if not isinstance(bbox, (list, tuple)):
        return None

    if len(bbox) != 4:
        return None

    try:
        x1, y1, x2, y2 = map(float, bbox)

        # Mirage uses normalized 0-1000 coordinates.
        x1 = int(x1 * width / 1000)
        y1 = int(y1 * height / 1000)
        x2 = int(x2 * width / 1000)
        y2 = int(y2 * height / 1000)

        x1 = max(0, min(width - 1, x1))
        y1 = max(0, min(height - 1, y1))
        x2 = max(0, min(width - 1, x2))
        y2 = max(0, min(height - 1, y2))

        if x2 <= x1 or y2 <= y1:
            return None

        return x1, y1, x2, y2

    except (ValueError, TypeError):
        return None


# ==================================================
# DRAW OBJECT BOXES
# ==================================================

def draw_objects(frame, objects):

    height, width = frame.shape[:2]

    for obj in objects:

        if not isinstance(obj, dict):
            continue

        bbox = convert_bbox(
            obj.get("bbox"),
            width,
            height
        )

        if bbox is None:
            continue

        x1, y1, x2, y2 = bbox

        label = get_object_label(obj)

        # Bounding box.
        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 220, 0),
            2
        )

        # Label background.
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        thickness = 2

        (text_width, text_height), baseline = cv2.getTextSize(
            label,
            font,
            font_scale,
            thickness
        )

        label_y = max(0, y1 - text_height - 12)

        cv2.rectangle(
            frame,
            (x1, label_y),
            (min(width - 1, x1 + text_width + 10),
             label_y + text_height + 10),
            (0, 150, 0),
            -1
        )

        cv2.putText(
            frame,
            label,
            (x1 + 5, label_y + text_height + 3),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA
        )

    return frame


# ==================================================
# DRAW SCENE UNDERSTANDING PANEL
# ==================================================

def draw_activity_panel(frame, description, timestamp):

    height, width = frame.shape[:2]

    overlay = frame.copy()

    panel_height = min(125, height // 2)

    # Dark transparent panel.
    cv2.rectangle(
        overlay,
        (0, 0),
        (width, panel_height),
        (15, 15, 15),
        -1
    )

    frame = cv2.addWeighted(
        overlay,
        0.82,
        frame,
        0.18,
        0
    )

    # Header.
    cv2.putText(
        frame,
        "MIRAGE | VIDEO UNDERSTANDING",
        (15, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (0, 220, 0),
        2,
        cv2.LINE_AA
    )

    # Timestamp.
    cv2.putText(
        frame,
        timestamp,
        (width - 130, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (220, 220, 220),
        1,
        cv2.LINE_AA
    )

    # Activity description.
    description = " ".join(str(description).split())

    max_chars = max(25, min(100, width // 11))

    lines = textwrap.wrap(
        description,
        width=max_chars
    )

    y = 53

    for line in lines[:3]:

        cv2.putText(
            frame,
            line,
            (15, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        y += 23

    return frame


# ==================================================
# MAIN VIDEO PROCESSING
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description="Mirage VLM Video Understanding"
    )

    parser.add_argument(
        "--input",
        default="assets/test.mp4"
    )

    parser.add_argument(
        "--output",
        default="output/mirage_video_understanding.mp4"
    )

    parser.add_argument(
        "--sample-fps",
        type=float,
        default=1.0,
        help="Number of frames analyzed by Mirage per second"
    )

    args = parser.parse_args()

    if args.sample_fps <= 0:
        raise ValueError("--sample-fps must be greater than zero.")

    input_path = Path(args.input)

    if not input_path.is_absolute():
        input_path = PROJECT_ROOT / input_path

    output_path = Path(args.output)

    if not output_path.is_absolute():
        output_path = PROJECT_ROOT / output_path

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    debug_path = output_path.parent / "mirage_video_understanding.jsonl"

    if not input_path.exists():
        raise FileNotFoundError(
            f"Video not found: {input_path}"
        )

    # Open video.
    cap = cv2.VideoCapture(str(input_path))

    if not cap.isOpened():
        raise RuntimeError("Could not open input video.")

    video_fps = cap.get(cv2.CAP_PROP_FPS)

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    if video_fps <= 0:
        video_fps = 30.0

    inference_interval = max(
        1,
        round(video_fps / args.sample_fps)
    )

    print("\n========================================")
    print("       MIRAGE VIDEO UNDERSTANDING")
    print("========================================")
    print(f"Input:         {input_path}")
    print(f"Output:        {output_path}")
    print(f"Resolution:    {width}x{height}")
    print(f"Video FPS:     {video_fps:.2f}")
    print(f"Total frames:  {total_frames}")
    print(f"Analysis FPS:  {args.sample_fps}")
    print("========================================\n")

    # Initialize Mirage.
    print("Loading Mirage VLM...")
    vision = Mirage()

    # Create video writer.
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        video_fps,
        (width, height)
    )

    if not writer.isOpened():
        raise RuntimeError("Could not create output video.")

    frame_index = 0
    inference_count = 0

    latest_description = "Waiting for scene analysis..."
    latest_objects = []

    # Save one JSON record per analyzed frame.
    debug_file = open(
        debug_path,
        "w",
        encoding="utf-8"
    )

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            # Analyze selected frames.
            if frame_index % inference_interval == 0:

                timestamp_seconds = frame_index / video_fps

                timestamp = str(
                    timedelta(seconds=int(timestamp_seconds))
                )

                print(
                    f"\nAnalyzing frame {frame_index}/{total_frames} "
                    f"at {timestamp}"
                )

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )

                try:

                    # IMPORTANT:
                    # No teacher/classroom/activity prompt.
                    # Mirage independently describes the frame.
                    result = vision.describe(rgb_frame)

                    result = normalize_result(result)

                    inference_count += 1

                    latest_description = get_activity_description(
                        result
                    )

                    latest_objects = extract_objects(result)

                    # Save raw response for debugging.
                    debug_record = {
                        "frame": frame_index,
                        "timestamp_seconds": timestamp_seconds,
                        "description": latest_description,
                        "result": result
                    }

                    debug_file.write(
                        json.dumps(
                            debug_record,
                            ensure_ascii=False,
                            default=str
                        ) + "\n"
                    )

                    debug_file.flush()

                    print("Scene understanding:")
                    print(latest_description)

                    print(
                        f"Objects detected: {len(latest_objects)}"
                    )

                except Exception as error:

                    print(f"Mirage inference error: {error}")

                    latest_description = (
                        "Scene analysis failed for this frame."
                    )

                    latest_objects = []

            # Draw latest scene understanding.
            frame = draw_objects(
                frame,
                latest_objects
            )

            current_timestamp = str(
                timedelta(
                    seconds=int(frame_index / video_fps)
                )
            )

            frame = draw_activity_panel(
                frame,
                latest_description,
                current_timestamp
            )

            writer.write(frame)

            frame_index += 1

            if frame_index % 100 == 0:
                print(
                    f"Rendered {frame_index}/{total_frames} frames"
                )

    finally:

        debug_file.close()
        cap.release()
        writer.release()

    print("\n========================================")
    print("VIDEO UNDERSTANDING COMPLETE")
    print("========================================")
    print(f"Video:       {output_path}")
    print(f"Debug JSONL: {debug_path}")
    print(f"Frames:      {frame_index}")
    print(f"Inferences:  {inference_count}")
    print("========================================")


if __name__ == "__main__":
    main()
