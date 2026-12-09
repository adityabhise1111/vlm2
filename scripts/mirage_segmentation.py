
import argparse
import json
import cv2
import numpy as np

from pathlib import Path
from cactus import Mirage


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets"
OUTPUT_DIR = PROJECT_ROOT / "output"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# TARGET CLASS FILTERS
# --------------------------------------------------

PERSON_LABELS = {
    "person", "people", "human",
    "man", "woman", "boy", "girl", "child",
    "teacher", "student", "adult"
}

BLACKBOARD_LABELS = {
    "blackboard", "chalkboard",
    "whiteboard", "board"
}


def matches_target(name, target_class):
    name = str(name).lower().strip()

    if target_class == "all":
        return True

    if target_class == "person":
        return any(label in name for label in PERSON_LABELS)

    if target_class == "blackboard":
        return any(label in name for label in BLACKBOARD_LABELS)

    return False


# --------------------------------------------------
# EXTRACT OBJECTS FROM MIRAGE RESPONSE
# --------------------------------------------------

def extract_objects(result):
    if not isinstance(result, dict):
        return []

    if isinstance(result.get("objects"), list):
        return result["objects"]

    for key in ("result", "data", "output"):
        nested = result.get(key)

        if isinstance(nested, dict):
            objects = extract_objects(nested)
            if objects:
                return objects

    return []


# --------------------------------------------------
# CONVERT MIRAGE POLYGON TO OPENCV POINTS
# --------------------------------------------------

def polygon_to_points(polygon, width, height):
    """
    Mirage polygon coordinates are normalized to 0-1000.

    Supports:
        [x1, y1, x2, y2, ...]
    and:
        [[x1, y1], [x2, y2], ...]
    """

    if not isinstance(polygon, list):
        return None

    try:
        # Flat coordinate list
        if polygon and isinstance(polygon[0], (int, float)):
            if len(polygon) < 6 or len(polygon) % 2 != 0:
                return None

            points = np.array(
                polygon,
                dtype=np.float32
            ).reshape(-1, 2)

        # Already paired coordinates
        elif polygon and isinstance(polygon[0], (list, tuple)):
            points = np.array(
                polygon,
                dtype=np.float32
            ).reshape(-1, 2)

        else:
            return None

        if len(points) < 3:
            return None

        # Convert normalized coordinates to pixels.
        points[:, 0] = points[:, 0] * (width - 1) / 1000
        points[:, 1] = points[:, 1] * (height - 1) / 1000

        points = np.round(points).astype(np.int32)

        points[:, 0] = np.clip(points[:, 0], 0, width - 1)
        points[:, 1] = np.clip(points[:, 1], 0, height - 1)

        return points

    except (ValueError, TypeError):
        return None


# --------------------------------------------------
# GET VALID POLYGONS
# --------------------------------------------------

def get_mask_polygons(mask_data, width, height):
    if not isinstance(mask_data, list) or not mask_data:
        return []

    # A single flat polygon
    if isinstance(mask_data[0], (int, float)):
        mask_data = [mask_data]

    polygons = []

    for polygon in mask_data:
        points = polygon_to_points(
            polygon,
            width,
            height
        )

        if points is None:
            continue

        area = abs(cv2.contourArea(points))

        if area < 10:
            continue

        polygons.append((area, points))

    if not polygons:
        return []

    # Keep the largest polygon to avoid small noisy fragments.
    polygons.sort(key=lambda item: item[0], reverse=True)

    largest_area = polygons[0][0]

    # Ignore tiny disconnected fragments.
    filtered = [
        points
        for area, points in polygons
        if area >= largest_area * 0.01
    ]

    return filtered


# --------------------------------------------------
# DRAW SEGMENTATION
# --------------------------------------------------

def draw_segmentation(frame, objects, alpha=0.38):
    height, width = frame.shape[:2]

    overlay = frame.copy()
    outline_items = []
    label_items = []

    for obj in objects:
        mask_data = obj.get("mask")

        polygons = get_mask_polygons(
            mask_data,
            width,
            height
        )

        if not polygons:
            continue

        # Fill the actual segmentation area.
        cv2.fillPoly(
            overlay,
            polygons,
            (0, 200, 0)
        )

        outline_items.extend(polygons)

        name = str(obj.get("name", "object")).upper()
        score = float(obj.get("score", 0))

        bbox = obj.get("bbox")

        if isinstance(bbox, list) and len(bbox) == 4:
            x1, y1, x2, y2 = bbox

            x1 = int(x1 * (width - 1) / 1000)
            y1 = int(y1 * (height - 1) / 1000)

            label_items.append(
                (x1, y1, f"{name} {score:.2f}")
            )

    # Blend filled mask with original frame.
    frame = cv2.addWeighted(
        overlay,
        alpha,
        frame,
        1 - alpha,
        0
    )

    # Draw sharp green outlines.
    for polygon in outline_items:
        cv2.polylines(
            frame,
            [polygon],
            isClosed=True,
            color=(0, 255, 0),
            thickness=2,
            lineType=cv2.LINE_AA
        )

    # Draw labels.
    for x, y, label in label_items:
        y = max(y - 10, 25)

        cv2.putText(
            frame,
            label,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

    return frame


# --------------------------------------------------
# MAIN VIDEO PROCESSING
# --------------------------------------------------

def main():

    parser = argparse.ArgumentParser(
        description="Mirage VLM Video Segmentation"
    )

    parser.add_argument(
        "--input",
        default="assets/test.mp4"
    )

    parser.add_argument(
        "--output",
        default="output/mirage_segmentation.mp4"
    )

    parser.add_argument(
        "--sample-fps",
        type=float,
        default=2.0
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.10
    )

    parser.add_argument(
        "--max-objects",
        type=int,
        default=50
    )

    parser.add_argument(
        "--target-class",
        choices=["person", "blackboard", "all"],
        default="person"
    )

    parser.add_argument(
        "--alpha",
        type=float,
        default=0.38
    )

    args = parser.parse_args()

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

    debug_path = output_path.parent / "mirage_segmentation_result.json"

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input video not found: {input_path}"
        )

    # Open video.
    cap = cv2.VideoCapture(str(input_path))

    if not cap.isOpened():
        raise RuntimeError("Could not open input video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0:
        fps = 30.0

    if args.sample_fps <= 0:
        raise ValueError("--sample-fps must be greater than zero.")

    inference_interval = max(
        1,
        round(fps / args.sample_fps)
    )

    print("\n======================================")
    print("       MIRAGE SEGMENTATION")
    print("======================================")
    print(f"Input:          {input_path}")
    print(f"Output:         {output_path}")
    print(f"Resolution:     {width}x{height}")
    print(f"Video FPS:      {fps:.2f}")
    print(f"Total frames:   {total_frames}")
    print(f"Inference FPS:  {args.sample_fps}")
    print(f"Target class:   {args.target_class}")
    print("======================================\n")

    # Initialize Mirage.
    print("Initializing Mirage...")
    vision = Mirage()

    # Output video writer.
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        raise RuntimeError("Could not create output video.")

    frame_index = 0
    inference_count = 0

    latest_objects = []
    first_result_saved = False

    while True:

        success, frame = cap.read()

        if not success:
            break

        # Run inference at selected intervals.
        if frame_index % inference_interval == 0:

            print(
                f"\nInference {inference_count + 1} | "
                f"Frame {frame_index}/{total_frames}"
            )

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            try:
                result = vision.describe(
                    rgb_frame,
                    sections=["objects"],
                    fields=["bbox", "score", "mask"],
                    mask_format="polygons",
                    conf=args.conf,
                    max_objects=args.max_objects
                )

                inference_count += 1

                # Save the first raw response.
                if not first_result_saved:
                    with open(
                        debug_path,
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

                    first_result_saved = True

                objects = extract_objects(result)

                # Filter by requested target class and confidence.
                latest_objects = [
                    obj for obj in objects
                    if isinstance(obj, dict)
                    and matches_target(
                        obj.get("name", ""),
                        args.target_class
                    )
                    and float(obj.get("score", 1.0)) >= args.conf
                    and obj.get("mask") is not None
                ]

                print(
                    f"Objects returned: {len(objects)} | "
                    f"Target masks: {len(latest_objects)}"
                )

                for obj in latest_objects:
                    print(
                        f"  {obj.get('name')} "
                        f"(confidence: {obj.get('score', 0):.3f})"
                    )

            except Exception as error:
                print(f"Mirage inference error: {error}")

                # Avoid displaying a stale mask after a failed inference.
                latest_objects = []

        # Draw the most recent segmentation result.
        # The mask is held between inference frames.
        if latest_objects:
            frame = draw_segmentation(
                frame,
                latest_objects,
                alpha=args.alpha
            )

        writer.write(frame)

        frame_index += 1

        if frame_index % 100 == 0:
            print(
                f"Processed {frame_index}/{total_frames} frames"
            )

    cap.release()
    writer.release()

    print("\n======================================")
    print("SEGMENTATION COMPLETE")
    print("======================================")
    print(f"Video: {output_path}")
    print(f"Debug JSON: {debug_path}")
    print(f"Inference calls: {inference_count}")
    print("======================================\n")


if __name__ == "__main__":
    main()
