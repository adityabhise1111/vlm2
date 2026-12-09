
import cactus
import cv2
import numpy as np
import time
import os
import textwrap

# ==========================================
# CONFIGURATION
# ==========================================

IMAGE_PATH = "test.jpg"

OUTPUT_COMBINED = "mirage_visualization.jpg"
OUTPUT_BOXES = "mirage_boxes.jpg"
OUTPUT_MASKS = "mirage_masks.jpg"

# ==========================================
# HELPERS
# ==========================================

def get_color(name):
    """Generate a consistent color for each object class."""
    colors = [
        (255, 100, 50),
        (50, 220, 50),
        (50, 150, 255),
        (220, 50, 220),
        (0, 220, 220),
        (255, 180, 50),
    ]
    return colors[sum(ord(c) for c in str(name)) % len(colors)]


def get_polygon(mask):
    """Convert Mirage mask coordinates into OpenCV polygon format."""
    if not mask:
        return None

    arr = np.array(mask)

    # Flat coordinate format: [x1, y1, x2, y2, ...]
    if arr.ndim == 1:
        if len(arr) < 6:
            return None
        arr = arr[:len(arr) // 2 * 2].reshape(-1, 2)

    # Nested coordinate format: [[x1,y1], [x2,y2], ...]
    if arr.ndim == 2 and arr.shape[1] == 2 and len(arr) >= 3:
        return arr.astype(np.int32).reshape((-1, 1, 2))

    return None


def draw_label(image, text, x, y, color):
    """Draw a readable label with a colored background."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 2

    (w, h), baseline = cv2.getTextSize(
        text, font, scale, thickness
    )

    y = max(y, h + 8)

    cv2.rectangle(
        image,
        (x, y - h - 8),
        (x + w + 8, y + baseline),
        color,
        -1
    )

    cv2.putText(
        image,
        text,
        (x + 4, y - 4),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )


# ==========================================
# LOAD IMAGE
# ==========================================

if not os.path.exists(IMAGE_PATH):
    raise FileNotFoundError(
        f"Cannot find {IMAGE_PATH}. Put it in this folder."
    )

original = cv2.imread(IMAGE_PATH)

if original is None:
    raise ValueError("Could not read the image.")

height, width = original.shape[:2]

print(f"Image: {width} x {height}")

# ==========================================
# RUN MIRAGE
# ==========================================

print("\nLoading Mirage...")
vision = cactus.Mirage()

print("Running visual perception...")

start = time.perf_counter()
result = vision.describe(IMAGE_PATH)
latency = (time.perf_counter() - start) * 1000

if not isinstance(result, dict):
    if hasattr(result, "model_dump"):
        result = result.model_dump()
    elif hasattr(result, "dict"):
        result = result.dict()
    else:
        raise TypeError(
            "Unexpected Mirage result format: "
            + str(type(result))
        )

objects = result.get("objects", []) or []
regions = result.get("regions", []) or []
texts = result.get("text", []) or []
relations = result.get("relations", []) or []
events = result.get("events", []) or []
reasoning = result.get("reasoning", "")

print(f"\nInference time: {latency:.2f} ms")
print(f"Objects: {len(objects)}")
print(f"Regions: {len(regions)}")
print(f"Text entries: {len(texts)}")
print(f"Relations: {len(relations)}")
print(f"Events: {len(events)}")

# ==========================================
# PREPARE OUTPUT IMAGES
# ==========================================

box_image = original.copy()
mask_image = original.copy()

# ==========================================
# DRAW SEGMENTATION MASKS
# ==========================================

print("\nDrawing segmentation masks...")

for obj in objects:
    name = obj.get("name", "object")
    mask = obj.get("mask")
    polygon = get_polygon(mask)

    if polygon is None:
        continue

    color = get_color(name)

    cv2.fillPoly(
        mask_image,
        [polygon],
        color
    )

# Blend mask layer with original image
mask_image = cv2.addWeighted(
    mask_image, 0.40,
    original, 0.60,
    0
)

# ==========================================
# DRAW OBJECT DETECTIONS
# ==========================================

print("Drawing bounding boxes and labels...")

for index, obj in enumerate(objects):
    name = str(obj.get("name", "object"))
    bbox = obj.get("bbox")

    if not bbox or len(bbox) != 4:
        continue

    x1, y1, x2, y2 = map(int, bbox)

    # Keep coordinates inside image boundaries
    x1 = max(0, min(x1, width - 1))
    x2 = max(0, min(x2, width - 1))
    y1 = max(0, min(y1, height - 1))
    y2 = max(0, min(y2, height - 1))

    color = get_color(name)

    # Draw box
    cv2.rectangle(
        box_image,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    score = obj.get("score")

    if isinstance(score, (int, float)):
        label = f"{name} {score:.2f}"
    else:
        label = name

    draw_label(
        box_image,
        label,
        x1,
        y1,
        color
    )

# ==========================================
# DRAW OCR RESULTS
# ==========================================

print("Drawing detected text...")

for item in texts:
    if isinstance(item, str):
        print("OCR:", item)
        continue

    if not isinstance(item, dict):
        continue

    detected_text = str(
        item.get("text", item.get("value", ""))
    )

    bbox = item.get("bbox")

    if bbox and len(bbox) == 4:
        x1, y1, x2, y2 = map(int, bbox)

        cv2.rectangle(
            box_image,
            (x1, y1),
            (x2, y2),
            (0, 255, 255),
            2
        )

        draw_label(
            box_image,
            "OCR: " + detected_text[:35],
            x1,
            y1,
            (0, 180, 180)
        )

# ==========================================
# CREATE COMBINED VISUALIZATION
# ==========================================

combined = mask_image.copy()

for obj in objects:
    name = str(obj.get("name", "object"))
    bbox = obj.get("bbox")

    if not bbox or len(bbox) != 4:
        continue

    x1, y1, x2, y2 = map(int, bbox)
    color = get_color(name)

    cv2.rectangle(
        combined,
        (x1, y1),
        (x2, y2),
        color,
        2
    )

    score = obj.get("score")
    label = (
        f"{name} {score:.2f}"
        if isinstance(score, (int, float))
        else name
    )

    draw_label(combined, label, x1, y1, color)

# ==========================================
# ADD INFORMATION PANEL
# ==========================================

panel_height = 145

panel = np.zeros(
    (panel_height, width, 3),
    dtype=np.uint8
)

white = (245, 245, 245)
yellow = (0, 220, 255)

lines = [
    "MIRAGE | VISUAL PERCEPTION",
    f"Objects: {len(objects)}  |  Regions: {len(regions)}  |  OCR: {len(texts)}",
    f"Relations: {len(relations)}  |  Events: {len(events)}",
    f"Inference time: {latency:.2f} ms",
]

if reasoning:
    reasoning_text = str(reasoning).replace("\n", " ")
    lines.append("Scene: " + reasoning_text[:110])

for i, line in enumerate(lines):
    cv2.putText(
        panel,
        line,
        (15, 28 + i * 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        yellow if i == 0 else white,
        1,
        cv2.LINE_AA
    )

combined = np.vstack([combined, panel])

# ==========================================
# SAVE ALL OUTPUTS
# ==========================================

cv2.imwrite(OUTPUT_BOXES, box_image)
cv2.imwrite(OUTPUT_MASKS, mask_image)
cv2.imwrite(OUTPUT_COMBINED, combined)

print("\n===================================")
print("VISUALIZATION COMPLETE")
print("===================================")
print(f"Saved: {OUTPUT_BOXES}")
print(f"Saved: {OUTPUT_MASKS}")
print(f"Saved: {OUTPUT_COMBINED}")
print(f"Inference: {latency:.2f} ms")
print("===================================")

# Automatically open combined result
os.startfile(os.path.abspath(OUTPUT_COMBINED))
