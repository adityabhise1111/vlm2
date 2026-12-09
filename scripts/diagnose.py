import cv2
import json
from cactus import Mirage

cap = cv2.VideoCapture("assets/test.mp4")
ok, frame = cap.read()
cap.release()

if not ok:
    raise RuntimeError("Could not read video")

cv2.imwrite("output/segmentation_test_frame.jpg", frame)

vision = Mirage()

result = vision.describe(
    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
    sections=["objects"],
    fields=["bbox", "score", "mask"],
    mask_format="polygons",
    conf=0.10,
    max_objects=50
)

with open("output/segmentation_debug.json", "w", encoding="utf-8") as f:
    json.dump(result, f, indent=2, ensure_ascii=False, default=str)

print(json.dumps(result, indent=2, ensure_ascii=False, default=str))