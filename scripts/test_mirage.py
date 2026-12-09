
import cactus
import time
import json

print("Loading Mirage...")
vision = cactus.Mirage()

image = "test.jpg"

# Test 1: Full visual understanding
print("\n--- FULL PERCEPTION TEST ---")

start = time.perf_counter()
result = vision.describe(image)
latency = (time.perf_counter() - start) * 1000

print("Latency:", round(latency, 2), "ms")
print(json.dumps(result, indent=2, ensure_ascii=False, default=str))

# Test 2: Structured decisions
print("\n--- STRUCTURED DECISION TEST ---")

schema = {
    "scene": {
        "enum": ["industrial", "street", "office", "natural", "other"]
    },
    "contains_person": {
        "enum": ["yes", "no", "uncertain"]
    }
}

start = time.perf_counter()
decision = vision.extract(image, schema)
print("Latency:", round((time.perf_counter() - start) * 1000, 2), "ms")
print(json.dumps(decision, indent=2, ensure_ascii=False, default=str))
