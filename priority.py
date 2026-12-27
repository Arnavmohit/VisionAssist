import time


class ObjectPriority:

    def __init__(self):

        self.priority = {
            "car": 100,
            "bus": 100,
            "truck": 100,
            "motorcycle": 95,
            "bicycle": 90,
            "person": 80,
            "dog": 75,
            "chair": 70,
            "bench": 70,
            "dining table": 65,
            "suitcase": 60,
            "backpack": 50,
            "cell phone": 40,
            "bottle": 30,
            "cup": 30,
            "book": 20
        }

        self.frame_counts = {}
        self.last_seen = {}
        self.last_announced = {}

        self.required_frames = 3
        self.repeat_interval = 10

    def process(self, detected_objects):

        now = time.monotonic()
        current_objects = {}

        for name, position, confidence in detected_objects:

            key = (name, position)

            current_objects[key] = max(
                confidence,
                current_objects.get(key, 0)
            )

        # Remove objects missing from the current frame
        for key in list(self.frame_counts):

            if key not in current_objects:
                del self.frame_counts[key]

        # Clear old object history
        for key in list(self.last_seen):

            if now - self.last_seen[key] > 2:
                self.last_seen.pop(key, None)
                self.last_announced.pop(key, None)

        candidates = []

        for key, confidence in current_objects.items():

            name, position = key

            self.last_seen[key] = now

            self.frame_counts[key] = (
                self.frame_counts.get(key, 0) + 1
            )

            # Require stable detection
            if self.frame_counts[key] < self.required_frames:
                continue

            last_time = self.last_announced.get(
                key, float("-inf")
            )

            if now - last_time < self.repeat_interval:
                continue

            score = self.priority.get(name, 25)

            # Give newly detected objects extra priority
            if key not in self.last_announced:
                score += 100

            score += confidence * 10

            candidates.append(
                (name, position, score)
            )

        candidates.sort(
            key=lambda item: item[2],
            reverse=True
        )

        return candidates

    def mark_announced(self, name, position):

        self.last_announced[(name, position)] = (
            time.monotonic()
        )