"""VisionAssist: detection, reading, and conservative currency verification.
D = detection, R = read text, C = scan one banknote, Q = quit.
Run from the existing VisionAssist virtual environment.
Voice commands: Vision detect objects, Vision read text, Vision identify currency.
"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import re
import time
import unicodedata
import json
import queue
import threading

ROOT = Path(__file__).resolve().parent
CURRENCY_NAMES = {f"{n}rs": str(n) for n in (10, 20, 50, 100, 200, 500)}
AMOUNTS = set(CURRENCY_NAMES.values())
WORD_AMOUNTS = {
    "TEN": "10", "TWENTY": "20", "FIFTY": "50",
    "ONE HUNDRED": "100", "TWO HUNDRED": "200", "FIVE HUNDRED": "500",
}
OCR_MIN_CONF = 0.80
YOLO_MIN_CONF = 0.90
STABLE_FRAMES = 20
STABLE_SECONDS = 0.6
SCAN_TIMEOUT = 12.0


def denominations_from_lines(lines):
    """Accept complete amount expressions only; never match a substring of 500."""
    found = set()
    for text, score in lines:
        if score < OCR_MIN_CONF:
            continue
        text = unicodedata.normalize("NFKC", str(text)).upper().strip()
        text = " ".join(text.split())
        match = re.fullmatch(
            r"(?:₹\s*|RS\.?\s*)?([0-9]+)(?:\s*(?:RUPEES?|RS\.?))?", text
        )
        if match and match.group(1) in AMOUNTS:
            found.add(match.group(1))
        words = re.fullmatch(
            r"(TEN|TWENTY|FIFTY|ONE HUNDRED|TWO HUNDRED|FIVE HUNDRED)\s+RUPEES?", text
        )
        if words:
            found.add(WORD_AMOUNTS[words.group(1)])
    return found


class Reader:
    """Only called from the single background OCR worker."""
    def __init__(self):
        self.engine = None

    def lines(self, image):
        if self.engine is None:
            from rapidocr import RapidOCR
            print("Loading OCR engine...", flush=True)
            self.engine = RapidOCR()
        result = self.engine(image)
        if result.txts is None or result.scores is None:
            return []
        return [
            (str(text), float(score))
            for text, score in zip(result.txts, result.scores)
        ]

    def text(self, image):
        return " ".join(t for t, s in self.lines(image) if s >= 0.5)

    def verify(self, crop):
        import cv2
        h, w = crop.shape[:2]
        if h < 40 or w < 80:
            return set()
        # Upscale small notes to help OCR. Do not mirror printed text.
        scale = min(3.0, max(1.0, 900.0 / max(h, w)))
        if scale > 1.0:
            crop = cv2.resize(crop, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_CUBIC)
        lines = self.lines(crop)
        values = denominations_from_lines(lines)
        print("OCR denomination candidates:", sorted(values), flush=True)
        return values


def detect(model, image, color, conf=0.5):
    result = model.predict(image, device=0, conf=conf, imgsz=640,
                           half=True, verbose=False)[0]
    width = image.shape[1]
    objects = []
    for x1, y1, x2, y2, score, cid in result.boxes.data.detach().cpu().tolist():
        center = (x1 + x2) / 2
        position = "Left" if center < width/3 else "Center" if center < 2*width/3 else "Right"
        objects.append({
            "name": result.names[int(cid)].replace("_", " "),
            "position": position, "confidence": score,
            "box": tuple(map(int, (x1, y1, x2, y2))), "color": color,
        })
    return objects


def draw(frame, objects, show_label=True):
    import cv2
    for obj in objects:
        x1, y1, x2, y2 = obj["box"]
        color = obj["color"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = (f'{obj["name"]} | {obj["position"]} | {obj["confidence"]:.2f}'
                 if show_label else "Banknote candidate")
        cv2.putText(frame, label, (x1, max(20, y1-10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def currency_candidate(notes):
    if len(notes) != 1:
        return None
    note = notes[0]
    if note["confidence"] < YOLO_MIN_CONF:
        return None
    return CURRENCY_NAMES.get(note["name"].lower().replace(" ", ""))


def crop_note(image, box):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    return image[max(0, y1):min(h, y2), max(0, x1):min(w, x2)].copy()



# Local, restricted-vocabulary voice commands; no audio files are recorded.
COMMANDS = {
    "vision detect objects": "d",
    "vision detection mode": "d",
    "vision read text": "r",
    "vision reading mode": "r",
    "vision identify currency": "c",
    "vision currency mode": "c",
}


class CommandListener:
    def __init__(self):
        self.audio = queue.Queue(maxsize=16)
        self.commands = queue.Queue(maxsize=1)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)

    def start(self):
        self.thread.start()

    def callback(self, data, frames, timestamp, flags):
        if self.stop.is_set():
            return
        try:
            self.audio.put_nowait(bytes(data))
        except queue.Full:
            # Never let the audio callback block the camera or microphone.
            pass

    def run(self):
        try:
            import sounddevice as sd
            from vosk import Model, KaldiRecognizer, SetLogLevel
            SetLogLevel(-1)
            path = ROOT / "models" / "vosk-model-small-en-in-0.4"
            if not path.is_dir():
                raise FileNotFoundError(f"Speech model missing: {path}")
            print("Loading offline speech recognizer...", flush=True)
            model = Model(str(path))
            if self.stop.is_set():
                return
            device = sd.query_devices(kind="input")
            rate = int(device["default_samplerate"])
            recognizer = KaldiRecognizer(
                model, rate, json.dumps(list(COMMANDS) + ["[unk]"])
            )
            last_key, last_time = None, 0.0
            with sd.RawInputStream(
                samplerate=rate, blocksize=max(1, rate // 4),
                dtype="int16", channels=1, callback=self.callback
            ):
                print("Voice commands ready. Mic:", device["name"], flush=True)
                print("Say: Vision detect objects | Vision read text | Vision identify currency", flush=True)
                while not self.stop.is_set():
                    try:
                        data = self.audio.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    if recognizer.AcceptWaveform(data):
                        phrase = json.loads(recognizer.Result()).get("text", "").strip().lower()
                        key = COMMANDS.get(phrase)
                        now = time.monotonic()
                        if key is None:
                            continue
                        if key == last_key and now - last_time < 2.0:
                            continue
                        try:
                            self.commands.put_nowait((key, now))
                            last_key, last_time = key, now
                            print("Voice command:", phrase, flush=True)
                        except queue.Full:
                            pass
        except Exception as exc:
            print("Voice control unavailable:", exc, flush=True)
            print("Keyboard controls still work.", flush=True)

    def poll(self):
        try:
            key, issued = self.commands.get_nowait()
        except queue.Empty:
            return None
        if time.monotonic() - issued <= 2.0:
            return ord(key)
        return None

    def close(self):
        self.stop.set()
        self.thread.join(timeout=3)



def main():
    import cv2
    import torch
    from ultralytics import YOLO
    from voice import VoiceAssistant
    from priority import ObjectPriority

    if not torch.cuda.is_available():
        raise RuntimeError("NVIDIA GPU not available")
    print("Using GPU:", torch.cuda.get_device_name(0))
    print("Loading models...")
    general = YOLO(str(ROOT / "yolo11n.pt"))
    custom = YOLO(str(ROOT / "models" / "visionassist_custom.pt"))
    money = YOLO(str(ROOT / "models" / "currency.pt"))
    if set(money.names.values() if isinstance(money.names, dict) else money.names) != set(CURRENCY_NAMES):
        raise RuntimeError("Unexpected currency model class names")

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Could not open camera")

    voice = VoiceAssistant(cooldown=10)
    priority = ObjectPriority()
    priority.priority.update({
        "open manhole": 110, "staircase": 100, "pothole": 95,
        "pedestrian crossing": 85, "closed door": 75,
        "open door": 65, "elevator": 60,
    })
    reader = Reader()
    executor = ThreadPoolExecutor(max_workers=1)
    task = None
    generation = 0
    mode, status = "Detection", "Ready"
    scan_state = "idle"
    candidate = None
    candidate_since = 0.0
    frames = 0
    scan_start = 0.0
    verification_amount = None
    invalidated = False

    listener = CommandListener()
    listener.start()
    print("VisionAssist ready. D: detect | R: read | C: verify note | Q: quit")
    try:
        while True:
            start = time.perf_counter()
            ret, raw_frame = cap.read()
            if not ret:
                print("Camera frame unavailable")
                break
            now = time.monotonic()

            if mode == "Detection":
                frame = cv2.flip(raw_frame, 1)
                objects = detect(general, frame, (0, 255, 0))
                objects += detect(custom, frame, (255, 165, 0))
                draw(frame, objects)
                detected = [(o["name"], o["position"], o["confidence"]) for o in objects]
                priority.last_announced.update(voice.get_announced())
                for name, position, score in priority.process(detected):
                    if voice.announce(name, position):
                        break
                h, w = frame.shape[:2]
                for x in (w//3, 2*w//3):
                    cv2.line(frame, (x, 0), (x, h), (255, 255, 255), 1)
                status = "Detecting objects"

            elif mode == "Reading":
                frame = raw_frame.copy()

            else:
                frame = raw_frame.copy()
                notes = detect(money, raw_frame, (0, 215, 255), conf=0.35)
                draw(frame, notes, show_label=False)
                current = currency_candidate(notes)

                if scan_state == "seeking":
                    if current is None:
                        candidate, frames = None, 0
                        status = "Hold one banknote clearly"
                    else:
                        if candidate != current:
                            candidate, frames, candidate_since = current, 1, now
                        else:
                            frames += 1
                        status = "Checking stable denomination..."
                        if frames >= STABLE_FRAMES and now-candidate_since >= STABLE_SECONDS and task is None:
                            crop = crop_note(raw_frame, notes[0]["box"])
                            verification_amount = current
                            invalidated = False
                            scan_state = "verifying"
                            status = "Verifying printed amount with OCR..."
                            print("YOLO candidate:", current, flush=True)
                            task = {
                                "future": executor.submit(reader.verify, crop),
                                "generation": generation, "mode": "Currency",
                                "amount": current,
                            }
                    if scan_state == "seeking" and now-scan_start >= SCAN_TIMEOUT:
                        scan_state = "done"
                        status = "Not confident - press C to retry"
                        voice.say_text("Unable to confidently identify the banknote")

                elif scan_state == "verifying":
                    # If the detection changes while OCR runs, reject that scan.
                    if current != verification_amount:
                        invalidated = True

            # Resolve background OCR after processing the current frame.
            if task is not None and task["future"].done():
                same_scan = task["generation"] == generation and task["mode"] == mode
                try:
                    result = task["future"].result()
                    if same_scan and mode == "Reading":
                        print("Detected text:", result, flush=True)
                        if result:
                            words = result.split()
                            spoken = " ".join(words[:60])
                            if len(words) > 60:
                                spoken += ". Text continues."
                            voice.say_text(spoken)
                            status = "Text recognized"
                        else:
                            voice.say_text("No readable text detected")
                            status = "No readable text"
                    elif same_scan and mode == "Currency":
                        scan_state = "done"
                        amount = task["amount"]
                        if not invalidated and result == {amount}:
                            status = f"Likely {amount} rupee note - C to rescan"
                            voice.say_text(f"Likely {amount} rupee note")
                        else:
                            status = "Uncertain - press C to retry"
                            voice.say_text("Unable to confidently identify the banknote")
                except Exception as exc:
                    print("OCR error:", exc, flush=True)
                    if same_scan:
                        status = "OCR error - retry"
                        scan_state = "done"
                        voice.say_text("Unable to complete verification")
                task = None

            fps = 1/max(time.perf_counter()-start, 0.001)
            cv2.putText(frame, f"VisionAssist | {mode} Mode", (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(frame, f"FPS: {fps:.1f} | {status}", (15, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.putText(frame, "D: Detect | R: Read | C: Verify note | Q: Quit",
                        (15, frame.shape[0]-20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 2)
            cv2.imshow("VisionAssist AI", frame)
            key = cv2.waitKey(1) & 0xFF
            spoken_key = listener.poll()
            if key == 255 and spoken_key is not None:
                key = spoken_key

            if key == ord("q"):
                break
            if key in (ord("d"), ord("r"), ord("c")):
                generation += 1
                voice.clear_pending()
                if key == ord("d"):
                    mode, status = "Detection", "Ready"
                elif key == ord("r"):
                    mode = "Reading"
                    if task is None:
                        task = {
                            "future": executor.submit(reader.text, raw_frame.copy()),
                            "generation": generation, "mode": mode,
                        }
                        status = "Scanning text..."
                    else:
                        status = "Previous scan running - press R again"
                else:
                    mode, status = "Currency", "Hold one banknote clearly"
                    scan_state = "seeking"
                    scan_start = time.monotonic()
                    candidate, frames, candidate_since = None, 0, 0.0
                    verification_amount, invalidated = None, False

    finally:
        listener.close()
        cap.release()
        cv2.destroyAllWindows()
        voice.close()
        executor.shutdown(wait=True, cancel_futures=True)


if __name__ == "__main__":
    main()
