"""VisionAssist Desktop: live object detection, OCR, currency verification and voice commands."""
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




class Session:
    """Own the models, camera and voice resources on a background thread."""

    def __init__(self, microphone=True):
        self.microphone = microphone
        self.commands = queue.Queue(maxsize=8)
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.state = {
            "mode": "Detection", "status": "Loading models...",
            "results": "", "fps": 0.0, "gpu": "Checking GPU",
            "ready": False, "finished": False, "error": "",
        }
        self.frame = None
        self.frame_id = 0
        self.thread = threading.Thread(target=self.run, daemon=True)

    def update(self, **kwargs):
        with self.lock:
            self.state.update(kwargs)

    def publish(self, image, **kwargs):
        with self.lock:
            self.frame = image
            self.frame_id += 1
            self.state.update(kwargs)

    def snapshot(self):
        with self.lock:
            return self.state.copy(), self.frame, self.frame_id

    def start(self):
        self.thread.start()

    def command(self, key):
        if self.stop_event.is_set():
            return
        try:
            self.commands.put_nowait(key)
        except queue.Full:
            pass

    def take_command(self, listener):
        try:
            latest = self.commands.get_nowait()
            while True:
                try:
                    latest = self.commands.get_nowait()
                except queue.Empty:
                    break
            # Discard a simultaneous voice command when user clicks a control.
            if listener:
                listener.poll()
            return latest
        except queue.Empty:
            spoken = listener.poll() if listener else None
            return chr(spoken) if spoken is not None else None

    def stop(self):
        self.stop_event.set()
        self.update(status="Stopping camera and audio...")

    def run(self):
        cap = voice = listener = executor = None
        try:
            import cv2
            import torch
            from ultralytics import YOLO
            from voice import VoiceAssistant
            from priority import ObjectPriority

            if not torch.cuda.is_available():
                raise RuntimeError("NVIDIA GPU is not available in this environment.")
            self.update(gpu=torch.cuda.get_device_name(0))
            for model_path in (ROOT / "yolo11n.pt",
                               ROOT / "models" / "visionassist_custom.pt",
                               ROOT / "models" / "currency.pt"):
                if not model_path.is_file():
                    raise FileNotFoundError(model_path)
            general = YOLO(str(ROOT / "yolo11n.pt"))
            self.update(status="Loading custom object model...")
            custom = YOLO(str(ROOT / "models" / "visionassist_custom.pt"))
            self.update(status="Loading currency model...")
            money = YOLO(str(ROOT / "models" / "currency.pt"))
            names = money.names.values() if isinstance(money.names, dict) else money.names
            if set(names) != set(CURRENCY_NAMES):
                raise RuntimeError("Unexpected currency model classes.")
            if self.stop_event.is_set():
                return

            self.update(status="Opening camera...")
            cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            if not cap.isOpened():
                raise RuntimeError("Camera unavailable. Close other camera applications and retry.")

            voice = VoiceAssistant(cooldown=10)
            priority = ObjectPriority()
            priority.priority.update({
                "open manhole": 110, "staircase": 100, "pothole": 95,
                "pedestrian crossing": 85, "closed door": 75,
                "open door": 65, "elevator": 60,
            })
            reader = Reader()
            executor = ThreadPoolExecutor(max_workers=1)
            if self.microphone:
                listener = CommandListener()
                listener.start()

            task = None
            generation = 0
            mode, status, results = "Detection", "Detecting objects", ""
            scan_state = "idle"
            scan_start = 0.0
            candidate, candidate_since, frames = None, 0.0, 0
            verification_amount, invalidated = None, False
            previous_frame_time = time.perf_counter()
            fps = 0.0
            last_list_update = 0.0
            self.update(ready=True, status=status)

            while not self.stop_event.is_set():
                ret, raw = cap.read()
                if not ret:
                    raise RuntimeError("Camera stopped delivering images.")
                now = time.monotonic()

                # Keyboard, GUI and offline voice input share the same commands.
                key = self.take_command(listener)
                if key in ("d", "r", "c"):
                    generation += 1
                    voice.clear_pending()
                    results = ""
                    if key == "d":
                        mode, status = "Detection", "Detecting objects"
                    elif key == "r":
                        mode = "Reading"
                        if task is None:
                            status = "Scanning text..."
                            task = {"future": executor.submit(reader.text, raw.copy()),
                                    "generation": generation, "mode": mode}
                        else:
                            status = "Previous scan running. Select Read again."
                    else:
                        mode, status = "Currency", "Hold one banknote clearly"
                        scan_state, scan_start = "seeking", now
                        candidate, candidate_since, frames = None, 0.0, 0
                        verification_amount, invalidated = None, False

                if mode == "Detection":
                    frame = cv2.flip(raw, 1)
                    objects = detect(general, frame, (0, 255, 0))
                    objects += detect(custom, frame, (255, 165, 0))
                    draw(frame, objects)
                    detected = [(o["name"], o["position"], o["confidence"]) for o in objects]
                    priority.last_announced.update(voice.get_announced())
                    for name, pos, score in priority.process(detected):
                        if voice.announce(name, pos):
                            break
                    h, w = frame.shape[:2]
                    for x in (w//3, 2*w//3):
                        cv2.line(frame, (x, 0), (x, h), (255, 255, 255), 1)
                    status = f"{len(objects)} detection(s) in camera view"
                    if now-last_list_update >= 0.45:
                        ordered = sorted(objects, key=lambda o: o["confidence"], reverse=True)
                        results = "\n".join(
                            f'{o["name"].title()} | {o["position"]} | {o["confidence"]:.0%}'
                            for o in ordered
                        ) or "No objects detected."
                        last_list_update = now

                elif mode == "Reading":
                    frame = raw.copy()

                else:
                    frame = raw.copy()
                    notes = detect(money, raw, (0, 215, 255), conf=0.35)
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
                            status = "Confirming stable denomination..."
                            if (frames >= STABLE_FRAMES and now-candidate_since >= STABLE_SECONDS
                                    and task is None):
                                crop = crop_note(raw, notes[0]["box"])
                                verification_amount, invalidated = current, False
                                scan_state, status = "verifying", "Checking printed amount with OCR..."
                                task = {"future": executor.submit(reader.verify, crop),
                                        "generation": generation, "mode": mode,
                                        "amount": current}
                        if scan_state == "seeking" and now-scan_start >= SCAN_TIMEOUT:
                            scan_state = "done"
                            status = "Not confident - select Currency to retry"
                            results = "Unable to confidently identify the banknote."
                            voice.say_text(results)
                    elif scan_state == "verifying" and current != verification_amount:
                        invalidated = True

                if task is not None and task["future"].done():
                    same_scan = task["generation"] == generation and task["mode"] == mode
                    try:
                        value = task["future"].result()
                        if same_scan and mode == "Reading":
                            if value:
                                results, status = value, "Text recognized"
                                words = value.split()
                                spoken = " ".join(words[:60])
                                if len(words) > 60:
                                    spoken += ". Text continues."
                                voice.say_text(spoken)
                            else:
                                results = "No readable text detected."
                                status = "Select Read to scan again"
                                voice.say_text(results)
                        elif same_scan and mode == "Currency":
                            scan_state = "done"
                            amount = task["amount"]
                            if not invalidated and value == {amount}:
                                results = f"Likely {amount} rupee note.\nYOLO and printed amount agree."
                                status = "Scan complete - select Currency to rescan"
                                voice.say_text(f"Likely {amount} rupee note")
                            else:
                                results = "Unable to confidently identify the banknote."
                                status = "Uncertain - select Currency to retry"
                                voice.say_text(results)
                    except Exception as exc:
                        if same_scan:
                            results = str(exc)
                            status, scan_state = "OCR failed - retry", "done"
                            voice.say_text("Unable to complete verification")
                    task = None

                tick = time.perf_counter()
                instantaneous = 1/max(tick-previous_frame_time, 0.001)
                fps = instantaneous if fps == 0 else fps*0.90 + instantaneous*0.10
                previous_frame_time = tick
                # One latest RGB frame only; no GUI-event backlog.
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.publish(rgb, mode=mode, status=status, results=results,
                             fps=fps, ready=True)

        except Exception as exc:
            print("VisionAssist error:", exc, flush=True)
            self.update(error=str(exc), status="Session unavailable", ready=False)
        finally:
            # Release the camera before waiting for any pending OCR task.
            if cap is not None:
                cap.release()
            if listener is not None:
                listener.close()
            if voice is not None:
                voice.close()
            if executor is not None:
                executor.shutdown(wait=True, cancel_futures=True)
            self.update(ready=False, finished=True, fps=0.0)
            if not self.state["error"]:
                self.update(status="Camera stopped")


def main():
    import tkinter as tk
    from PIL import Image, ImageTk

    BG = "#0b1220"
    PANEL = "#152133"
    INSET = "#0a101b"
    TEXT = "#eef4fc"
    MUTED = "#a9b8cc"
    ACCENT = "#64e0d4"
    OUTLINE = "#546981"

    root = tk.Tk()
    root.title("VisionAssist | Accessibility Assistant")
    root.geometry("1180x760")
    root.minsize(880, 600)
    root.configure(bg=BG)
    root.option_add("*Font", ("Segoe UI", 11))

    session = None
    photo = None
    rendered_id = -1
    rendered_size = (0, 0)
    displayed_result = None
    closing = False

    def lbl(parent, text="", size=11, color=TEXT, bold=False, bg=PANEL, **kw):
        return tk.Label(parent, text=text, fg=color, bg=bg,
                        font=("Segoe UI", size, "bold" if bold else "normal"), **kw)

    def button(parent, text, command):
        return tk.Button(parent, text=text, command=command, bg="#223449",
                         fg=TEXT, activebackground="#34536b", activeforeground=TEXT,
                         disabledforeground="#9aabba", relief="flat", padx=16, pady=12,
                         font=("Segoe UI", 11, "bold"), takefocus=True,
                         highlightthickness=2, highlightbackground=OUTLINE,
                         highlightcolor=ACCENT, cursor="hand2")

    header = tk.Frame(root, bg=BG)
    header.pack(fill="x", padx=24, pady=(18, 12))
    brand = tk.Frame(header, bg=BG)
    brand.pack(side="left")
    lbl(brand, "VisionAssist", 25, ACCENT, True, BG).pack(anchor="w")
    lbl(brand, "Live vision and reading assistant", 11, MUTED, False, BG).pack(anchor="w")
    gpu_label = lbl(header, "Camera inactive", 10, MUTED, False, BG)
    gpu_label.pack(side="right")

    controls = tk.Frame(root, bg=PANEL, padx=14, pady=12)
    controls.pack(fill="x", padx=24, pady=(0, 12))
    microphone = tk.BooleanVar(value=True)

    def start_session():
        nonlocal session, rendered_id, displayed_result
        if session is not None and not session.snapshot()[0]["finished"]:
            return
        session = Session(microphone.get())
        rendered_id = -1
        displayed_result = None
        start_btn.configure(state="disabled")
        stop_btn.configure(state="normal")
        mic_box.configure(state="disabled")
        session.start()

    def stop_session():
        if session is not None:
            session.stop()
            stop_btn.configure(state="disabled")

    def select_mode(key):
        if session is not None and session.snapshot()[0]["ready"]:
            session.command(key)

    start_btn = button(controls, "Start camera", start_session)
    start_btn.configure(bg=ACCENT, fg=INSET, activebackground="#8af3e8", activeforeground=INSET)
    start_btn.pack(side="left", padx=(0, 8))
    stop_btn = button(controls, "Stop camera (Q)", stop_session)
    stop_btn.configure(state="disabled")
    stop_btn.pack(side="left", padx=(0, 10))
    mic_box = tk.Checkbutton(controls, text="Enable voice commands", variable=microphone,
                            bg=PANEL, fg=TEXT, selectcolor=INSET, activebackground=PANEL,
                            activeforeground=TEXT, highlightcolor=ACCENT, takefocus=True)
    mic_box.pack(side="right", padx=4)

    modes = tk.Frame(root, bg=BG)
    modes.pack(fill="x", padx=24, pady=(0, 12))
    mode_buttons = {}
    for column, (name, shortcut, key) in enumerate([
        ("Detection", "D", "d"), ("Read text", "R", "r"), ("Currency", "C", "c")
    ]):
        modes.columnconfigure(column, weight=1, uniform="mode")
        b = button(modes, f"{name}   [{shortcut}]", lambda k=key: select_mode(k))
        b.grid(row=0, column=column, sticky="ew", padx=(0, 8) if column < 2 else 0)
        b.configure(state="disabled")
        mode_buttons[key] = b

    content = tk.Frame(root, bg=BG)
    content.pack(fill="both", expand=True, padx=24, pady=(0, 12))
    content.columnconfigure(0, weight=3, minsize=460)
    content.columnconfigure(1, weight=2, minsize=280)
    content.rowconfigure(0, weight=1)

    live = tk.Frame(content, bg=PANEL, padx=14, pady=14)
    live.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
    camera_header = tk.Frame(live, bg=PANEL)
    camera_header.pack(fill="x", pady=(0, 8))
    lbl(camera_header, "Live camera", 15, TEXT, True).pack(side="left")
    fps_label = lbl(camera_header, "Offline", 10, ACCENT, True)
    fps_label.pack(side="right")
    canvas = tk.Canvas(live, bg=INSET, highlightthickness=1,
                       highlightbackground=OUTLINE, takefocus=False)
    canvas.pack(fill="both", expand=True)
    image_item = canvas.create_image(0, 0, anchor="center")
    placeholder = canvas.create_text(0, 0, text="Select Start camera",
                                     fill=MUTED, font=("Segoe UI", 14, "bold"))

    details = tk.Frame(content, bg=PANEL, padx=14, pady=14)
    details.grid(row=0, column=1, sticky="nsew")
    mode_label = lbl(details, "Detection", 17, ACCENT, True)
    mode_label.pack(anchor="w")
    status_label = lbl(details, "Ready to start", 11, TEXT, wraplength=320,
                       justify="left", anchor="w")
    status_label.pack(fill="x", pady=(6, 14))
    result_label = lbl(details, "Current results", 12, TEXT, True)
    result_label.pack(anchor="w", pady=(0, 6))
    result_frame = tk.Frame(details, bg=INSET)
    result_frame.pack(fill="both", expand=True)
    scrollbar = tk.Scrollbar(result_frame, orient="vertical")
    output = tk.Text(result_frame, wrap="word", bg=INSET, fg=TEXT, relief="flat",
                     font=("Segoe UI", 12), padx=10, pady=10, state="disabled",
                     height=8, yscrollcommand=scrollbar.set, takefocus=True,
                     highlightthickness=1, highlightbackground=OUTLINE, highlightcolor=ACCENT)
    scrollbar.configure(command=output.yview)
    scrollbar.pack(side="right", fill="y")
    output.pack(side="left", fill="both", expand=True)

    voice_help = lbl(details,
        "Say: Vision detect objects\nVision read text\nVision identify currency",
        10, MUTED, wraplength=330, justify="left", anchor="w")
    voice_help.pack(fill="x", pady=(12, 0))

    footer = lbl(root,
        "Prototype only. Do not rely on it for navigation, hazard avoidance or banknote authenticity.",
        10, MUTED, False, BG, wraplength=900, justify="left")
    footer.pack(fill="x", padx=24, pady=(0, 12))

    def set_results(text):
        nonlocal displayed_result
        if text == displayed_result:
            return
        displayed_result = text
        output.configure(state="normal")
        output.delete("1.0", "end")
        output.insert("1.0", text or "No result yet.")
        output.configure(state="disabled")

    def poll():
        nonlocal photo, rendered_id, rendered_size
        if closing and (session is None or session.snapshot()[0]["finished"]):
            root.destroy()
            return
        w, h = max(1, canvas.winfo_width()), max(1, canvas.winfo_height())
        canvas.coords(placeholder, w/2, h/2)
        canvas.coords(image_item, w/2, h/2)
        if session is not None:
            state, frame, fid = session.snapshot()
            live_ready = state["ready"] and not session.stop_event.is_set() and not state["finished"]
            active_key = {"Detection": "d", "Reading": "r", "Currency": "c"}[state["mode"]]
            for k, b in mode_buttons.items():
                b.configure(state="normal" if live_ready else "disabled",
                            bg=ACCENT if live_ready and k == active_key else "#223449",
                            fg=INSET if live_ready and k == active_key else TEXT)
            mode_label.configure(text=state["mode"])
            status_label.configure(text=state["status"], wraplength=max(180, details.winfo_width()-32))
            gpu_label.configure(text=state["gpu"].replace("NVIDIA GeForce ", ""))
            fps_label.configure(text=f'{state["fps"]:.1f} FPS' if live_ready else "Offline")
            set_results(state["error"] or state["results"])
            if live_ready and frame is not None and (fid != rendered_id or (w,h) != rendered_size):
                image = Image.fromarray(frame)
                image.thumbnail((w, h), Image.Resampling.BILINEAR)
                photo = ImageTk.PhotoImage(image)
                canvas.itemconfigure(image_item, image=photo)
                canvas.itemconfigure(placeholder, state="hidden")
                rendered_id, rendered_size = fid, (w,h)
            elif not live_ready:
                canvas.itemconfigure(image_item, image="")
                photo = None
                canvas.itemconfigure(placeholder, state="normal", text=state["status"])
            if state["finished"]:
                start_btn.configure(state="normal")
                stop_btn.configure(state="disabled")
                mic_box.configure(state="normal")
        root.after(40, poll)

    def close_window():
        nonlocal closing
        closing = True
        if session is None or session.snapshot()[0]["finished"]:
            root.destroy()
        else:
            stop_session()
            start_btn.configure(state="disabled")
            for b in mode_buttons.values():
                b.configure(state="disabled")

    for key in ("d", "r", "c"):
        root.bind(f"<KeyPress-{key}>", lambda event, k=key: select_mode(k))
        root.bind(f"<KeyPress-{key.upper()}>", lambda event, k=key: select_mode(k))
    root.bind("<KeyPress-q>", lambda event: stop_session())
    root.bind("<KeyPress-Q>", lambda event: stop_session())
    root.protocol("WM_DELETE_WINDOW", close_window)
    start_btn.focus_set()
    poll()
    root.mainloop()


if __name__ == "__main__":
    main()
