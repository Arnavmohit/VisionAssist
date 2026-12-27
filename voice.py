import threading
import queue
import time
import pythoncom
import win32com.client


class VoiceAssistant:

    def __init__(self, cooldown=10):

        self.cooldown = cooldown
        self.last_spoken = {}
        self.pending = set()

        self.lock = threading.Lock()
        self.speech_queue = queue.Queue(maxsize=1)
        self.stop_event = threading.Event()

        self.thread = threading.Thread(
            target=self.speech_worker,
            daemon=True
        )

        self.thread.start()

    def speech_worker(self):

        pythoncom.CoInitialize()

        try:
            speaker = win32com.client.Dispatch("SAPI.SpVoice")

            speaker.Rate = 2
            speaker.Volume = 100

            print("Voice engine ready!")

            while not self.stop_event.is_set():

                try:
                    key, message, queued_time = (
                        self.speech_queue.get(timeout=0.1)
                    )

                except queue.Empty:
                    continue

                try:
                    # Skip outdated object announcements
                    if key is not None:
                        if time.monotonic() - queued_time > 1.5:
                            continue

                    print("Speaking:", message, flush=True)

                    speaker.Speak(message)

                    if key is not None:
                        with self.lock:
                            self.last_spoken[key] = time.monotonic()

                except Exception as error:
                    print("Speech error:", error)

                finally:
                    with self.lock:
                        self.pending.discard(key)

                    self.speech_queue.task_done()

        finally:
            pythoncom.CoUninitialize()

    def announce(self, object_name, position):

        key = (object_name, position)
        current_time = time.monotonic()

        with self.lock:

            if key in self.pending:
                return False

            last_time = self.last_spoken.get(
                key, float("-inf")
            )

            if current_time - last_time < self.cooldown:
                return False

            if position == "Center":
                message = f"{object_name} in the center"

            else:
                message = (
                    f"{object_name} on the {position.lower()}"
                )

            try:
                self.speech_queue.put_nowait(
                    (key, message, current_time)
                )

                self.pending.add(key)
                return True

            except queue.Full:
                return False

    def clear_pending(self):

        with self.lock:

            while True:

                try:
                    key, message, timestamp = (
                        self.speech_queue.get_nowait()
                    )

                    self.pending.discard(key)
                    self.speech_queue.task_done()

                except queue.Empty:
                    break

    def say_text(self, text):

        self.clear_pending()

        try:
            self.speech_queue.put_nowait(
                (None, text, time.monotonic())
            )

        except queue.Full:
            pass

    def get_announced(self):

        with self.lock:
            return self.last_spoken.copy()

    def close(self):

        self.clear_pending()
        self.stop_event.set()
        self.thread.join(timeout=5)