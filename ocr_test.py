import cv2
from rapidocr import RapidOCR
import win32com.client

# Initialize OCR model
print("Loading OCR model...")
ocr = RapidOCR()

# Initialize Windows voice engine
speaker = win32com.client.Dispatch("SAPI.SpVoice")
speaker.Rate = 1
speaker.Volume = 100

# Open camera
cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    cap.release()
    raise RuntimeError("Could not open camera")

print("VisionAssist OCR is ready!")
print("Press R to read text")
print("Press Q to exit")

try:
    while True:

        ret, frame = cap.read()

        if not ret:
            break

        preview = frame.copy()

        cv2.putText(
            preview,
            "Press R to Read | Q to Exit",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

        cv2.imshow("VisionAssist - Text Reader", preview)

        key = cv2.waitKey(1) & 0xFF

        # Read text
        if key == ord("r"):

            print("\nScanning text...")

            result = ocr(frame)

            recognized_text = []

            if result.txts is not None:
                for text, score in zip(
                    result.txts, result.scores
                ):
                    if score >= 0.5:
                        recognized_text.append(text)

            if recognized_text:

                full_text = " ".join(recognized_text)

                print("\nDetected text:")
                print(full_text)

                speaker.Speak(full_text)

            else:

                print("No readable text detected.")

                speaker.Speak(
                    "No readable text detected. "
                    "Please try again."
                )

        elif key == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()