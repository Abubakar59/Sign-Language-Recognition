import cv2

print("OpenCV version:", cv2.__version__)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Failed to open webcam")
else:
    print("✅ Webcam ready!")

cap.release()
