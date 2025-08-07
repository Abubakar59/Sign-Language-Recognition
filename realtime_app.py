
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import json

# 🧠 Load trained model
model = load_model("sign_model.h5")

# 🔠 Load label map
with open("label_map.json", "r") as f:
    label_map = json.load(f)

# Flip the map to get index → letter
label_map = {int(k): v for k, v in label_map.items()}

# 🎥 Start webcam
cap = cv2.VideoCapture(0)

print("Press 'q' to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Draw green square
    cv2.rectangle(frame, (100, 100), (300, 300), (0, 255, 0), 2)
    roi = frame[100:300, 100:300]
    img = cv2.resize(roi, (64, 64))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    # 🧠 Predict
    prediction = model.predict(img)
    index = np.argmax(prediction)
    letter = label_map.get(index, '?')

    # 📝 Show prediction
    cv2.putText(frame, f"Prediction: {letter}", (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    cv2.imshow("Sign Language Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
