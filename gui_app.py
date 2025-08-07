import cv2
import numpy as np
import tkinter as tk
from tkinter import Label, Button
from PIL import Image, ImageTk
from tensorflow.keras.models import load_model
import json

# Load model and label map
model = load_model("sign_model.h5")
with open("label_map.json", "r") as f:
    label_map = json.load(f)
label_map = {int(k): v for k, v in label_map.items()}

# Initialize camera
cap = cv2.VideoCapture(0)

# Create GUI window
window = tk.Tk()
window.title("Sign Language Recognition")
window.geometry("700x600")
window.configure(bg="white")

# Add video display area
video_label = Label(window)
video_label.pack()

# Prediction label
prediction_label = Label(window, text="Prediction: ", font=("Arial", 24), bg="white", fg="blue")
prediction_label.pack(pady=20)

# Function to update the frame
def update_frame():
    ret, frame = cap.read()
    if not ret:
        return

    # Draw box for ROI
    cv2.rectangle(frame, (100, 100), (300, 300), (0, 255, 0), 2)
    roi = frame[100:300, 100:300]
    img = cv2.resize(roi, (64, 64))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)

    # Predict
    prediction = model.predict(img)
    index = np.argmax(prediction)
    letter = label_map.get(index, '?')

    # Update label
    prediction_label.config(text=f"Prediction: {letter}")

    # Convert to ImageTk format
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_pil = Image.fromarray(frame_rgb)
    img_tk = ImageTk.PhotoImage(image=img_pil)
    video_label.imgtk = img_tk
    video_label.configure(image=img_tk)

    # Update again
    window.after(10, update_frame)

# Start button
def start_camera():
    update_frame()

start_button = Button(window, text="Start Recognition", command=start_camera, font=("Arial", 16), bg="green", fg="white")
start_button.pack(pady=10)

# Clean exit
def on_close():
    cap.release()
    window.destroy()

window.protocol("WM_DELETE_WINDOW", on_close)

# Start GUI
window.mainloop()

