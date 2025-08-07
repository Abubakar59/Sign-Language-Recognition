import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.optimizers import Adam

# 📁 Step 1: Load the images
data_dir = "SignLanguageDataset"
labels = []
images = []

label_map = {}  # A = 0, B = 1, ...
for i, letter in enumerate(sorted(os.listdir(data_dir))):
    label_map[i] = letter
    folder = os.path.join(data_dir, letter)
    for img_name in os.listdir(folder):
        img_path = os.path.join(folder, img_name)
        img = cv2.imread(img_path)
        img = cv2.resize(img, (64, 64))  # Resize to 64x64
        images.append(img)
        labels.append(i)

X = np.array(images) / 255.0  # normalize
y = to_categorical(np.array(labels))  # one-hot encode

# 🧪 Step 2: Split into training and test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# 🧠 Step 3: Define CNN model
model = Sequential([
    Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 3)),
    MaxPooling2D(2, 2),
    Conv2D(64, (3, 3), activation='relu'),
    MaxPooling2D(2, 2),
    Flatten(),
    Dense(128, activation='relu'),
    Dense(len(label_map), activation='softmax')
])

# ⚙️ Step 4: Compile and train
model.compile(optimizer=Adam(), loss='categorical_crossentropy', metrics=['accuracy'])
model.fit(X_train, y_train, epochs=10, validation_data=(X_test, y_test))

# 💾 Step 5: Save the model
model.save("sign_model.h5")

# ✅ Save label map
import json
with open("label_map.json", "w") as f:
    json.dump(label_map, f)

print("✅ Model and label_map.json saved!")
