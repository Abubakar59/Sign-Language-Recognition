import cv2
import os

letter = input("Enter the letter (A-Z): ").upper()
save_path = f"SignLanguageDataset/{letter}/"
os.makedirs(save_path, exist_ok=True)

cap = cv2.VideoCapture(0)
i = 0
while True:
    ret, frame = cap.read()
    cv2.rectangle(frame, (100,100), (300,300), (0,255,0), 2)
    roi = frame[100:300, 100:300]
    cv2.imshow("Collecting Data", frame)
    
    k = cv2.waitKey(1)
    if k == ord('s'):  # press 's' to save image
        img_path = os.path.join(save_path, f"{i}.jpg")
        cv2.imwrite(img_path, roi)
        i += 1
        print(f"Saved {img_path}")
    elif k == ord('q'):  # press 'q' to quit
        break

cap.release()
cv2.destroyAllWindows()

