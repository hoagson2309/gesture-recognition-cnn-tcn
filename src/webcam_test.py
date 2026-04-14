import cv2
import numpy as np
import tensorflow as tf
import json

IMG_SIZE = 64
SEQ_LEN = 16

model = tf.keras.models.load_model("gesture_model.h5")

with open("classes.json", "r") as f:
    classes = json.load(f)

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

buffer = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_resized = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
    frame_resized = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
    frame_resized = frame_resized / 255.0               # must do the SAME preprocessing

    buffer.append(frame_resized)

    if len(buffer) == SEQ_LEN:
        seq = np.array(buffer)[np.newaxis, ...]     # shape: (1, 16, 64, 64, 3)

        pred = model.predict(seq, verbose=0)

        label = classes[np.argmax(pred)]    # picks the index of the gesture with the highest probability
        confidence = np.max(pred)           # pick the max value itself

        cv2.putText(frame, f"{label} ({confidence:.2f})",       #Draws the predicted gesture and confidence on the webcam frame
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1, (0,255,0), 2)

        buffer.pop(0)               # Remove the oldest frame to keep the buffer at 16 frames

    cv2.imshow("Gesture Recognition", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()