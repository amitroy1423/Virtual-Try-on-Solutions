import cv2
import numpy as np

# Load the accessory image (sunglasses)
accessory_img = cv2.imread("sunglasses1.png", cv2.IMREAD_UNCHANGED)

# Check if the image is loaded correctly
if accessory_img is None:
    print("Error: Accessory image not found or failed to load.")
    exit()

# Load Haar cascades for face and eye detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')


def overlay_accessory(face_region, accessory_img):
    if accessory_img is None:
        return face_region

    # Check dimensions of the accessory image
    if len(accessory_img.shape) == 2:
        # Grayscale image, convert to RGB
        accessory_img = cv2.cvtColor(accessory_img, cv2.COLOR_GRAY2RGB)
    elif len(accessory_img.shape) == 3 and accessory_img.shape[2] == 4:
        # Image with alpha channel
        accessory_rgb = accessory_img[:, :, :3]
        accessory_alpha = accessory_img[:, :, 3] / 255.0
    elif len(accessory_img.shape) == 3 and accessory_img.shape[2] == 3:
        # RGB image without alpha channel
        accessory_rgb = accessory_img
        accessory_alpha = np.ones((accessory_img.shape[0], accessory_img.shape[1]), dtype=float)
    else:
        print("Error: Unsupported accessory image format.")
        return face_region

    # Resize accessory to fit the eye region (adjust as needed)
    h, w = accessory_img.shape[:2]
    eye_h, eye_w = face_region.shape[:2]
    resize_scale = min(eye_w / w, eye_h / h)
    new_w = int(w * resize_scale)
    new_h = int(h * resize_scale)
    resized_accessory = cv2.resize(accessory_img, (new_w, new_h))

    # Position for the accessory (centered over the eyes)
    x_offset = (eye_w - new_w) // 2
    y_offset = (eye_h - new_h) // 2

    # Ensure accessory fits within face region
    if x_offset < 0 or y_offset < 0 or x_offset + new_w > eye_w or y_offset + new_h > eye_h:
        print("Warning: Accessory is out of eye bounds.")
        return face_region

    # Overlay accessory on the face region
    if accessory_alpha is not None:
        accessory_alpha_resized = cv2.resize(accessory_alpha, (new_w, new_h))
        for c in range(3):
            face_region[y_offset:y_offset + new_h, x_offset:x_offset + new_w, c] = (
                    face_region[y_offset:y_offset + new_h, x_offset:x_offset + new_w, c] * (
                        1 - accessory_alpha_resized) +
                    resized_accessory[:, :, c] * accessory_alpha_resized
            )
    else:
        # Accessory without alpha channel
        accessory_gray = cv2.cvtColor(resized_accessory, cv2.COLOR_BGR2GRAY)
        _, accessory_mask = cv2.threshold(accessory_gray, 1, 255, cv2.THRESH_BINARY)
        accessory_mask_inv = cv2.bitwise_not(accessory_mask)

        roi = face_region[y_offset:y_offset + new_h, x_offset:x_offset + new_w]
        roi_bg = cv2.bitwise_and(roi, roi, mask=accessory_mask_inv)
        accessory_fg = cv2.bitwise_and(resized_accessory, resized_accessory, mask=accessory_mask)
        dst = cv2.add(roi_bg, accessory_fg)
        face_region[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = dst

    return face_region


# Initialize webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to capture image.")
        break

    # Convert the frame to grayscale for face and eye detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    for (x, y, w, h) in faces:
        # Extract face region
        face_region = frame[y:y + h, x:x + w]
        face_gray = gray[y:y + h, x:x + w]

        # Detect eyes within the face region
        eyes = eye_cascade.detectMultiScale(face_gray, scaleFactor=1.1, minNeighbors=10, minSize=(15, 15))

        if len(eyes) >= 2:
            # Combine eye regions into a single region
            min_x = min(eyes[0][0], eyes[1][0])
            max_x = max(eyes[0][0] + eyes[0][2], eyes[1][0] + eyes[1][2])
            min_y = min(eyes[0][1], eyes[1][1])
            max_y = max(eyes[0][1] + eyes[0][3], eyes[1][1] + eyes[1][3])

            combined_eyes_width = max_x - min_x
            combined_eyes_height = max_y - min_y

            # Extract combined eye region
            combined_eyes_region = face_region[min_y:max_y, min_x:max_x]

            # Overlay sunglasses on the combined eye region
            combined_eyes_region = overlay_accessory(combined_eyes_region, accessory_img)

            # Replace the combined eye region in the face region with the modified version
            face_region[min_y:max_y, min_x:max_x] = combined_eyes_region

        # Replace the face region in the frame with the modified version
        frame[y:y + h, x:x + w] = face_region

    # Display the result
    cv2.imshow("Webcam with Sunglasses", frame)

    # Press 'q' to exit the loop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()