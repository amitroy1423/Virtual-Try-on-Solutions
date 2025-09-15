import cv2
import numpy as np

# Load the accessory image (cap)
cap_img = cv2.imread("cap1.png", cv2.IMREAD_UNCHANGED)

# Check if the image is loaded correctly
if cap_img is None:
    print("Error: Cap image not found or failed to load.")
    exit()

# Load Haar cascades for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def overlay_cap(face_region, cap_img, face_x, face_y, face_w, face_h, frame):
    if cap_img is None:
        return face_region

    # Check dimensions of the cap image
    if len(cap_img.shape) == 2:
        # Grayscale image, convert to RGB
        cap_img = cv2.cvtColor(cap_img, cv2.COLOR_GRAY2RGB)
    elif len(cap_img.shape) == 3 and cap_img.shape[2] == 4:
        # Image with alpha channel
        cap_rgb = cap_img[:, :, :3]
        cap_alpha = cap_img[:, :, 3] / 255.0
    elif len(cap_img.shape) == 3 and cap_img.shape[2] == 3:
        # RGB image without alpha channel
        cap_rgb = cap_img
        cap_alpha = np.ones((cap_img.shape[0], cap_img.shape[1]), dtype=float)
    else:
        print("Error: Unsupported cap image format.")
        return face_region

    # Resize cap to fit the head width (adjust for the width of the face)
    cap_h, cap_w = cap_img.shape[:2]
    resize_scale = face_w / cap_w  # Cap width should fit the face width
    new_w = int(cap_w * resize_scale)
    new_h = int(cap_h * resize_scale)
    resized_cap_rgb = cv2.resize(cap_rgb, (new_w, new_h))
    resized_cap_alpha = cv2.resize(cap_alpha, (new_w, new_h))

    # Position the cap above the face (on the head)
    x_offset = face_x + (face_w - new_w) // 2
    y_offset = face_y - new_h  # Move the cap to the head (above the face)

    # Ensure the cap stays within the image bounds
    if y_offset < 0:
        y_offset = 0  # Ensure the cap doesn't go off the frame

    # Overlay the cap on the head region
    for c in range(3):
        frame[y_offset:y_offset + new_h, x_offset:x_offset + new_w, c] = (
            frame[y_offset:y_offset + new_h, x_offset:x_offset + new_w, c] * (1 - resized_cap_alpha) +
            resized_cap_rgb[:, :, c] * resized_cap_alpha
        )

    return frame

# Initialize webcam
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Error: Failed to capture image.")
        break

    # Convert the frame to grayscale for face detection
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    for (x, y, w, h) in faces:
        # Overlay the cap on the head (above the face)
        frame = overlay_cap(frame[y:y + h, x:x + w], cap_img, x, y, w, h, frame)

    # Display the result
    cv2.imshow("Webcam with Cap", frame)

    # Press 'q' to exit the loop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()