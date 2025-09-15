import cv2
import numpy as np

# Load the accessory image (T-shirt)
tshirt_img = cv2.imread("tshirt2.png", cv2.IMREAD_UNCHANGED)

# Check if the image is loaded correctly
if tshirt_img is None:
    print("Error: T-shirt image not found or failed to load.")
    exit()

# Load Haar cascades for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')


def overlay_tshirt(body_region, tshirt_img):
    if tshirt_img is None:
        return body_region

    # Extract RGB and Alpha channel from the T-shirt image
    if len(tshirt_img.shape) == 3 and tshirt_img.shape[2] == 4:
        tshirt_rgb = tshirt_img[:, :, :3]
        tshirt_alpha = tshirt_img[:, :, 3] / 255.0
    else:
        print("Error: Unsupported T-shirt image format.")
        return body_region

    # Resize T-shirt to fit the body region
    tshirt_h, tshirt_w = tshirt_img.shape[:2]
    body_h, body_w = body_region.shape[:2]
    resize_scale = min(body_w / tshirt_w, body_h / tshirt_h)
    new_w = int(tshirt_w * resize_scale)
    new_h = int(tshirt_h * resize_scale)
    resized_tshirt = cv2.resize(tshirt_rgb, (new_w, new_h))
    resized_tshirt_alpha = cv2.resize(tshirt_alpha, (new_w, new_h))

    # Position the T-shirt on the body region (adjust the offset as needed)
    x_offset = (body_w - new_w) // 2
    y_offset = 0  # Adjust this offset based on how you want to place the T-shirt

    # Overlay the T-shirt onto the body region
    for c in range(3):
        body_region[y_offset:y_offset + new_h, x_offset:x_offset + new_w, c] = (
            body_region[y_offset:y_offset + new_h, x_offset:x_offset + new_w, c] * (1 - resized_tshirt_alpha) +
            resized_tshirt[:, :, c] * resized_tshirt_alpha
        )

    return body_region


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
        # Estimate the torso region based on face detection
        torso_y = y + h  # Below the face
        torso_h = int(1.5 * h)  # Adjust based on expected torso height
        torso_x = x - int(0.25 * w)  # Slightly wider than face width
        torso_w = int(1.5 * w)  # Adjust based on expected torso width

        # Ensure torso region is within the frame
        torso_x = max(0, torso_x)
        torso_y = max(0, torso_y)
        torso_w = min(frame.shape[1] - torso_x, torso_w)
        torso_h = min(frame.shape[0] - torso_y, torso_h)

        # Extract torso region
        torso_region = frame[torso_y:torso_y + torso_h, torso_x:torso_x + torso_w]

        # Overlay the T-shirt on the torso region
        torso_region = overlay_tshirt(torso_region, tshirt_img)

        # Replace the torso region in the frame with the modified version
        frame[torso_y:torso_y + torso_h, torso_x:torso_x + torso_w] = torso_region

    # Display the result
    cv2.imshow("Webcam with T-shirt", frame)

    # Press 'q' to exit the loop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()