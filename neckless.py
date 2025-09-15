import cv2
import numpy as np

# Load the accessory image (necklace)
necklace_img = cv2.imread("necklesh1.png", cv2.IMREAD_UNCHANGED)

# Check if the image is loaded correctly
if necklace_img is None:
    print("Error: Necklace image not found or failed to load.")
    exit()

# Load Haar cascades for face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def overlay_necklace(face_region, necklace_img, face_x, face_y, face_w, face_h, frame):
    if necklace_img is None:
        return face_region

    # Check dimensions of the necklace image
    if len(necklace_img.shape) == 2:
        # Grayscale image, convert to RGB
        necklace_img = cv2.cvtColor(necklace_img, cv2.COLOR_GRAY2RGB)
    elif len(necklace_img.shape) == 3 and necklace_img.shape[2] == 4:
        # Image with alpha channel
        necklace_rgb = necklace_img[:, :, :3]
        necklace_alpha = necklace_img[:, :, 3] / 255.0
    elif len(necklace_img.shape) == 3 and necklace_img.shape[2] == 3:
        # RGB image without alpha channel
        necklace_rgb = necklace_img
        necklace_alpha = np.ones((necklace_img.shape[0], necklace_img.shape[1]), dtype=float)
    else:
        print("Error: Unsupported necklace image format.")
        return face_region

    # Resize necklace to fit the width of the face (adjust for the neck area)
    necklace_h, necklace_w = necklace_img.shape[:2]
    resize_scale = face_w / necklace_w  # Necklace width should fit the face width
    new_w = int(necklace_w * resize_scale)
    new_h = int(necklace_h * resize_scale)
    resized_necklace_rgb = cv2.resize(necklace_rgb, (new_w, new_h))
    resized_necklace_alpha = cv2.resize(necklace_alpha, (new_w, new_h))

    # Position the necklace lower on the neck/throat area
    x_offset = face_x + (face_w - new_w) // 2
    y_offset = face_y + face_h + int(new_h * 0.1)  # Lower the necklace by adding more offset

    # Ensure the necklace stays within the image bounds
    if y_offset + new_h > frame.shape[0]:
        new_h = frame.shape[0] - y_offset  # Trim the necklace height if it goes off the bottom of the frame
    if x_offset + new_w > frame.shape[1]:
        new_w = frame.shape[1] - x_offset  # Trim the necklace width if it goes off the sides of the frame

    # Apply the necklace only to the valid region within the frame
    for c in range(3):
        frame[y_offset:y_offset + new_h, x_offset:x_offset + new_w, c] = (
            frame[y_offset:y_offset + new_h, x_offset:x_offset + new_w, c] * (1 - resized_necklace_alpha[:new_h, :new_w]) +
            resized_necklace_rgb[:new_h, :new_w, c] * resized_necklace_alpha[:new_h, :new_w]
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
        # Overlay the necklace on the neck (below the face)
        frame = overlay_necklace(frame[y:y + h, x:x + w], necklace_img, x, y, w, h, frame)

    # Display the result
    cv2.imshow("Webcam with Necklace", frame)

    # Press 'q' to exit the loop
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release the webcam and close all OpenCV windows
cap.release()
cv2.destroyAllWindows()