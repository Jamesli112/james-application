import cv2
import numpy as np
import os

# -----------------------------
# Load image
# -----------------------------
image_path = "Barnacles/img1.png"

img = cv2.imread(image_path)
if img is None:
    raise FileNotFoundError("Could not load image")

img_h, img_w = img.shape[:2]
img_area = img_h * img_w
max_box_area = (2.0 / 4.0) * img_area

base_name = os.path.splitext(os.path.basename(image_path))[0]

# -----------------------------
# Convert to HSV
# -----------------------------
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

# -----------------------------
# Detect GREEN BOX
# -----------------------------
green_lower = np.array([60, 15, 15])
green_upper = np.array([90, 200, 200])
green_mask = cv2.inRange(hsv, green_lower, green_upper)

kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
green_mask = cv2.dilate(green_mask, kernel, iterations=2)
green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

contours, _ = cv2.findContours(
    green_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

if not contours:
    raise ValueError("Green box not detected")

valid_boxes = [cnt for cnt in contours if cv2.contourArea(cnt) < max_box_area]

if not valid_boxes:
    raise ValueError("No valid green boxes detected")

valid_boxes = sorted(valid_boxes, key=cv2.contourArea, reverse=True)

# Using largest valid box
box = valid_boxes[0]

x, y, w, h = cv2.boundingRect(box)
cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 3)

# -----------------------------
# ROI
# -----------------------------
roi = img[y:y+h, x:x+w].copy()
roi_h, roi_w = roi.shape[:2]
roi_image_path = f"Barnacles/{base_name}_roi.png"
cv2.imwrite(roi_image_path, roi)
print(f"Saved ROI image to {roi_image_path}")

# -----------------------------
# Detect BARNACLES (WHITE)
# -----------------------------
hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)

lower_white = np.array([0, 0, 90])
upper_white = np.array([179, 60, 255])
white_mask = cv2.inRange(hsv_roi, lower_white, upper_white)

kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel, iterations=5)

barnacle_contours, _ = cv2.findContours(
    white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
)

# -----------------------------
# Write CNN labels (ROI SPACE)
# -----------------------------
label_path = f"Barnacles/{base_name}_roi.txt"
class_id = 0  # barnacle class

labels = []
barnacle_count = 0

for cnt in barnacle_contours:
    area = cv2.contourArea(cnt)
    if area < 100 or area > 3000:
        continue

    barnacle_count += 1
    bx, by, bw, bh = cv2.boundingRect(cnt)

    cv2.rectangle(roi, (bx, by), (bx + bw, by + bh), (0, 255, 0), 2)

    x_center = (bx + bw / 2) / roi_w
    y_center = (by + bh / 2) / roi_h
    w_norm = bw / roi_w
    h_norm = bh / roi_h

    labels.append(
        f"{class_id} "
        f"{x_center:.6f} "
        f"{y_center:.6f} "
        f"{w_norm:.6f} "
        f"{h_norm:.6f}"
    )

with open(label_path, "w") as f:
    f.write("\n".join(labels))

print(f"Saved {barnacle_count} barnacle labels to {label_path}")

# -----------------------------
# Display results
# -----------------------------
scale = min(1200 / roi_w, 800 / roi_h, 1.0)
roi_display = cv2.resize(roi, (int(roi_w * scale), int(roi_h * scale)))

scale = min(1200 / img_w, 800 / img_h, 1.0)
display = cv2.resize(img, (int(img_w * scale), int(img_h * scale)))

cv2.imshow("Detected Green Box", display)
cv2.imshow("Barnacle ROI", roi_display)

cv2.waitKey(0)
cv2.destroyAllWindows()