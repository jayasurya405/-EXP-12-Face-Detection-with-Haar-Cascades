# EXP-12 -PROJECT: Face Detection with Haar Cascades

## Name: JAYA SURYA R

## Reg No: 212225230114

## Aim

To implement image segmentation using Region of Interest, handwriting detection using edge detection and contours, and object detection using MobileNet-SSD using OpenCV and Python.

## Software Required

- Anaconda - Python 3.7
- OpenCV
- NumPy
- Matplotlib

## Algorithm

### I) Image Segmentation using Region of Interest

Step 1 Import the required libraries.

Step 2 Read the input image and convert it from BGR to RGB.

Step 3 Display the original image.

Step 4 Define the Region of Interest using the specified coordinates.

Step 5 Create a blank mask of the same size as the original image and place the ROI on the mask.

Step 6 Perform bitwise conjunction using `cv2.bitwise_and()`.

Step 7 Convert the segmented ROI to RGB and display the result.

### II) Handwriting Detection in an Image

Step 1 Import the required libraries and read the input image.

Step 2 Convert the image to grayscale.

Step 3 Apply Gaussian blur using a 5 × 5 kernel to reduce noise.

Step 4 Apply the Canny edge detector with thresholds 50 and 150.

Step 5 Display the Canny edge detection result.

Step 6 Find contours in the edged image using `cv2.findContours()`.

Step 7 Filter contours based on area greater than 50.

Step 8 Draw bounding boxes around the detected contours.

Step 9 Display the handwriting detection result.

### III) Object Detection with Labels using MobileNet-SSD

Step 1 Import the required libraries.

Step 2 Set the MobileNet-SSD configuration file and weights file.

Step 3 Load the pretrained MobileNet-SSD model using `cv2.dnn.readNetFromCaffe()`.

Step 4 Create the class label dictionary.

Step 5 Read the input image and obtain its height and width.

Step 6 Convert the image to RGB and create a blob using `cv2.dnn.blobFromImage()`.

Step 7 Set the model input and perform forward propagation.

Step 8 Check the confidence of each detection. Select detections with confidence greater than 0.5.

Step 9 Obtain the class index, label, and bounding box coordinates. Draw rectangles and labels on the detected objects.

Step 10 Display the final object detection result.

## Program

```python id="5xqv3m"
import cv2
import numpy as np
import matplotlib.pyplot as plt


# I) Image Segmentation using Region of Interest

# Step 1: Read the image
image = cv2.imread('me.jpeg')
image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# Step 2: Display the original image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('on')
plt.show()

# Step 3: Define the Region of Interest
roi = image[100:420, 200:550]

# Create a blank mask
mask = np.zeros_like(image)

# Place the ROI on the mask
mask[100:420, 200:550] = roi

# Step 4: Perform bitwise conjunction
segmented_roi = cv2.bitwise_and(image, mask)

# Step 5: Display the segmented ROI
segmented_roi_rgb = cv2.cvtColor(
    segmented_roi,
    cv2.COLOR_BGR2RGB
)

plt.imshow(segmented_roi_rgb)
plt.title("Segmented ROI")
plt.axis('off')
plt.show()


# II) Handwriting Detection in an Image

# Step 1: Read the image
image = cv2.imread('note.jpg')
image_rgb = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

# Display original image
plt.imshow(image_rgb)
plt.title("Original Image")
plt.axis('off')

# Step 2: Convert to grayscale
gray_image = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY
)

# Step 3: Apply Gaussian blur
blurred_image = cv2.GaussianBlur(
    gray_image,
    (5, 5),
    0
)

# Step 4: Apply Canny edge detector
edges = cv2.Canny(
    blurred_image,
    50,
    150
)

# Display Canny Edge Detection
plt.imshow(edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis('off')

# Step 5: Find contours
contours, _ = cv2.findContours(
    edges,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

# Step 6: Filter contours and draw bounding boxes
result_image = image.copy()

for contour in contours:
    if cv2.contourArea(contour) > 50:

        x, y, w, h = cv2.boundingRect(contour)

        cv2.rectangle(
            result_image,
            (x, y),
            (x + w, y + h),
            (0, 255, 0),
            2
        )

# Display handwriting detection result
plt.imshow(
    cv2.cvtColor(
        result_image,
        cv2.COLOR_BGR2RGB
    )
)

plt.title("Handwriting Detection")
plt.axis('off')


# III) Object Detection with Labels
# using MobileNet-SSD

# Step 1: Set configuration and weights
config_file = 'deploy.prototxt'
weights = 'mobilenet_iter_73000.caffemodel'

# Step 2: Load pretrained MobileNet-SSD model
net = cv2.dnn.readNetFromCaffe(
    config_file,
    weights
)

# Step 3: Create class labels
class_labels = {
    0: 'background',
    1: 'aeroplane',
    2: 'bicycle',
    3: 'bird',
    4: 'boat',
    5: 'bottle',
    6: 'bus',
    7: 'car',
    8: 'cat',
    9: 'chair',
    10: 'cow',
    11: 'diningtable',
    12: 'dog',
    13: 'horse',
    14: 'motorbike',
    15: 'person',
    16: 'pottedplant',
    17: 'sheep',
    18: 'sofa',
    19: 'train',
    20: 'tvmonitor'
}

# Step 4: Read the image
image = cv2.imread('friends.jpeg')
(h, w) = image.shape[:2]

# Convert image to RGB
image_rgb = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

# Step 5: Create a blob for DNN processing
blob = cv2.dnn.blobFromImage(
    image,
    0.007843,
    (300, 300),
    127.5
)

# Step 6: Set the model input and perform detection
net.setInput(blob)
detections = net.forward()

# Step 7: Process detections
for i in range(detections.shape[2]):

    confidence = detections[0, 0, i, 2]

    if confidence > 0.5:

        index = int(
            detections[0, 0, i, 1]
        )

        label = class_labels[index]

        box = (
            detections[0, 0, i, 3:7]
            * np.array([w, h, w, h])
        )

        (startX, startY, endX, endY) = box.astype("int")

        # Step 8: Draw rectangles and labels
        cv2.rectangle(
            image_rgb,
            (startX, startY),
            (endX, endY),
            (0, 255, 0),
            2
        )

        cv2.putText(
            image_rgb,
            label,
            (startX, startY - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 0, 0),
            2
        )

# Step 9: Display the object detection result
plt.imshow(image_rgb)
plt.title("Object Detection with MobileNet-SSD")
plt.axis("off")
plt.show()
```

## Output

### I) Segmented ROI

The original image is displayed and the specified Region of Interest is extracted using the given coordinates and displayed as the segmented ROI.

**Input image**

<img width="388" height="415" alt="image" src="https://github.com/user-attachments/assets/278c619d-0ea2-4386-af88-2c9b970504a5" />

**output image**

<img width="326" height="412" alt="image" src="https://github.com/user-attachments/assets/c17a3a5f-8fef-481e-94d2-9ed799cb239a" />



### II) Handwriting Detection

The image is converted to grayscale and blurred. Canny edge detection is applied and contours with an area greater than 50 are detected. Bounding boxes are drawn around the detected regions.
**input image**

<img width="558" height="433" alt="image" src="https://github.com/user-attachments/assets/c3986d9c-24ef-43ac-bb08-8389b4596462" />

**Canny Edge detection**

<img width="603" height="445" alt="image" src="https://github.com/user-attachments/assets/e221d054-35ec-430d-a35a-3f476bb923ba" />

**Handwriting detection**

<img width="557" height="442" alt="image" src="https://github.com/user-attachments/assets/a41bf506-01d7-4dc7-b4e3-70a391a20d44" />



### III) Object Detection with MobileNet-SSD

The MobileNet-SSD model detects objects with a confidence greater than 0.5. The detected objects are displayed with bounding boxes and their corresponding class labels.

**object detection**

<img width="530" height="416" alt="image" src="https://github.com/user-attachments/assets/725a6b2a-4f08-48df-9235-3bf05454fe11" />


## Result

Thus, image segmentation using Region of Interest, handwriting detection using Canny edge detection and contours, and object detection using MobileNet-SSD were implemented successfully using OpenCV and Python.
