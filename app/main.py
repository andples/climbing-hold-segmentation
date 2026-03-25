import cv2
import numpy as np

from ultralytics import YOLO

image_path ="./images/inputs/card.png"

# Download and load detection model
model = YOLO("./runs/detect/train/weights/best.pt")

# Run inference against sample image. You can save the output image by adding save=True to the function call
# For more inference arguments see here: https://docs.ultralytics.com/modes/predict/#inference-arguments
result = model(image_path)

# Use YOLO plot function to annotate the input image
for image in result:
    annotated_image = image.plot()

    cv2.imshow("result", annotated_image)
    cv2.waitKey(0)