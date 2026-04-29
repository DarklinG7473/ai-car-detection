import cv2
import os
from ultralytics import YOLO

model = YOLO("last.pt")

# Open the video file
video_path = "C:/Users/Асылжан/OneDrive - Autonomous Educational Organization Nazarbayev Intellectual Schools/Рабочий стол/YOLOv8/video_testing/highway.mp4"
cap = cv2.VideoCapture(video_path)

# Get video properties
frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

# Define the codec and create a VideoWriter object
output_path = "result4.mp4"
fourcc = cv2.VideoWriter_fourcc(*"mp4v")  # Codec for MP4 files
out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))

# Loop through the video frames
while cap.isOpened():
    # Read a frame from the video
    success, frame = cap.read()

    if success:
        # Run YOLO inference on the frame
        results = model(frame)

        # Visualize the results on the frame
        annotated_frame = results[0].plot()

        # Write the annotated frame to the output video
        out.write(annotated_frame)

        # Display the annotated frame (optional)
        cv2.imshow("YOLO Inference", annotated_frame)

        # Break the loop if 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    else:
        # Break the loop if the end of the video is reached
        break

# Release resources
cap.release()
out.release()
cv2.destroyAllWindows()
