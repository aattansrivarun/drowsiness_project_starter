import cv2
import numpy as np

# Settings for the sample video
width, height = 640, 480
fps = 24
num_frames = 60
output_file = "driver_video.mp4"

# Define the codec and create VideoWriter object
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_file, fourcc, fps, (width, height))

for i in range(num_frames):
    # Create a simple frame with moving rectangle
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    top_left = (10 + i*5, 100)
    bottom_right = (110 + i*5, 200)
    color = (0, 255, 0)
    cv2.rectangle(frame, top_left, bottom_right, color, -1)
    cv2.putText(frame, f'Frame {i+1}', (50, 400), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)
    out.write(frame)

out.release()
print(f"Sample video '{output_file}' created with {num_frames} frames.")
