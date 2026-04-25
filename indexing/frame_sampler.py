import cv2
import os

def sample_frames(video_path, output_dir, sample_rate=1):
    os.makedirs(output_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        raise Exception("Error opening video file")

    fps = cap.get(cv2.CAP_PROP_FPS)
    interval = int(fps * sample_rate)

    frame_id = 0
    saved = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % interval == 0:
            timestamp = frame_id / fps
            filename = f"{output_dir}/frame_{saved}.jpg"

            cv2.imwrite(filename, frame)

            yield filename, timestamp
            saved += 1

        frame_id += 1

    cap.release()