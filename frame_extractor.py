import cv2
import os
import numpy as np
import pandas as pd

VIDEO_PATH = "database1.mp4"
OUTPUT_FOLDER = "database"
AI_WIDTH = 640
AI_HEIGHT = 480

BASE_MOTION_THRESHOLD = 0.002
SHARPNESS_THRESHOLD = 80
MIN_FRAME_GAP = 5


def preprocess_frame(frame):
    resized = cv2.resize(frame, (AI_WIDTH, AI_HEIGHT))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8,8))
    enhanced = clahe.apply(gray)

    return enhanced


def calculate_motion(prev_gray, current_gray):
    diff = cv2.absdiff(current_gray, prev_gray)
    _, thresh = cv2.threshold(diff, 15, 255, cv2.THRESH_BINARY)

    changed_pixels = np.count_nonzero(thresh)
    total_pixels = thresh.shape[0] * thresh.shape[1]

    return changed_pixels / total_pixels


def calculate_sharpness(frame):
    laplacian = cv2.Laplacian(frame, cv2.CV_64F)
    return laplacian.var()


def main():

    if not os.path.exists(OUTPUT_FOLDER):
        os.makedirs(OUTPUT_FOLDER)

    cap = cv2.VideoCapture(VIDEO_PATH)

    if not cap.isOpened():
        print("Error: Cannot open video file!")
        return

    prev_gray = None
    frame_count = 0
    saved_count = 0
    last_saved_frame = -100

    metadata = []

    print("\n===== STARTING FRAME EXTRACTION =====\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        processed = preprocess_frame(frame)
        current_gray = processed

        if prev_gray is None:
            prev_gray = current_gray
            frame_count += 1
            continue

        motion_ratio = calculate_motion(prev_gray, current_gray)
        sharpness = calculate_sharpness(current_gray)

        
        quality_score = (motion_ratio * 1000) + sharpness

        print(f"Frame: {frame_count} | Motion: {motion_ratio:.6f} | Sharpness: {sharpness:.2f}")

        if (motion_ratio > BASE_MOTION_THRESHOLD and
            sharpness > SHARPNESS_THRESHOLD and
            (frame_count - last_saved_frame) >= MIN_FRAME_GAP):

            filename = os.path.join(
                OUTPUT_FOLDER,
                f"frame_{saved_count}.jpg"
            )

            cv2.imwrite(filename, current_gray)

            metadata.append({
                "frame_id": saved_count,
                "frame_number": frame_count,
                "motion": motion_ratio,
                "sharpness": sharpness,
                "quality_score": quality_score,
                "file_path": filename
            })

            print(f"Saved: {filename}")

            last_saved_frame = frame_count
            saved_count += 1

        prev_gray = current_gray
        frame_count += 1

    cap.release()

    
    df = pd.DataFrame(metadata)
    df.to_csv(os.path.join(OUTPUT_FOLDER, "metadata.csv"), index=False)

    print("\n===== EXTRACTION COMPLETE =====")
    print(f"Total Frames Saved: {saved_count}")


if __name__ == "__main__":
    main()