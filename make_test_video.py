import cv2
import numpy as np


def main():
    writer = cv2.VideoWriter("test.mp4", cv2.VideoWriter_fourcc(*"mp4v"), 25, (640, 480))
    for i in range(300):
        frame = np.full((480, 640, 3), 60, dtype=np.uint8)
        x = 50 + (i * 2) % 500
        cv2.rectangle(frame, (x, 150), (x + 100, 250), (120, 120, 120), -1)
        cv2.circle(frame, (x + 50, 200), 30, (90, 90, 90), -1)
        writer.write(frame)
    writer.release()
    print("test.mp4 生成完成：640x480，300帧")


if __name__ == "__main__":
    main()
