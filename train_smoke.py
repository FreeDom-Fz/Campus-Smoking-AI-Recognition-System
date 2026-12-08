import argparse
import os
import shutil

from ultralytics import YOLO

BASE_WEIGHT = "yolov8s.pt"
OUT_WEIGHT = "models/yolov8s-smoke.pt"


def main():
    parser = argparse.ArgumentParser(description="自训练YOLOv8s吸烟检测模型")
    parser.add_argument("--data", default="smoke_dataset/data.yaml", help="数据集yaml路径")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()

    if not os.path.exists(BASE_WEIGHT):
        print(f"未找到 {BASE_WEIGHT}，自动下载官方COCO预训练权重...")
    model = YOLO(BASE_WEIGHT)

    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=0,
        project="runs",
        name="smoke",
    )

    best = os.path.join("runs", "smoke", "weights", "best.pt")
    if os.path.exists(best):
        os.makedirs("models", exist_ok=True)
        shutil.copy(best, OUT_WEIGHT)
        print(f"训练完成，已保存: {OUT_WEIGHT}")
    else:
        print("未找到训练产物，请检查 runs/smoke/weights/")


if __name__ == "__main__":
    main()
