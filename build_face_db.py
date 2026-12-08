import os

import face_recognition
import numpy as np

import config


def main():
    os.makedirs(config.FACE_DB_PATH, exist_ok=True)
    files = [f for f in os.listdir(config.FACE_DB_PATH) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    if not files:
        print(f"请先将人脸照片放入 {config.FACE_DB_PATH} 目录")
        print("命名格式：编号_姓名.jpg，例如：001_张三.jpg")
        return

    encodings = []
    names = []
    for f in files:
        img = face_recognition.load_image_file(os.path.join(config.FACE_DB_PATH, f))
        encs = face_recognition.face_encodings(img)
        if not encs:
            print(f"[跳过] {f}: 未检测到人脸")
            continue
        encodings.append(encs[0])
        if "_" in f:
            name = f.split("_", 1)[1].rsplit(".", 1)[0]
        else:
            name = f.rsplit(".", 1)[0]
        names.append(name)
        print(f"[OK] {f} -> {name}")

    if not encodings:
        print("没有人脸入库，请更换更清晰的照片")
        return

    np.save(config.FACE_ENC_PATH, np.array(encodings))
    np.save(config.FACE_NAMES_PATH, np.array(names))
    print(f"完成：{len(encodings)} 人已入库 -> {config.FACE_ENC_PATH} / {config.FACE_NAMES_PATH}")


if __name__ == "__main__":
    main()
