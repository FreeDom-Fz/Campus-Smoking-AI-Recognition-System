# -*- coding: utf-8 -*-
"""用 InsightFace(ArcFace) 构建人脸特征库。

输入：face_db/ 目录下的人脸照片，命名格式 ``编号_姓名.jpg``（如 ``001_张三.jpg``）
输出：arcface_encodings.npy（512 维、已 L2 归一化）+ arcface_names.npy

用法：
    python build_face_db_arcface.py

说明：
- 每张图取检测置信度最高的人脸入库，同一人请只放一张最清晰的正面照；
- 首次运行会自动下载 buffalo_s 模型（约 300MB）到 ~/.insightface；
- 全 CPU 运行，2000 张照片约需 15~25 分钟。
"""
import os
import sys
import time

import cv2
import numpy as np
from insightface.app import FaceAnalysis
from PIL import Image

import config

FACE_DB = config.FACE_DB_PATH
ENC_OUT = config.ARC_FACE_ENC_PATH
NAME_OUT = config.ARC_FACE_NAMES_PATH


def extract_name(filename):
    """从 ``编号_姓名.jpg`` 中取出姓名；没有下划线则整段文件名作为姓名。"""
    if "_" in filename:
        return filename.split("_", 1)[1].rsplit(".", 1)[0]
    return filename.rsplit(".", 1)[0]


def main():
    if not os.path.isdir(FACE_DB):
        print(f"人脸照片目录不存在：{FACE_DB}")
        print("请先创建该目录，并把照片按 编号_姓名.jpg 命名放入其中")
        sys.exit(1)

    print(f"加载 ArcFace 模型 {config.ARC_MODEL_NAME} ...", flush=True)
    app = FaceAnalysis(name=config.ARC_MODEL_NAME, providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=0, det_size=(640, 640))
    print("模型就绪", flush=True)

    files = [f for f in os.listdir(FACE_DB) if f.lower().endswith((".jpg", ".jpeg", ".png"))]
    files.sort()
    print(f"共 {len(files)} 张照片", flush=True)

    encodings, names = [], []
    skipped = 0
    t_start = time.time()

    for i, f in enumerate(files):
        path = os.path.join(FACE_DB, f)
        try:
            img_rgb = np.array(Image.open(path).convert("RGB"))
        except Exception:
            print(f"[跳过] {f}: 无法读取", flush=True)
            skipped += 1
            continue

        img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        faces = app.get(img)
        best = max(faces, key=lambda fc: fc.det_score, default=None)
        if best is None or best.det_score < config.ARC_DET_SCORE:
            print(f"[跳过] {f}: 未检出人脸", flush=True)
            skipped += 1
            continue

        encodings.append(best.embedding / np.linalg.norm(best.embedding))
        names.append(extract_name(f))

        if (i + 1) % 200 == 0:
            print(f"进度 {i + 1}/{len(files)} | 入库 {len(encodings)} | 跳过 {skipped} "
                  f"| 已用 {time.time() - t_start:.0f}s", flush=True)

    print(f"完成：入库 {len(encodings)} 人，跳过 {skipped} 张，"
          f"耗时 {time.time() - t_start:.0f}s", flush=True)

    if not encodings:
        print("没有任何人脸入库，请换更清晰的照片")
        sys.exit(1)

    np.save(ENC_OUT, np.array(encodings))
    np.save(NAME_OUT, np.array(names))
    print(f"已保存 {ENC_OUT} / {NAME_OUT}")


if __name__ == "__main__":
    main()