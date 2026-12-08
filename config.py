# -*- coding: utf-8 -*-
"""全局配置。

摄像头地址等敏感信息不写死在代码里，优先从环境变量读取：
    set RTSP_URL=rtsp://用户名:密码@192.168.1.64:554/h264/ch1/main/av_stream?tcp
未设置时使用下面的示例值（实际不可用，需要自行替换）。
"""
import os

# ---------------- 视频源 ----------------
# 支持海康/大华等 ONVIF 摄像头的主码流地址
RTSP_URL = os.environ.get(
    "RTSP_URL",
    "rtsp://用户名:密码@192.168.1.64:554/h264/ch1/main/av_stream?tcp",
)

# ---------------- 吸烟判定参数 ----------------
SMOKE_FRAME_THRESHOLD = 12   # 桌面版：连续命中帧数阈值（旧参数，滑动窗口启用后仅作参考）
HAND_MOUTH_DIST = 0.07       # 手到嘴的归一化距离，小于该值认为"手在嘴边"
COOLDOWN = 60                # 告警冷却：桌面版按帧计，Web 版按秒计
MODEL_COMPLEXITY = 0         # MediaPipe 姿态模型复杂度 0=轻量 1=标准 2=重
MIN_DETECTION_CONF = 0.5     # 姿态检测置信度门槛

# ---------------- YOLO 烟检测 ----------------
MODEL_PATH = "models/yolov8s-smoke.pt"
SMOKE_CONF = 0.30            # YOLO 置信度阈值，误报多则调高
USE_YOLO = True

# 滑动窗口告警：最近 N 帧内命中 M 帧即触发（替代严格连续计数，容忍检出率波动的视角）
SMOKE_WINDOW_FRAMES = 20
SMOKE_HIT_MIN = 8

# ---------------- 人脸库 ----------------
FACE_DB_PATH = "face_db"
FACE_ENC_PATH = "face_encodings.npy"      # dlib 路径
FACE_NAMES_PATH = "face_names.npy"

# InsightFace(ArcFace) 识别配置
ARC_FACE_ENC_PATH = "arcface_encodings.npy"
ARC_FACE_NAMES_PATH = "arcface_names.npy"
ARC_MODEL_NAME = "buffalo_s"
ARC_SIM_THRESHOLD = 0.35     # 余弦相似度阈值，越高越严格；需按自己的测试集标定
ARC_MARGIN = 0.05            # top1 - top2 相似度差距，小于该值判定"不确定"
ARC_DET_SCORE = 0.5          # 人脸检测置信度门槛
ARC_DET_SIZE = 1024          # 检测分辨率（越大检出小脸越强，越慢）
ARC_DET_SCALE = 1.0          # 检测前放大倍数（小脸场景可调 1.5~2.0）

# ---------------- 运行输出 ----------------
OUTPUT_DIR = "outputs"
SHOW_WINDOW = True