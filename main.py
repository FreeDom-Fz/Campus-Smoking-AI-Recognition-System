import argparse
import os
import threading
import time
import collections
from datetime import datetime

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont

try:
    import winsound          # Windows 蜂鸣提示，其他平台无此模块
    HAS_SOUND = True
except ImportError:
    HAS_SOUND = False

import config

try:
    import face_recognition
    HAS_FACE = True
except ImportError:
    HAS_FACE = False

try:
    from insightface.app import FaceAnalysis
    HAS_ARC = True
except ImportError:
    HAS_ARC = False

try:
    from ultralytics import YOLO
    HAS_YOLO = True
except ImportError:
    HAS_YOLO = False

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

SMOKE_KEYWORDS = ("smok", "cigaret", "吸烟", "香烟", "烟头")

pose = None
yolo = None
known_encodings = np.array([])
known_names = np.array([])
arc_app = None
USE_ARC = False


def init_models(model_path):
    global pose, yolo
    pose = mp_pose.Pose(
        model_complexity=config.MODEL_COMPLEXITY,
        smooth_landmarks=True,
        min_detection_confidence=config.MIN_DETECTION_CONF,
    )
    if HAS_YOLO and config.USE_YOLO and os.path.exists(model_path):
        try:
            import torch
            device = 0 if torch.cuda.is_available() else "cpu"
            yolo = YOLO(model_path)
            print(f"[OK] YOLO模型加载成功: {model_path} | device={device}")
        except Exception as e:
            print(f"[警告] YOLO加载失败({e})，降级为纯姿态模式")
    else:
        print("[提示] 未找到YOLO权重，使用纯姿态模式")


def load_face_db():
    global known_encodings, known_names, arc_app, USE_ARC
    # 优先加载 ArcFace 特征库（存在且 insightface 可用时启用 ArcFace 模式）
    if HAS_ARC and os.path.exists(config.ARC_FACE_ENC_PATH) and os.path.exists(config.ARC_FACE_NAMES_PATH):
        try:
            arc_app = FaceAnalysis(name=config.ARC_MODEL_NAME, providers=["CPUExecutionProvider"])
            arc_app.prepare(ctx_id=0, det_size=(config.ARC_DET_SIZE, config.ARC_DET_SIZE))
            known_encodings = np.load(config.ARC_FACE_ENC_PATH, allow_pickle=True)
            known_names = np.load(config.ARC_FACE_NAMES_PATH, allow_pickle=True)
            USE_ARC = True
            print(f"[OK] ArcFace 人脸库加载成功: {len(known_names)} 人 (模型 {config.ARC_MODEL_NAME})")
            return
        except Exception as e:
            USE_ARC = False
            print(f"[警告] ArcFace 加载失败({e})，回退 dlib")
    if not HAS_FACE:
        print("[警告] face_recognition 未安装，人脸比对功能关闭")
        return
    if os.path.exists(config.FACE_ENC_PATH) and os.path.exists(config.FACE_NAMES_PATH):
        known_encodings = np.load(config.FACE_ENC_PATH, allow_pickle=True)
        known_names = np.load(config.FACE_NAMES_PATH, allow_pickle=True)
        print(f"[OK] 人脸库加载成功: {len(known_names)} 人 (dlib)")
    else:
        print("[警告] 未找到人脸库文件，请先运行 build_face_db.py")


def open_source(video_path, camera_index):
    if video_path:
        return cv2.VideoCapture(video_path)
    if camera_index >= 0:
        return cv2.VideoCapture(camera_index)
    cap = cv2.VideoCapture(config.RTSP_URL)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def hand_to_mouth_dist(landmarks):
    mouth_x = (landmarks[mp_pose.PoseLandmark.MOUTH_LEFT].x + landmarks[mp_pose.PoseLandmark.MOUTH_RIGHT].x) / 2
    mouth_y = (landmarks[mp_pose.PoseLandmark.MOUTH_LEFT].y + landmarks[mp_pose.PoseLandmark.MOUTH_RIGHT].y) / 2
    lw = landmarks[mp_pose.PoseLandmark.LEFT_WRIST]
    rw = landmarks[mp_pose.PoseLandmark.RIGHT_WRIST]
    dl = ((mouth_x - lw.x) ** 2 + (mouth_y - lw.y) ** 2) ** 0.5
    dr = ((mouth_x - rw.x) ** 2 + (mouth_y - rw.y) ** 2) ** 0.5
    return min(dl, dr)


def yolo_predict(frame):
    """YOLO 检烟。返回 (hit, results, smoke_boxes)：smoke_boxes 为通过尺寸/面积过滤的烟框 [x1,y1,x2,y2] 列表"""
    if yolo is None:
        return False, None, []
    # imgsz=960 提高小目标（正对摄像头时的烟）检出能力，CPU 耗时约 0.2~0.3s
    results = yolo(frame, conf=config.SMOKE_CONF, imgsz=960, verbose=False)
    if not results or results[0].boxes is None or len(results[0].boxes) == 0:
        return False, results, []
    hit = False
    names = results[0].names
    fh, fw = frame.shape[:2]
    frame_area = fw * fh
    smoke_boxes = []
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        name = names[cls_id].lower()
        if not any(k in name for k in SMOKE_KEYWORDS):
            continue
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        bw, bh = x2 - x1, y2 - y1
        # 尺寸过滤：烟是细长小目标，宽超过画面1/3或高超过1/3视为背景误检（墙/窗户/大面积区域）
        if bw > fw / 3 or bh > fh / 3:
            continue
        # 面积过滤：框面积超过画面 1/4 视为背景误检
        if bw * bh > frame_area / 4:
            continue
        smoke_boxes.append([x1, y1, x2, y2])
        hit = True
    return hit, results, smoke_boxes


def draw_yolo_boxes(frame, results):
    """画烟检测框（与 yolo_predict 相同的尺寸/面积过滤，不画背景误检大框）"""
    if results is None or results[0].boxes is None:
        return
    names = results[0].names
    boxes = results[0].boxes
    fh, fw = frame.shape[:2]
    frame_area = fw * fh
    for i in range(len(boxes)):
        cls_id = int(boxes.cls[i])
        name = names[cls_id].lower()
        if not any(k in name for k in SMOKE_KEYWORDS):
            continue
        x1, y1, x2, y2 = map(int, boxes.xyxy[i].tolist())
        bw, bh = x2 - x1, y2 - y1
        if bw > fw / 3 or bh > fh / 3:
            continue
        if bw * bh > frame_area / 4:
            continue
        conf = float(boxes.conf[i])
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
        label = f"{names[cls_id]} {conf:.2f}"
        cv2.putText(frame, label, (x1, max(y1 - 5, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)


def recognize_face(frame):
    """告警用：识别画面中人员（优先 ArcFace，回退 dlib），返回姓名"""
    if len(known_encodings) == 0:
        return "未知人员"
    if USE_ARC and arc_app is not None:
        faces = arc_app.get(frame)
        best = None
        for fc in faces:
            if fc.det_score < config.ARC_DET_SCORE:
                continue
            if best is None or fc.det_score > best.det_score:
                best = fc
        if best is None:
            return "未知人员"
        emb = best.embedding / np.linalg.norm(best.embedding)
        sims = np.dot(emb, known_encodings.T)
        order = np.argpartition(-sims, 2)[:2]
        s1, s2 = float(sims[order[0]]), float(sims[order[1]])
        if s1 >= config.ARC_SIM_THRESHOLD and (s1 - s2) >= config.ARC_MARGIN:
            return str(known_names[order[0]])
        return "未知人员"
    if not HAS_FACE:
        return "未知人员"
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    locations = face_recognition.face_locations(rgb)
    encodings = face_recognition.face_encodings(rgb, locations)
    if not encodings:
        return "未知人员"
    for enc in encodings:
        matches = face_recognition.compare_faces(known_encodings, enc)
        if True in matches:
            return str(known_names[matches.index(True)])
    return "未知人员"


def draw_text_cn(frame, text, pos, size=30, color=(255, 255, 0)):
    """在 BGR 帧上绘制中文文本（解决 cv2.putText 不支持中文的问题）"""
    x, y = pos
    y = max(y, 0)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", size)
    except Exception:
        try:
            font = ImageFont.truetype("C:/Windows/Fonts/simhei.ttf", size)
        except Exception:
            font = ImageFont.load_default()
    draw.text((x, y), text, font=font, fill=color)
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


FACE_CHECK_INTERVAL = 15
FACE_DIST_THRESHOLD = 0.5

# 人脸检测线程共享状态
face_frame_data = None
face_frame_lock = threading.Lock()
face_frame_flag = threading.Event()
face_cache = []
face_cache_lock = threading.Lock()

# 读帧线程共享状态
latest_frame = None
frame_lock = threading.Lock()
reader_alive = threading.Event()
frame_seq = 0   # 帧序号：推流线程据此判断是否有新帧，避免重复编码空转


def video_reader(video_path, camera_idx):
    """独立读帧线程：持续拉流更新 latest_frame。
    任何检测处理(持GIL)都不会阻塞 RTSP 读取，从根本上避免花屏。"""
    global latest_frame, frame_seq
    cap = open_source(video_path, camera_idx)
    while reader_alive.is_set():
        if not cap.isOpened():
            time.sleep(3)
            cap.release()
            cap = open_source(video_path, camera_idx)
            continue
        ret, f = cap.read()
        if not ret:
            if video_path:
                time.sleep(1)
                continue
            time.sleep(2)
            cap.release()
            cap = open_source(video_path, camera_idx)
            continue
        with frame_lock:
            latest_frame = f
            frame_seq += 1
    cap.release()


FACE_ID_CACHE_SEC = 3.0   # 人脸识别节流：同一画面 3 秒内不重复跑 ArcFace（单次约 374ms）


def face_worker():
    """独立线程：等待新帧 -> 检测人脸 -> 更新缓存，不阻塞视频主循环"""
    global face_frame_data, face_cache
    last_run = 0.0
    while True:
        face_frame_flag.wait()
        face_frame_flag.clear()
        with face_frame_lock:
            f = face_frame_data
        if f is None:
            continue
        # 节流：静坐不动时反复识别同一张脸纯属浪费 CPU，会抢走检测线程算力导致掉帧
        now = time.time()
        if now - last_run < FACE_ID_CACHE_SEC:
            continue
        last_run = now
        result = detect_faces_with_names(f)
        with face_cache_lock:
            face_cache = result


def start_face_worker():
    threading.Thread(target=face_worker, daemon=True).start()


def detect_faces_with_names(frame):
    """实时人脸检测识别，返回 [(top,right,bottom,left,name), ...]
    ArcFace 模式：SCRFD 检测 + 余弦相似度匹配（阈值 + top1-top2 差距挡板）
    dlib 模式：放大2倍 + HOG + 欧氏距离（保留旧路径）"""
    if len(known_encodings) == 0:
        return []
    if USE_ARC and arc_app is not None:
        scale = config.ARC_DET_SCALE
        if scale != 1.0:
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        faces = arc_app.get(frame)
        out = []
        for fc in faces:
            if fc.det_score < config.ARC_DET_SCORE:
                continue
            x1, y1, x2, y2 = [int(v / scale) for v in fc.bbox]
            emb = fc.embedding / np.linalg.norm(fc.embedding)
            sims = np.dot(emb, known_encodings.T)  # 已归一化 -> 余弦相似度
            order = np.argpartition(-sims, 2)[:2]
            s1, s2 = float(sims[order[0]]), float(sims[order[1]])
            if s1 >= config.ARC_SIM_THRESHOLD and (s1 - s2) >= config.ARC_MARGIN:
                name = str(known_names[order[0]])
            else:
                name = "未知人员"
            out.append((int(y1), int(x2), int(y2), int(x1), name))
        return out
    if not HAS_FACE:
        return []
    h, w = frame.shape[:2]
    scale = 2.0
    big = cv2.resize(frame, (int(w * scale), int(h * scale)))
    rgb = cv2.cvtColor(big, cv2.COLOR_BGR2RGB)
    locations = face_recognition.face_locations(rgb)
    if not locations:
        return []
    encodings = face_recognition.face_encodings(rgb, locations)
    out = []
    for loc, enc in zip(locations, encodings):
        top, right, bottom, left = loc
        top = int(top / scale)
        right = int(right / scale)
        bottom = int(bottom / scale)
        left = int(left / scale)
        dists = face_recognition.face_distance(known_encodings, enc)
        idx = int(np.argmin(dists))
        name = str(known_names[idx]) if dists[idx] < FACE_DIST_THRESHOLD else "未知人员"
        out.append((top, right, bottom, left, name))
    return out


def write_log(message):
    path = os.path.join(config.OUTPUT_DIR, "event_log.txt")
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')} | {message}\n")


def main():
    global face_frame_data
    parser = argparse.ArgumentParser(description="校园吸烟AI识别系统 YOLO+MediaPipe融合版")
    parser.add_argument("--video", default=None, help="本地视频测试模式")
    parser.add_argument("--camera", type=int, default=-1, help="USB摄像头测试模式")
    parser.add_argument("--no-show", action="store_true", help="不显示窗口")
    parser.add_argument("--mode", choices=["fusion", "pose"], default="fusion", help="fusion=YOLO+姿态双重判定, pose=纯姿态")
    parser.add_argument("--model", default=None, help="YOLO权重路径，默认用config.MODEL_PATH")
    args = parser.parse_args()

    model_path = args.model or config.MODEL_PATH
    init_models(model_path)
    load_face_db()
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)

    reader_alive.set()
    threading.Thread(target=video_reader, args=(args.video, args.camera), daemon=True).start()
    if HAS_FACE and len(known_encodings) > 0:
        start_face_worker()

    use_yolo = args.mode == "fusion" and yolo is not None
    if args.mode == "fusion" and yolo is None:
        print("[提示] 融合模式不可用，自动降级为纯姿态模式")

    show = config.SHOW_WINDOW and not args.no_show

    smoke_cnt = 0
    # 滑动窗口：记录最近 SMOKE_WINDOW_FRAMES 帧的命中情况，窗口内命中 >= SMOKE_HIT_MIN 即告警
    smoke_window = collections.deque(maxlen=config.SMOKE_WINDOW_FRAMES)
    cooldown = 0
    frame_id = 0
    fps = 0.0
    last_time = time.time()

    print("系统启动完成，开始检测...")

    while True:
        with frame_lock:
            frame = latest_frame
        if frame is None:
            time.sleep(0.03)
            continue

        frame_id += 1

        if frame_id % FACE_CHECK_INTERVAL == 0:
            with face_frame_lock:
                face_frame_data = frame.copy()
            face_frame_flag.set()

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        rgb = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)

        # 在任何 overlay 绘制之前，存一份干净帧给人脸识别用，避免烟框/骨骼点污染 embedding
        clean_frame = frame.copy()

        yolo_hit = False
        yolo_results = None
        smoke_boxes = []
        if use_yolo:
            yolo_hit, yolo_results, smoke_boxes = yolo_predict(frame)
            draw_yolo_boxes(frame, yolo_results)

        pose_hit = False
        pose_visible = False
        mouth_px = None
        if pose is not None:
            result = pose.process(rgb)
            if result.pose_landmarks:
                pose_visible = True
                landmarks = result.pose_landmarks.landmark
                if hand_to_mouth_dist(landmarks) < config.HAND_MOUTH_DIST:
                    pose_hit = True
                # 嘴部关键点像素坐标（供烟框空间关联判定）
                h, w = frame.shape[:2]
                mx = (landmarks[mp_pose.PoseLandmark.MOUTH_LEFT.value].x + landmarks[mp_pose.PoseLandmark.MOUTH_RIGHT.value].x) / 2
                my = (landmarks[mp_pose.PoseLandmark.MOUTH_LEFT.value].y + landmarks[mp_pose.PoseLandmark.MOUTH_RIGHT.value].y) / 2
                mouth_px = (mx * w, my * h)
                mp_draw.draw_landmarks(frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS)

        if use_yolo:
            # 空间关联：烟框必须靠近嘴部区域（吸烟时烟必然在嘴附近），远离嘴部的框视为背景误检（防有人路过误报）
            if yolo_hit and pose_visible and mouth_px is not None:
                h, w = frame.shape[:2]
                radius = max(w, h) * 0.18
                near = False
                for bx1, by1, bx2, by2 in smoke_boxes:
                    cx = (bx1 + bx2) / 2
                    cy = (by1 + by2) / 2
                    if ((cx - mouth_px[0]) ** 2 + (cy - mouth_px[1]) ** 2) ** 0.5 < radius:
                        near = True
                        break
                if not near:
                    yolo_hit = False
            smoking = yolo_hit and pose_visible
        else:
            smoking = pose_hit

        if frame_id % 30 == 0 or smoking:
            mpx = f"({mouth_px[0]:.0f},{mouth_px[1]:.0f})" if mouth_px else "无"
            print(f"[DBG] frame={frame_id} yolo_hit={yolo_hit} pose_visible={pose_visible} smoking={smoking} cnt={sum(smoke_window)} boxes={smoke_boxes} mouth={mpx}", flush=True)

        smoke_window.append(1 if smoking else 0)
        smoke_cnt = sum(smoke_window)
        if len(smoke_window) == config.SMOKE_WINDOW_FRAMES:
            smoke_window.popleft()

        if smoke_cnt >= config.SMOKE_HIT_MIN and cooldown <= 0:
            person = recognize_face(clean_frame)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            shot = os.path.join(config.OUTPUT_DIR, f"alert_{ts}_{person}.jpg")
            cv2.imwrite(shot, frame)
            write_log(f"检测到吸烟行为 | 人员:{person} | 截图:{shot}")
            try:
                import alert_ledger
                alert_ledger.add_alert(name=person, image=os.path.basename(shot),
                                       votes="", source="desktop")
            except Exception as e:
                print(f"[台账写入异常] {e}", flush=True)
            if HAS_SOUND:
                winsound.Beep(1000, 500)
            print(f"[告警] 检测到吸烟行为 | 人员:{person}")
            cooldown = config.COOLDOWN
            smoke_window.clear()

        if cooldown > 0:
            cooldown -= 1

        now = time.time()
        dt = max(now - last_time, 1e-6)
        fps = fps * 0.9 + (1.0 / dt) * 0.1
        last_time = now

        if show:
            with face_cache_lock:
                cur_cache = face_cache
            for (top, right, bottom, left, name) in cur_cache:
                cv2.rectangle(frame, (left, top), (right, bottom), (255, 255, 0), 2)
                frame = draw_text_cn(frame, name, (left, top - 8))
            color = (0, 0, 255) if smoking else (0, 255, 0)
            mode_text = "FUSION" if use_yolo else "POSE"
            cv2.putText(frame, f"{mode_text} FPS:{fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(frame, f"Status:{'SMOKING' if smoking else 'OK'}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(frame, f"Window:{smoke_cnt}/{config.SMOKE_HIT_MIN}({config.SMOKE_WINDOW_FRAMES}f)", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("Campus Smoking Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    reader_alive.clear()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
