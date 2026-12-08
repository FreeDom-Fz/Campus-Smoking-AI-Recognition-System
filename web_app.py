# -*- coding: utf-8 -*-
"""
校园吸烟AI识别系统 - Web 服务版
左侧实时监控画面，右侧报警信息列表
启动: python web_app.py  ->  浏览器打开 http://127.0.0.1:5000
"""
import collections
import os
import threading
import time
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, Response, jsonify, render_template, send_from_directory, request

import config
import main as core
import alert_ledger

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE_DIR)  # 统一工作目录，保证模型/人脸库/outputs 相对路径可用
app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"),
            static_folder=os.path.join(BASE_DIR, "static"))

# ---------------- 检测参数（仅 Web 版） ----------------
WEB_WIN_FRAMES = 45      # 判定窗口约 1.7 秒（26fps）
WEB_HIT_MIN = 18         # 窗口内至少 18 帧命中才触发，避免瞬间抓拍
ALERT_SETTLE_SEC = 1.0   # 触发后先等 1 秒，避开低头点烟的瞬间
SAMPLE_EVERY = 8         # 帧缓冲采样间隔（约 0.3 秒一帧）

# ---------------- 共享状态 ----------------
state_lock = threading.Lock()
state = {
    "smoking": False,
    "cnt": 0,
    "need": WEB_HIT_MIN,
    "fps_det": 0.0,
    "frame_w": 640,
    "frame_h": 360,
    "boxes": [],      # 烟框 [{x,y,w,h,conf}] 归一化
    "faces": [],      # 人脸框 [{x,y,w,h,name}] 归一化
    "alerts_total": 0,
    "started": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
}

alerts = collections.deque(maxlen=300)
alerts_lock = threading.Lock()
jpeg_lock = threading.Lock()
latest_jpeg = b""
jpeg_seq = 0   # JPEG 序号：每个订阅端据此判断有新图才推送，避免固定 sleep 限帧


def encode_jpeg(frame, quality=85):
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else b""


def recognize_face_zoomed(frame, zoom=2.5):
    """报警用：先把人脸区域裁出并放大再送 ArcFace，提升远景/小脸识别率"""
    if core.arc_app is None or len(core.known_encodings) == 0:
        return core.recognize_face(frame)
    try:
        faces = core.arc_app.get(frame)
        if not faces:
            return "未知人员"
        best = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in best.bbox]
        pw = (x2 - x1) * 0.35
        ph = (y2 - y1) * 0.35
        x1, y1 = max(0, int(x1 - pw)), max(0, int(y1 - ph))
        x2, y2 = min(w, int(x2 + pw)), min(h, int(y2 + ph))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return "未知人员"
        if zoom != 1.0:
            crop = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_CUBIC)
        cfaces = core.arc_app.get(crop)
        if not cfaces:
            return "未知人员"
        cf = max(cfaces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        emb = cf.embedding / np.linalg.norm(cf.embedding)
        sims = np.dot(emb, core.known_encodings.T)
        order = np.argpartition(-sims, 2)[:2]
        s1, s2 = float(sims[order[0]]), float(sims[order[1]])
        if s1 >= config.ARC_SIM_THRESHOLD and (s1 - s2) >= config.ARC_MARGIN:
            return str(core.known_names[order[0]])
        return "未知人员"
    except Exception as e:
        print(f"[人脸识别异常] {e}", flush=True)
        return "未知人员"


def match_embedding(face):
    """用已检测到的人脸特征直接匹配，返回姓名或 None"""
    if core.arc_app is None or len(core.known_encodings) == 0:
        return None
    emb = face.embedding / np.linalg.norm(face.embedding)
    sims = np.dot(emb, core.known_encodings.T)
    order = np.argpartition(-sims, 2)[:2]
    s1, s2 = float(sims[order[0]]), float(sims[order[1]])
    if s1 >= config.ARC_SIM_THRESHOLD and (s1 - s2) >= config.ARC_MARGIN:
        return str(core.known_names[order[0]])
    return None


ID_MEMORY_SEC = 8.0     # 身份沿用窗口（秒）：吸烟前几秒识别过谁，告警时可沿用
ID_NEAR_DIST = 0.35     # 人脸中心位置允许偏移（归一化）

# 最近一次成功识别的身份，用于吸烟时手挡脸的兜底
last_id = {"name": None, "ts": 0.0, "cx": 0.0, "cy": 0.0}
last_id_lock = threading.Lock()


ALERT_DET_SCALE = 1.6   # 告警识别时把帧放大后再检测，提升远处小脸的检出率


def analyze_frames(frames):
    """逐帧检测人脸，按人脸质量取最佳几帧做投票，同时返回最清楚的帧"""
    recs = []
    for f in frames:
        big = f
        if ALERT_DET_SCALE != 1.0:
            big = cv2.resize(f, None, fx=ALERT_DET_SCALE, fy=ALERT_DET_SCALE,
                             interpolation=cv2.INTER_CUBIC)
        try:
            faces = core.arc_app.get(big) if core.arc_app is not None else None
        except Exception:
            faces = None
        if not faces:
            recs.append((0.0, "未知人员", f, None))
            continue
        face = max(faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))
        area = float((face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1]))
        score = area * float(getattr(face, "det_score", 0.5))
        name = match_embedding(face) or recognize_face_zoomed(f)
        bbox = [float(v) / ALERT_DET_SCALE for v in face.bbox]
        recs.append((score, name, f, bbox))
    recs.sort(key=lambda x: -x[0])
    top = recs[:3]                      # 只用人脸最清楚的 3 帧投票，避免遮挡帧干扰
    votes = collections.Counter(r[1] for r in top)
    return votes, recs[0][2], recs[0][3], {r[1] for r in recs}


def finalize_alert(frame_buf):
    """告警后台线程：等待画面稳定 -> 挑最佳帧截图 -> 多帧投票识别 -> 写入报警列表"""
    time.sleep(ALERT_SETTLE_SEC)
    frames = list(frame_buf)
    if not frames:
        return
    votes, shot, bbox, all_names = analyze_frames(frames)
    known = [(n, c) for n, c in votes.items() if n != "未知人员"]
    name = max(known, key=lambda x: x[1])[0] if known else "未知人员"
    if name == "未知人员":
        # 兜底：吸烟时手挡脸，沿用告警前几秒已识别成功的身份
        with last_id_lock:
            li = dict(last_id)
        if li["name"] and time.time() - li["ts"] <= ID_MEMORY_SEC:
            ok = True
            if bbox is not None:
                h, w = shot.shape[:2]
                cx = ((bbox[0] + bbox[2]) / 2) / w
                cy = ((bbox[1] + bbox[3]) / 2) / h
                ok = abs(cx - li["cx"]) < ID_NEAR_DIST and abs(cy - li["cy"]) < ID_NEAR_DIST
            if ok:
                name = li["name"]
                print(f"[身份沿用] 告警帧遮挡，沿用 {int(time.time() - li['ts'])} 秒前的识别结果: {name}", flush=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    shot_name = f"alert_{ts}.jpg"
    shot_path = os.path.join(config.OUTPUT_DIR, shot_name)
    cv2.imwrite(shot_path, shot)
    item = {
        "time": datetime.now().strftime("%H:%M:%S"),
        "date": datetime.now().strftime("%Y-%m-%d"),
        "name": name,
        "image": shot_name,
    }
    with alerts_lock:
        alerts.appendleft(item)
    try:
        core.write_log(f"检测到吸烟行为 | 人员:{name} | 投票:{dict(votes)} | 截图:{shot_path}")
    except Exception:
        pass
    try:
        alert_ledger.add_alert(name=name, image=shot_name,
                               votes=str(dict(votes)), source="web")
    except Exception as e:
        print(f"[台账写入异常] {e}", flush=True)
    print(f"[告警] 检测到吸烟行为 | 人员:{name} | 投票:{dict(votes)}", flush=True)


# ---------------- 视频流线程 ----------------
def stream_worker():
    """把最新原始帧编码成 JPEG，供网页 MJPEG 推送。
    按帧序号驱动：源出了新帧才编码，不靠固定 sleep 限速，帧率跟随摄像头（约 27fps）。"""
    global latest_jpeg, jpeg_seq
    last_seq = -1
    while True:
        with core.frame_lock:
            frame = core.latest_frame
            seq = core.frame_seq
        if frame is None or seq == last_seq:
            time.sleep(0.003)
            continue
        last_seq = seq
        # 主码流是高分辨率，仅在超过 1280 宽时缩小，其余按原分辨率推流以保证清晰度
        h, w = frame.shape[:2]
        if w > 1280:
            frame = cv2.resize(frame, (1280, int(1280 * h / w)), interpolation=cv2.INTER_AREA)
        jpg = encode_jpeg(frame, 88)
        if jpg:
            with jpeg_lock:
                latest_jpeg = jpg
                jpeg_seq += 1


# ---------------- 检测线程 ----------------
def detect_loop():
    smoke_window = collections.deque(maxlen=WEB_WIN_FRAMES)
    frame_buf = collections.deque(maxlen=8)   # 最近若干帧，供告警时多帧投票识别
    cooldown_until = 0.0
    frame_id = 0
    last_time = time.time()
    fps = 0.0

    while True:
        try:
            with core.frame_lock:
                frame = core.latest_frame
            if frame is None:
                time.sleep(0.05)
                continue
            frame = frame.copy()
            frame_id += 1
            # 按固定间隔采样，让多帧投票覆盖点烟前后的时间跨度
            # 必须存干净副本：frame 后续会被 YOLO 框和姿态关键点绘制覆盖，污染人脸像素
            if frame_id % SAMPLE_EVERY == 0:
                frame_buf.append(frame.copy())

            # 人脸识别调度（独立线程，不阻塞）
            if frame_id % core.FACE_CHECK_INTERVAL == 0:
                with core.face_frame_lock:
                    core.face_frame_data = frame.copy()
                core.face_frame_flag.set()

            yolo_hit, yolo_results, smoke_boxes = core.yolo_predict(frame)
            if yolo_results is not None:
                core.draw_yolo_boxes(frame, yolo_results)

            pose_hit = False
            pose_visible = False
            mouth_px = None
            if core.pose is not None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
                rgb = cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2RGB)
                result = core.pose.process(rgb)
                if result.pose_landmarks:
                    pose_visible = True
                    lm = result.pose_landmarks.landmark
                    if core.hand_to_mouth_dist(lm) < config.HAND_MOUTH_DIST:
                        pose_hit = True
                    h, w = frame.shape[:2]
                    mx = (lm[core.mp_pose.PoseLandmark.MOUTH_LEFT.value].x +
                          lm[core.mp_pose.PoseLandmark.MOUTH_RIGHT.value].x) / 2
                    my = (lm[core.mp_pose.PoseLandmark.MOUTH_LEFT.value].y +
                          lm[core.mp_pose.PoseLandmark.MOUTH_RIGHT.value].y) / 2
                    mouth_px = (mx * w, my * h)
                    core.mp_draw.draw_landmarks(frame, result.pose_landmarks, core.mp_pose.POSE_CONNECTIONS)

            # 空间关联：烟框只要靠近"任何一张人脸"的嘴部即可
            # 原版取面积最大的人脸做锚点，画面两人时若烟属于较小那张脸，距离会算错而漏检
            with core.face_cache_lock:
                faces_now = list(core.face_cache)
            person_ok = pose_visible or bool(faces_now)
            if yolo_hit and person_ok:
                h, w = frame.shape[:2]
                radius = max(w, h) * 0.18
                anchors = []
                if mouth_px is not None:
                    anchors.append(mouth_px)
                for (t, r, b, l, _n) in faces_now:
                    # 嘴位于人脸框下部约 3/4 处
                    anchors.append(((l + r) / 2, t + (b - t) * 0.75))
                if anchors:
                    near = any(((bx1 + bx2) / 2 - ax) ** 2 + ((by1 + by2) / 2 - ay) ** 2 < radius ** 2
                               for ax, ay in anchors for bx1, by1, bx2, by2 in smoke_boxes)
                    if not near:
                        yolo_hit = False
            smoking = bool(yolo_hit and person_ok)

            smoke_window.append(1 if smoking else 0)
            cnt = sum(smoke_window)

            # ---- 告警判定 ----
            now = time.time()
            if cnt >= WEB_HIT_MIN and now >= cooldown_until:
                cooldown_until = now + config.COOLDOWN
                smoke_window.clear()
                try:
                    import winsound
                    winsound.Beep(1000, 500)
                except Exception:
                    pass
                threading.Thread(target=finalize_alert, args=(frame_buf,), daemon=True).start()

            # ---- 更新前端状态 ----
            h, w = frame.shape[:2]
            boxes_n = []
            for bx1, by1, bx2, by2 in smoke_boxes:
                boxes_n.append({"x": bx1 / w, "y": by1 / h, "w": (bx2 - bx1) / w, "h": (by2 - by1) / h})
            with core.face_cache_lock:
                faces = list(core.face_cache)
            faces_n = [{"x": l / w, "y": t / h, "w": (r - l) / w, "h": (b - t) / h, "name": n}
                       for (t, r, b, l, n) in faces]
            # 记录最近一次成功识别的身份，供吸烟遮挡时沿用
            for (t, r, b, l, n) in faces:
                if n and n != "未知人员":
                    with last_id_lock:
                        last_id.update({
                            "name": n, "ts": time.time(),
                            "cx": ((l + r) / 2) / w, "cy": ((t + b) / 2) / h,
                        })
                    break

            dt = max(now - last_time, 1e-6)
            fps = fps * 0.85 + (1.0 / dt) * 0.15
            last_time = now
            with state_lock:
                state.update({
                    "smoking": smoking,
                    "cnt": cnt,
                    "frames": frame_id,
                    "fps_det": round(fps, 1),
                    "frame_w": w,
                    "frame_h": h,
                    "boxes": boxes_n,
                    "faces": faces_n,
                    "alerts_total": len(alerts),
                })
        except Exception as e:
            print(f"[检测异常] {e}", flush=True)
            time.sleep(0.5)


# ---------------- Flask 路由 ----------------
@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    def gen():
        last = -1
        while True:
            with jpeg_lock:
                jpg = latest_jpeg
                seq = jpeg_seq
            if not jpg or seq == last:
                time.sleep(0.003)
                continue
            last = seq
            yield (b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " +
                   str(len(jpg)).encode() + b"\r\n\r\n" + jpg + b"\r\n")
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/api/state")
def api_state():
    with state_lock:
        return jsonify(dict(state))


@app.route("/api/alerts")
def api_alerts():
    """按时间/人员检索台账。参数：from、to（YYYY-MM-DD）、name、limit。"""
    date_from = request.args.get("from") or None
    date_to = request.args.get("to") or None
    name = request.args.get("name") or None
    limit = min(int(request.args.get("limit", 300)), 5000)
    try:
        rows = alert_ledger.query(date_from=date_from, date_to=date_to, name=name, limit=limit)
        total = alert_ledger.count(date_from=date_from, date_to=date_to, name=name)
        return jsonify({"alerts": rows, "total": total})
    except Exception as e:
        return jsonify({"alerts": [], "total": 0, "error": str(e)}), 500


@app.route("/api/names")
def api_names():
    """人员名单，供前端下拉。"""
    try:
        return jsonify({"names": alert_ledger.list_names()})
    except Exception as e:
        return jsonify({"names": [], "error": str(e)}), 500


@app.route("/api/export")
def api_export():
    """按当前筛选条件导出 Excel 台账。"""
    date_from = request.args.get("from") or None
    date_to = request.args.get("to") or None
    name = request.args.get("name") or None
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    fname = f"告警台账_{stamp}.xlsx"
    out_path = os.path.join(config.OUTPUT_DIR, fname)
    try:
        alert_ledger.export_xlsx(out_path, date_from=date_from, date_to=date_to, name=name)
        return send_from_directory(config.OUTPUT_DIR, fname, as_attachment=True, download_name=fname)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/snapshot/<path:name>")
def snapshot(name):
    return send_from_directory(config.OUTPUT_DIR, name)


# ---------------- 启动 ----------------
def bootstrap():
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    core.init_models(config.MODEL_PATH)
    core.load_face_db()
    core.reader_alive.set()
    threading.Thread(target=core.video_reader, args=(None, -1), daemon=True).start()
    if core.HAS_FACE and len(core.known_encodings) > 0:
        core.start_face_worker()
    # 等待首帧
    t = 0
    while core.latest_frame is None and t < 30:
        time.sleep(1)
        t += 1
        if t % 5 == 0:
            print(f"[等待摄像头] {t}s ...", flush=True)
    threading.Thread(target=stream_worker, daemon=True).start()
    threading.Thread(target=detect_loop, daemon=True).start()
    print("Web 服务已就绪: http://127.0.0.1:5000", flush=True)


if __name__ == "__main__":
    bootstrap()
    app.run(host="0.0.0.0", port=5000, threaded=True, debug=False)
