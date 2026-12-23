<div align="center">

# 校园吸烟 AI 识别系统

> *「1280×720 里一个烟头只有 27 像素，这套系统要在 22 fps 下认出它——还要知道是谁。」*

[![License](https://img.shields.io/badge/License-AGPL--3.0-blue?style=flat-square)](LICENSE)
[![Platform](https://img.shields.io/badge/Platform-Windows%2010%20%2F%2011-0078D4?style=flat-square&logo=windows&logoColor=white)](#环境要求)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)](#环境要求)
[![FPS](https://img.shields.io/badge/检测帧率-19.9%E2%80%9322.3%20fps-3fb950?style=flat-square)](#实测性能)
[![Local](https://img.shields.io/badge/推理-全程本机不上云-ff6b35?style=flat-square)](#隐私与合规)
[![ArcFace](https://img.shields.io/badge/ArcFace-374%20ms%20%E5%8D%95%E6%AC%A1%E8%AF%86%E5%88%AB-8250df?style=flat-square)](#实测性能)

**普通 RTSP 摄像头 + 本地推理。检测到吸烟就抓拍、认人、写进可检索的告警台账。**<br>
<sub>Real-time smoking detection for campus security: YOLOv8 + MediaPipe pose + ArcFace face recognition, running fully local on one PC with an NVIDIA card. No cloud, no subscription, no video leaving the campus.</sub>

[八步检测链路](#检测链路) · [实测性能](#实测性能) · [直接跑起来](#快速开始) · [已知限制](#已知限制)

![架构](docs/architecture.svg)

</div>

面向机房、走廊、卫生间入口等校园场景，用一台带 NVIDIA 显卡的普通 PC 即可部署。

---

## 目录

- [功能](#功能)
- [检测链路](#检测链路)
- [目录结构](#目录结构)
- [环境要求](#环境要求)
- [快速开始](#快速开始)
- [参数说明](#参数说明)
- [Web 接口](#web-接口)
- [训练模型](#训练模型)
- [实测性能](#实测性能)
- [和云端方案的不同](#和云端方案的不同)
- [已知限制](#已知限制)
- [隐私与合规](#隐私与合规)
- [更新记录](#更新记录)

---

## 功能

- **吸烟检测**：YOLOv8s 直接检测烟支目标作为触发信号；MediaPipe 姿态提供人体与嘴部位置，用于确认画面里确实有人，并参与烟框的空间关联
- **多人空间关联**：烟框必须落在某一张人脸的嘴部附近，避免路人经过时的背景误报
- **人脸识别**：InsightFace(ArcFace) 512 维特征比对，带相似度阈值与 top1−top2 差距双门槛；触发后 60 秒冷却，期间不重复告警
- **两种运行模式**：桌面窗口版（本地实时预览）与 Web 版（浏览器查看 MJPEG 画面 + 报警列表）
- **告警台账**：SQLite 永久留存，支持按日期区间、按人员检索，一键导出 Excel
- **断流自愈**：RTSP 掉线后读帧线程自动重连，网页画面不会定格

---

## 检测链路

1. 独立线程持续 `cap.read()`，只更新 `latest_frame` 与帧序号，任何检测都不会阻塞取流（这是不花屏的前提）
2. 检测循环取最新帧，先做 CLAHE 灰度增强提升逆光/暗光下的目标对比度
3. YOLOv8s 检出烟支候选框，先丢弃边长超过画面 1/3、面积超过画面 1/4 的大框（多为墙面、灯管、白衬衫衣领）
4. MediaPipe Pose 输出骨架关键点：骨架可见即认为画面里有人，同时给出嘴部像素坐标供空间关联使用（手—嘴距离 `pose_hit` 也一并算了，但当前没有参与最终判定，见「已知限制」）
5. 烟框中心必须落在任一人脸嘴部锚点半径 `max(w,h) × 0.18`（1280×720 下约 230 px）以内，否则丢弃
6. 判定条件为 `烟框命中 且 画面中有人`，其中"有人"= 姿态检出 **或** 人脸检出，任一条成立即可（避免侧身、半身、蹲姿姿态模型失效时整条链路全部失效）
7. 滑动窗口投票：Web 版 45 帧窗口内累计 18 帧命中即触发，等 1 秒让画面稳定后从帧缓冲挑最清晰的帧截图
8. 后台线程对最近 8 帧做多帧识别投票，取名次最高的姓名；若告警帧被手挡住脸，沿用 8 秒内的识别结果

---

## 目录结构

```
campus-smoking-detection/
├── main.py                     # 桌面版：窗口预览 + 检测 + 告警
├── web_app.py                  # Web 版：Flask + MJPEG 推流 + 报警列表 + 台账接口
├── alert_ledger.py             # 告警台账：SQLite 存取、检索、Excel 导出
├── config.py                   # 全部可调参数（摄像头地址从环境变量读取）
├── build_face_db_arcface.py    # 构建 ArcFace 人脸库（推荐）
├── build_face_db.py            # 构建 dlib 人脸库（备选路径）
├── train_smoke.py              # 训练 YOLOv8s 吸烟检测模型
├── make_test_video.py          # 生成测试视频，没有摄像头也能跑通
├── templates/index.html        # Web 前端（单文件，无外部依赖）
├── scripts/                    # 安装与启停脚本
├── docs/                       # 架构图、设计取舍、更新记录
├── models/                     # 权重放置目录（权重不入库，见 models/README.md）
└── face_db/                    # 人脸照片目录（不入库）
```

---

## 环境要求

| 项 | 要求 |
| --- | --- |
| 系统 | Windows 10/11（托盘蜂鸣与中文字体依赖 Windows；Linux 下会自动跳过蜂鸣） |
| Python | 3.10.x（mediapipe 与 insightface 对 3.11+ 兼容性较差） |
| 显卡 | 训练需要 NVIDIA 显卡（显存 ≥ 6 GB）；推理可纯 CPU 运行 |
| 摄像头 | 支持 RTSP 的海康/大华等网络摄像头，或任意 USB 摄像头 |

注意：`insightface` 默认走 `onnxruntime` 的 CPU Provider，**即使机器有 CUDA 也不会自动用 GPU**。实测单次 ArcFace 识别约 330~500 ms，这也是人脸识别必须独立线程 + 节流的原因。

---

## 快速开始

1. 安装依赖

   ```bat
   scripts\install.bat
   ```

   脚本会创建 `.venv`、安装依赖，并单独安装 dlib 预编译包（仅 `build_face_db.py` 需要，可跳过）。

2. 放模型权重

   把 `yolov8s-smoke.pt` 放进 `models/`。没有现成权重时，先按下文「训练模型」自行训练，或先跳过——缺权重会自动降级为纯姿态模式。

3. 配摄像头地址

   ```bat
   setx RTSP_URL "rtsp://用户名:密码@192.168.1.64:554/h264/ch1/main/av_stream?tcp"
   ```

   设完需要重开终端。也可以直接把地址写进 `config.py`，但注意别把密码提交进仓库。

4. 建人脸库（可选）

   ```bat
   python build_face_db_arcface.py
   ```

   照片按 `编号_姓名.jpg` 放入 `face_db/`，一人一张最清晰的正面照。没有照片库时系统照常检测吸烟，只是姓名全部显示"未知人员"。

5. 启动

   ```bat
   scripts\start_web.bat        :: 浏览器打开 http://127.0.0.1:5000
   scripts\start_desktop.bat    :: 本地窗口预览
   ```

没有摄像头时可以用测试源验证链路：

```bat
python main.py --camera 0              :: USB 摄像头
python main.py --video test.mp4        :: 本地视频（先跑 make_test_video.py 生成）
python main.py --mode pose             :: 纯姿态模式，不需要 YOLO 权重
python main.py --no-show               :: 无窗口压力测试
```

---

## 参数说明

全部参数集中在 `config.py`。

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `RTSP_URL` | 环境变量 | 摄像头主码流地址，建议用 `setx` 注入 |
| `SMOKE_CONF` | 0.30 | YOLO 置信度阈值，误报多就调高 |
| `HAND_MOUTH_DIST` | 0.07 | 手—嘴归一化距离，调小则更严格 |
| `MODEL_COMPLEXITY` | 0 | 姿态模型复杂度。调到 1/2 精度略升，CPU 耗时增加数倍，笔记本上会掉帧 |
| `ARC_SIM_THRESHOLD` | 0.35 | 余弦相似度阈值，越高越严格 |
| `ARC_MARGIN` | 0.05 | top1 与 top2 的差值下限，防"两个人都像"时乱认 |
| `ARC_DET_SIZE` | 1024 | 人脸检测分辨率。降到 640 只快约 12%，瓶颈在特征提取而非检测 |
| `COOLDOWN` | 60 | 告警冷却。桌面版按帧递减，Web 版按秒计时 |

Web 版另有几个参数写在 `web_app.py` 顶部，因为它们只影响网页侧的判定节奏：

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `WEB_WIN_FRAMES` | 45 | 判定窗口长度（帧） |
| `WEB_HIT_MIN` | 18 | 窗口内最少命中帧数，降低会更快触发但误报增多 |
| `ALERT_SETTLE_SEC` | 1.0 | 触发后延迟抓拍，避开低头点烟瞬间 |
| `SAMPLE_EVERY` | 8 | 帧缓冲采样间隔 |
| `FACE_ID_CACHE_SEC` | 3.0（在 `main.py`） | 同一画面 3 秒内不重复跑人脸识别 |

---

## Web 接口

| 接口 | 说明 |
| --- | --- |
| `GET /` | 监控页面 |
| `GET /video_feed` | MJPEG 视频流 |
| `GET /api/state` | 当前状态：是否吸烟、窗口计数、烟框/人脸框、检测帧率 |
| `GET /api/alerts?from=&to=&name=&limit=` | 按日期区间与人员检索台账 |
| `GET /api/names` | 人员名单及各自告警数，供前端下拉 |
| `GET /api/export?from=&to=&name=` | 按当前筛选条件导出 Excel |
| `GET /snapshot/<文件名>` | 告警截图原图 |

台账存在 `outputs/alerts.db`，表结构为 `alerts(id, ts, date, name, votes, image, source)`，只追加不自动清理。

---

## 训练模型

网上没有可直接使用的 YOLOv8s 吸烟检测权重，本项目的正式权重是自训练的。

1. 准备 YOLO 格式数据集，目录形如 `smoke_dataset/images/{train,val}`、`smoke_dataset/labels/{train,val}`，并写好 `data.yaml`
2. 训练（RTX 2060 约 1~2 小时）：

   ```bat
   python train_smoke.py --data smoke_dataset/data.yaml --epochs 60 --imgsz 640 --batch 8
   ```

3. 训练产物会复制到 `models/yolov8s-smoke.pt`，重启服务即生效

数据量参考：最低 300 张正样本可用，800~1000 张正样本 + 250~300 张负样本较稳，2000 张以上充分。**多样性比数量更重要**：覆盖 2~3 个人、3 档距离、3 种光照、正脸与侧脸。标注时框住整支烟的可见部分，不要只框烟头。

负样本建议专门采集容易误报的画面：白色灯管、白色衣领、白色水杯、插排、窗帘、投影幕布。

---

## 实测性能

测试机：RTX 2060 6GB，推理走 CPU Provider，1280×720 主码流。

| 指标 | 数值 |
| --- | --- |
| 推流帧率 | 24~25 fps（帧间隔中位 45.7 ms，p95 61.8 ms，无 >100 ms 停顿） |
| 无人场景检测帧率 | 平均 22.3 fps，最低 21.1 fps |
| 有人场景检测帧率 | 平均 19.9 fps，最低 16.5 fps（人脸识别抢 CPU 所致） |
| ArcFace 单次耗时 | 平均 374 ms，最大 497 ms（det_size=1024） |
| 人脸识别节流后 | 无人场景回升至 22.0 fps，与节流前持平无退化 |

"画面里有没有人"是最大变量。人脸识别不改线程调度就会被 ArcFace 拖到 16 帧，所以做了 3 秒节流。

---

## 和云端方案的不同

| | 云端 SaaS 方案 | 本项目 |
| --- | --- | --- |
| 数据去哪 | 监控画面上传到厂商服务器 | 全程本机，`face_db/` 与 `*.npy` 已 gitignore |
| 钱怎么花 | 按路数 / 按月订阅 | 一台已有显卡的 PC，零增量成本 |
| 机房宽带 | 每路都要占上行带宽 | 只跑局域网 RTSP，不出网 |
| 现场可调 | 阈值由厂商定 | `config.py` 里每一个阈值都能自己标定 |
| 出问题找谁 | 提工单 | 读 `docs/design-notes.md` 里写的取舍与踩坑 |

> 选本地方案的真实代价：模型要自己训、权重不进仓库、换场景要重新采数据。如果你只需要"有人看着"，云端方案周末就能上线。

---

## 已知限制

- **小目标与角度**：烟支在 1280×720 里通常只有 27~70 px，模型对侧身、半侧脸、烟被手半遮挡的角度召回明显下降。实测某些角度 YOLO 原始输出就是 0 框，属于训练数据覆盖不足，不是过滤规则的问题。解决办法是补采这些角度的正样本重训。
- **白色衣领类误报**：不加形状过滤时，白色衬衫衣领、白领口会被当成烟支。加回严格的宽高比过滤又会漏掉"手举竖直烟贴脸"的姿态，两者目前无法同时满足，默认选择偏召回。
- **人脸识别是软肋**：ArcFace 全 CPU 推理，2000 人库下单独一次 330~500 ms；分辨率越高越准但越慢，`ARC_DET_SIZE` 调到 640 只省 12%。
- **姿态模型失效场景**：侧身、蹲姿、被桌椅遮挡时 MediaPipe 检不出骨架。系统已用人脸检出做兜底，但如果人脸也没检出来，判定会退化为"画面无人"而漏检。
- **桌面版冷却按帧计**：`COOLDOWN=60` 在桌面版里是 60 帧（约 2.5 秒），在 Web 版里是 60 秒。两个版本行为不一致，需要统一时请改 `main.py` 的递减逻辑。
- **手—嘴距离阈值目前没有生效**：`HAND_MOUTH_DIST = 0.07` 算出了 `pose_hit`，但桌面版与 Web 版的最终判定都没有用它，实际条件是"YOLO 看到烟 + 画面里有人"。想更严格可以把它接进判定表达式，代价是手放下的瞬间（烟还叼在嘴里）会漏检。
- **仅 Windows 完整可用**：蜂鸣依赖 `winsound`，中文绘制依赖 `msyh.ttc`/`simhei.ttf`，代码里已做异常兜底但中文标签在其他平台可能显示为方块。

---

## 隐私与合规

本项目会处理人脸生物特征与监控画面，属于《个人信息保护法》中的敏感个人信息。**在校园内部署必须取得书面授权并在显著位置告知**，本项目仅作为技术方案提供，不承担合规责任。

实践建议：

- 人脸特征文件（`*.npy`）与人脸照片（`face_db/`）只留在本机，已加入 `.gitignore`，不要提交到任何仓库
- 对外演示时把姓名脱敏为"姓 + xx"，仅保留姓氏首字
- 告警截图包含人脸，导出或分享台账时注意只给表格、不给原图
- 台账默认永久留存，实际部署应按学校规定设置保存期限并提供删除通道

---

## 更新记录

见 [docs/CHANGELOG.md](docs/CHANGELOG.md)，设计取舍与踩坑过程见 [docs/design-notes.md](docs/design-notes.md)。

---

<div align="center">

**还做过的东西**

[寻烬工具箱](https://github.com/FreeDom-Fz/xunji-toolbox-flutter) · [树莓派农业监测](https://github.com/FreeDom-Fz/Raspberry-dome) · [个人博客](https://freedom-fz.github.io/personal-blog/) · [全部仓库](https://github.com/FreeDom-Fz?tab=repositories)

<sub>周玄 · 寻烬工作室 ｜ AGPL-3.0</sub>

</div>
