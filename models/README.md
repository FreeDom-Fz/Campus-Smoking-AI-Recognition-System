# 模型权重目录

权重文件体积较大（几十 MB），不放进 Git 仓库，请自行放置或通过 GitHub Releases 分发。

## 需要的文件

| 文件名 | 说明 |
| --- | --- |
| `yolov8s-smoke.pt` | 吸烟检测主权重，`config.MODEL_PATH` 默认指向它 |

放入本目录后重启服务即生效。缺少该文件时系统会自动降级为纯姿态模式（无 YOLO 判烟），仍可运行但只做"手在嘴边"的粗判。

## 获取方式

1. **自己训练**（推荐，可控）：见根目录 README 的「训练模型」章节，`python train_smoke.py --data smoke_dataset/data.yaml --epochs 60`
2. **先跑通链路**：不放假权重也能启动，用 `python main.py --mode pose` 验证摄像头、姿态、人脸识别、台账是否正常

## 注意

- 换权重只需改 `config.MODEL_PATH`，不用改代码
- 如果推理很慢，先确认 `torch` 是不是装成了 CPU 版：`python -c "import torch; print(torch.cuda.is_available())"`
- 这里的 `.pt` 文件已被 `.gitignore` 排除，`git add .` 不会误提交