# 单字。年度。（`one-character-year` · 端内离线 Python 固定脚本版）

将个人照片剪成 **1080 × 1920 · 30 fps · H.264 BT.709 + 224k AAC** 竖屏动态汉字年度回顾短片（MP4）。改编自开源项目 [`Joey-1122/one-character-year`](https://github.com/Joey-1122/one-character-year)，在**保持零画质、零动效、零音质劣化**的前提下，全面重构为符合端内纯 CPU Linux 沙箱规范的单命令固定脚本 Skill。

## 端内合规改造亮点

- **零 Node.js / 零 npm 联网 / 零 macOS 依赖**：纯 Python（`Pillow` + `NumPy` + 可选 `opencv-python-headless` + `ffmpeg`），无 GPU 亦可高速直出。
- **全资源随包离线自包含（单文件均 < 8.5 MB）**：
  - `assets/fonts/NotoSansSC-Black.otf`（8.45 MB，SIL OFL 1.1）：全简体中文特粗静态字体（方角锐利无圆角失真），彻底告别容器缺字体崩溃。
  - `assets/year.m4a`（2.47 MB，256k AAC 48 kHz 立体声）：由原版 78 秒无损音轨透明转码，体积缩小 8 倍，兼容所有 FFmpeg 构建，保留超长片 32s 节拍对齐循环与半正弦淡出。
  - `assets/models/pphumanseg.onnx`（5.88 MB）+ `u2netp.onnx`（4.36 MB，均 Apache-2.0）：取代 macOS 独占的 `cut.swift`，纯 CPU 走 `cv2.dnn` 或 `onnxruntime` 自动抠图（无 OpenCV 时仍可回退纯 NumPy 显著性抠图）。
- **零画质劣化引擎**：
  - 精确 3×3 仿射变换栈与亚像素抗锯齿裁剪（支持旋转矩形与圆形裁剪）；
  - 解析有向距离场（SDF）抗锯齿圆环（空心句号、点击波纹、圆窗与全屏换场圆）；
  - 4× 超采样抗锯齿拟物光标与原版同种子（`seed=719`）LCG 纸面颗粒；
  - 48 kHz 逐样本复刻原版点击/快门/打字/转场拟物音效。
- **单命令纯 JSON 驱动，不写临时代码**：
  - 完整支持原版 7 大模式（`window`/`iris`/`open`/`turn`/`actor`/`path`/`ink`）+ 4 种高阶笔画互动模式（`split_lift`/`tilt_level`/`compress_reveal`/`stroke_pin`）+ 安全纯数学表达式声明式 `layers` / `dot_path` 自由编排；
  - 日志全走 `stderr`，`stdout` 仅输出单条结构化 JSON 状态机；Skill 包只读挂载零写入。

## 快速开始

```bash
python3 '.agents/skills/one-character-year/scripts/render.py' \
  --out 'output/ocy_demo' \
  --config-json '{"year":2026,"photos":["p1.jpg","p2.jpg"],"scenes":[{"char":"暖","color":"amber","mode":"ink","word":"年","nextYear":true,"shots":[{"id":1,"sec":1.8},{"id":2,"sec":1.8}]}]}'
```

更多说明见 [SKILL.md](SKILL.md)、[references/input.md](references/input.md) 与 [references/motion.md](references/motion.md)。
