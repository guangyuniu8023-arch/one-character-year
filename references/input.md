# 输入与沙箱运行契约

## 宿主工具与路径映射

严格按宿主真实提供的 Tool Schema 传参，不在沙箱内编写临时脚本、临时 JSON 文件或命令适配器。

| 步骤 | 宿主工具与调用准则 |
| :--- | :--- |
| **1. 投放原图** | `sandbox_upload_files`：将用户原图投放到 `/workspace`（如 `"work_ocy/p1.jpg"`），后续一律使用返回的沙箱相对路径。无需单独运行导入或抠图工具。 |
| **2. 投放 Skill 包** | `sandbox_upload_skills`：将完整 `one-character-year` Skill 包投放到当前沙箱，获取包路径。包目录只读零写入。 |
| **3. 可选看字形** | `sandbox_exec_command`：仅当需要精确测量陌生复杂汉字的笔画坐标时，传 `"stage":"glyphs","chars":"滑攀"`，再私下读取 `qa.glyphs_relative_path` 与 stdout `glyph_metrics`。常规任务直接进入第 4 步。 |
| **4. 单命令合成** | `sandbox_exec_command`：`cwd` 设为 `"."`（即 `/workspace`），执行唯一固定 `python3` 命令，一步产出 `outputs/final.mp4`、`work/qa_keyframes.jpg` 与 `report.json`。 |
| **5. 私下看图质检** | `sandbox_download_files`：**仅传 `file_paths`**（填入 `qa.keyframes_relative_path`），**省略 `publish_file_paths`**，在内部核查每一幕的字形、裁切与动作落点。 |
| **6. 发布唯一成片** | `sandbox_download_files`：将 `artifact.relative_path`（`<out>/outputs/final.mp4`）**同时填入 `file_paths` 和 `publish_file_paths`**，等待发布终态成功；禁止用 `send_markdown_card` 发视频。 |

---

## 唯一固定命令与 Shell 转义

```text
python3 '<包路径>/scripts/render.py' --out '<工作区内本次输出目录>' --config-json '<本次分镜 JSON 对象>'
```

- 工作目录固定为 `/workspace`（`cwd: "."`）；所有输入照片与 `--out` 均使用相对工作区路径，禁止 `..` 与绝对路径。
- Bash 外层用单引号包裹 `--config-json` 参数；JSON 内部统一双引号；若文案含英文单引号 `'`，在 Shell 单引号内写作 `'\''`。
- 每次重跑请使用全新 `--out` 子目录（如 `ocy_run_01`、`ocy_run_02`）。

---

## 顶层 `--config-json` 字段总览

| 字段 | 必填 | 类型 | 默认值 | 说明 |
| :--- | :---: | :--- | :--- | :--- |
| `year` | 否 | `int` | `2026` | 左上角与封面大字展示的年份。**用户未指定年份时直接省略（脚本默认 `2026`）或显式填 `2026`，严禁自行脑补写成 `2025`** |
| `photos` | 推荐 | `string[]` | `[]` | 工作区相对路径数组，按 1-based 编号（`id: 1` 对应 `photos[0]`）；也可省略并直接在每个 `shot` 写 `"src": "work_ocy/p1.jpg"` |
| `album` | 可选 | `string` | — | 若照片位于同一文件夹，可直接传相对目录路径，按自然序读取顶层图片为 `id: 1..N` |
| `cover` | 可选 | `object` | — | 开场封面：`{"color": "blue", "sec": 2.0, "shots": [{"id": 1}, {"id": 2}]}` |
| `scenes` | **是** | `object[]` | — | 按播放顺序排列的单字段落数组（详见 [动效与 JSON 接口](motion.md)） |
| `music` | 否 | `string\|false` | `"original"` | 省略或 `"original"` 使用随包 78s 原版配乐（超长自动节拍循环）；`false` / `"sfx"` 仅保留拟物交互音；`"mute"` 完全静音；或传自定义已授权音频相对路径 |
| `gain` | 否 | `number` | 原版 `1.0` / 自选 `0.38` | 配乐音量倍率 |
| `fps` | 否 | `int` | `30` | 成片帧率（默认 `30`，`stage: "draft"` 自动为 `15`） |
| `stage` | 否 | `string` | `"final"` | `"final"`（默认，输出 1080×1920 MP4 + QA 分镜图）、`"draft"`（540×960 15fps 预览）、`"proof"`（仅分镜图）、`"structure"`（仅去装饰结构图）、`"compare"`（多方案并排试镜图）、`"glyphs"`（输出 `glyphs.png` 与精确笔画指标） |
| `part` | 否 | `int\|string` | — | 可选单章预览过滤器（`0` 为封面，`1..N` 为章节序号，或填单个汉字） |
| `chars` | 仅 `glyphs` | `string\|string[]` | — | `stage: "glyphs"` 时要查看坐标网格的候选汉字（如 `"滑海攀困"`） |
| `no_qa` | 否 | `bool` | `false` | 设为 `true` 时跳过生成 `qa_keyframes.jpg` |

---

## `stdout` 单 JSON 状态机

脚本将运行日志输出到 `stderr`，`stdout` 仅返回唯一 JSON：

- **`status: "success"`（退出码 `0`）**：
  - `artifact.relative_path`：最终成片路径（`<out>/outputs/final.mp4`），**唯一允许对外发布的文件**；
  - `qa.keyframes_relative_path`：分镜质检图路径（`<out>/work/qa_keyframes.jpg`），**仅供私下质检，严禁发布**；
  - `checks`：`external_network_urls: 0`、`offline_only: true`、`ffmpeg_decode_verified: true`、`font_bundled: true`、`cutouts_generated`。
- **`status: "failed"`（退出码 `1`）**：
  - `error.code` / `error.message` / `error.remedy`：常见错误码包括 `INVALID_CONFIG`、`MISSING_PHOTO`、`UNREADABLE_PHOTO`、`INVALID_MODE`、`INVALID_MONTH`、`ENCODE_FAILED`。按明确提示修正 JSON 后最多重跑 1 次。
