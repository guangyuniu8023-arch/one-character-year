# 动效模式与声明式 JSON 接口

每个 `scenes[i]` 对应一个汉字段落。画布坐标系固定为 **1080 × 1080 单字局部画布**（常态字心 `[510, 510]`），仅 `dot_path` 默认使用 **1080 × 1920 屏幕坐标**（除非指定 `"space": "glyph"`）。

---

## 一、通用段落字段

| 字段 | 类型 | 默认值 | 说明 |
| :--- | :--- | :--- | :--- |
| `char` | `string` | **必填** | 本段核心汉字（1 个字） |
| `mode` | `string` | `"window"` | 动效模式：7 种基础模式 + 4 种笔画互动模式 + `"compose"`（见下文） |
| `color` | `string` | `"blue"` | 调色板名（`blue`、`brick`、`violet`、`teal`、`amber`、`berry`、`pink`、`green`、`purple`、`brown`、`snow`）或 `#rrggbb`；`snow` 自动配松绿底色 `#a8b4ac` |
| `bg` | `string` | `"#fff3e1"` | 可选自定义纸面底色（需保证左上黑色年份对比度） |
| `lead` | `number` | `0.54` | 认字停留秒数，也是第一次点击/展开的起点 |
| `tail` | `number` | 自动 | 照片结束后的收尾秒数（有 `word` 默认 `2.65`，末章 `1.44`，其余 `0.72`） |
| `hold` | `bool` | `false` | 设为 `true` 时保持展开状态直到切场 |
| `word` | `string` | — | 收尾追加第二个字自然成词（如「暖」→「年」） |
| `secondColor` | `string` | `"berry"` | 第二个字的颜色 |
| `nextYear` | `bool` | `false` | 仅当用户明确要求跨年时设为 `true`，在末段收尾翻年（如 `2026 → 2027`）；**切勿为了开启此项而把 `year` 倒推成 `2025`** |
| `note` | `string` | — | 可选底部打字机短注释（仅用于用户明确保留的短梗） |
| `shutter` | `bool` | `false` | 设为 `true` 时每次切图配真实单反双快门声 |
| `cues` | `[sec, type][]` | 自动 | 自定义交互音时刻表，如 `[[0.54, "swish"], [1.88, "tap"]]`（取代自动音效） |
| `inspect` | `number[]` | — | 额外追加到 `qa_keyframes.jpg` 的段内采样秒数，不影响成片 |
| `shots` | `object[]` | **必填** | 镜头数组，每项含 `id`（或 `src`）、`sec`（>0）、可选 `focus: [fx, fy, zoom]`（默认 `[0.5, 0.5, 1.0]`）、`month: 1..12\|null`、`cut: true\|"person"\|"object"\|"path.png"`、`place: [x, bottom_y, w, rad]`、`backdrop: {id, focus}` |
| `runner` | `object` | — | 独立抠图主体（如 `{"id": 2, "cut": true}`），用于 `path`、`compress_reveal`、`split_lift`、`stroke_pin` 等 |

> **跨平台离线自动抠图**：任意 `shot` 或 `runner` 只要填 `"cut": true`（智能人像+物体融合）、`"cut": "person"`（人像精抠）或 `"cut": "object"`（萌宠/物体精抠），渲染器会自动用内置开源 ONNX 模型完成离线抠图并紧裁轮廓，无需任何外部工具或 macOS 环境。也可直接传透明 PNG 相对路径（如 `"cut": "work_ocy/cat.png"`）。

---

## 二、7 种基础模式（100% 复刻原作）

| `mode` | 专用参数 | 适用场景 |
| :--- | :--- | :--- |
| `window` | `rect: [x,y,w,h] \| "auto"`、`axis: "x" \| "y" \| "cut"` | 字内有明显留白/字腔可撑开画框 |
| `iris` | `rect: [x,y,w,h] \| "auto"`（正方形） | 圆形物体、瞳孔、路灯、太阳、特写焦点 |
| `open` | `gap: 400`、`split_x: 510 \| "auto"`、`axis` | **主力字中展开**：左右结构或均衡汉字向两侧推开，大片照片在字正中间展开 |
| `turn` | `direction: 1 \| -1`、`axis` | 字旋转 90° 上移，下方展开宽幅横图风景/合影 |
| `actor` | `place: [x, bottom_y, w, rad] \| "auto"`、`from: [x,y]`、`arc: 180`（需 `shot.cut: true`） | 人物/宠物/物体带弧线跃入并稳稳落在笔画上 |
| `path` | `route: [[x,y], ...] \| "auto"`、`width: 180`、`runner: {id, cut:true}`、可选 `rect` 背景窗、`hop: 12` | 主体沿横画/曲线行走、奔跑、攀爬、滑行 |
| `ink` | 可选 `shot.backdrop`、`shot.cut: true`、`place` | 风景/大氛围画面在笔画墨色内部圆形晕开，可选叠加前景抠图主体 |

---

## 三、4 种高阶笔画互动模式（零代码复刻原作精品案例）

### 1. `split_lift`（**主力字中上下展开**：如样片「攀」 / [examples/dian.json](../examples/dian.json)「点」）
将汉字沿 `split_y`（`0..1080` 或 `"auto"`）水平劈开，照片在汉字正中间展开：
- **默认对称上下展开（省略 `rect` 与 `bulb`）**：上半字上移 `lift_top`（默认 `215`），下半字下沉 `lift_bottom`（默认 `215`），照片从劈开的中缝上下无缝拉开（不遮挡上下笔画，正中舒展展示）；
- **固定底托 + 句号点亮模式（传入 `rect` 或 `bulb`）**：如「点」，`lift_top`（默认 `240`）、`lift_bottom`（默认 `0`）、`rect` 相框、`border`（默认 `23`）、`bulb: [u, v]` + `contact` 让句号飞向亮点并触发径向切图与金色波纹（`ripple_color` 默认 `"#ffb751"`）；
- `runner` + `runner_start` + `runner_place: [x, y, w, rad]`：可选在缝隙合拢时弹出抠图主体踩上笔画（如「攀」）。

### 2. `tilt_level`（如 [examples/ping.json](../examples/ping.json)「平」）
测出倾斜照片里同一条屋檐/地平线的两点 `line`，让汉字顶部横画先随照片一起歪斜，再带着照片一起转正，底下笔画作为水平参照！
- `line`: `[u1, v1, u2, v2]` 照片中倾斜直线上的两个归一化点（如 `[0.19, 0.40, 0.81, 0.60]`）
- `split_y`: 顶横下沿纵坐标（如 `194` 或 `"auto"`）；`pivot`: 旋转中心（如 `[510, 114]`）
- `shift_y`（`135`）、`lower_drop`（`70`）、`upper_lift`（`302`）、`rect`（`[10, -287, 1000, 590]`）、`fix_start`（`1.34`）、`fix_end`（`1.95`）

### 3. `compress_reveal`（如 [examples/kun.json](../examples/kun.json)「困」）
保持外框（如「口」）不动，将内部部件向上或向下压缩收拢，在腾出的空间里拉出相框，并支持抠图主体从外框顶沿探出！
- `inner_rect`: 内部部件区域 `[x, y, w, h]` 或 `"auto"`（如「困」里「木」的区域 `[189, 208, 641, 598]`）
- `compress_h`: 最大压缩高度（默认 `inner_rect[3] * 0.585`，如 `350`）
- `direction`: `"up"`（向上压缩，底部开窗）或 `"down"`（向下压缩，顶部开窗）
- `runner` + `runner_start` + `runner_dur` + `runner_place: [x, y, w, rad]`：先画主体再画字，实现爪子/头部刚好趴在笔画上沿的效果
- `dot_path`: 可配 `{"target": "arc_up", "up": [2.32, 3.16], "down": [3.92, 4.63]}` 让句号弧线飞上再落回

### 4. `stroke_pin`（如样片「滑」/ 笔画接续与拉伸）
支持整字倾斜、局部笔画无变形拉伸（`stretch`）、将照片真实物体两点等比对齐到笔画（`pin`），以及抠图主体沿倾斜笔画滑行！
- `tilt`: 整字倾斜弧度（如 `0.22` 将横画变成雪道），`pivot`: `[510, 510]`
- `stretch_xs` / `stretch_ys`: `[[原坐标, g=0时目标, g=1时目标], ...]`（成对移动笔画两侧以保持粗细不变）
- `pin_src`: `[u1, v1, u2, v2]` + `pin_dst`: `[x1, y1, x2, y2]`（支持表达式字符串）+ 可选 `pin_clip`
- `runner` + `route` + `width` + `runner_rotate`：让主体沿倾斜笔画滑出或翻转

---

## 四、自由声明式 `layers` 与 `dot_path` 引擎（完全替代手写 `paint(v)`）

当上述 11 种模式仍不足以表达你的特定创意时，设 `"mode": "compose"` 并编写 `"layers": [...]`（也可给任意内置模式附加 `before_layers` / `after_layers`）。所有数值字段均支持纯数学安全表达式（可用变量：`t, g, u, local, progress, change, hit, enter, i, join, lead, endTime, duration, pi`；可用函数：`ease(x,a,b), back(x), clamp(x), mix(a,b,p), sin, cos, atan2, hypot, abs, exp, min, max`）。

支持的图层 `type`：
- `glyph` / `glyph_part`（`src: [sx,sy,sw,sh]`, `dst: [x,y,w,h]`）/ `glyph_stretch`（`xs`, `ys`）
- `photo`（`shot: 0|"current"|"prev"`, `rect`, `zoom`）/ `reel`（`rect`）/ `pin`（`shot`, `src_pts`, `dst_pts`）
- `cut`（`shot: "runner"|"current"|0`, `x`, `bottom`, `width`, `angle`）
- `box`（`rect`, `color: "paper"|"scene"|hex`）/ `ring`（`x`, `y`, `r`, `color`, `line`）/ `stamp` / `pointer` / `label` / `mode` / `group`（`children`）
- 每个图层均可附带 `when`（条件表达式）、`at: [x,y,scale,rot]`、`translate: [tx,ty]`、`clip_rect: [x,y,w,h]`、`clip_circle: [cx,cy,r]`、`alpha`。

`dot_path` 支持三种写法：
1. **飞向照片某一点**：`{"target": "photo_point", "shot": 0, "uv": [0.71, 0.43], "rect": [105, 230, 810, 420], "t_in": [1.23, 1.88], "t_out": [2.02, 2.66], "arc": 110, "min_scale": 0.64}`
2. **弧线上飞再回落**：`{"target": "arc_up", "up": [2.32, 3.16], "down": [3.92, 4.63], "dx": -614, "dy": -1018}`
3. **自由轨迹表达式**：`{"x": "976 - 200 * g", "y": "1247 - 180 * sin(g * pi)", "scale": 1}`（默认 1080×1920 屏幕坐标，加 `"space": "glyph"` 自动按 `screen()` 转换）。

完整 JSON 案例可直接参考 [examples/ping.json](../examples/ping.json)、[examples/dian.json](../examples/dian.json)、[examples/kun.json](../examples/kun.json)。
