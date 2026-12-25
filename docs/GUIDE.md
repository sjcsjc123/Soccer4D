# 单目 3D 足球比赛场景重建固定方案（Chat 对话版 + API 自动版）

Chat 和 API 共享标定、计划校验、分段合并、物理解算、姿态修正和导出代码。使用 [Skill 操作手册](../.agents/skills/soccer-3d-reconstruction/SKILL.md) 查看完整命令和输入规则。

需要复现已确认的场景、从断点继续或重新看图时，参见[视觉复核与复现指南](VISUAL_REVIEW.md)。两种入口均可用 `--review-bundle` 跳过模型调用，按文件校验结果。

## 一、两种方式的共同约定

| 阶段 | 输入与判断 | 可检查的结果 |
| --- | --- | --- |
| 预处理 | 原图或已有推理结果，白线中心、静态镜头 k1 和亚像素球心 | `vlm_pack/pack_meta.json` 中的 `refine_summary.method1` |
| 视觉规划 | 每窗四张拼图及 `llm_brief.json`，使用源帧号 | 单窗 `vlm_plan.json` 或多窗 `vlm_plan_chunk_XX.json` |
| 物理检查 | 被动运动至少 8 帧且首末时间差至少 0.36 秒，分别求解相邻弹跳 | 拒绝原因、射线二次拟合结果、重投影误差与疑似错误贴地 |
| 初版物理复查 | 用相关原窗口拼图与简报检查物理段，API 最多追加一次请求 | 有修改时保留 `vlm_plan_before_review.json` |
| 初版动画和网页 | 共享双参考球轨迹、SMPL-X 骨架与球衣材质 | `web/`、`qa/` 及 `reconstruct_summary.json` |
| 原画与渲染复核 | 鉴别可见球心与遮挡，检查球衣和身份，从预测姿态拟合可见关节，再对照新渲染 | `review_requests/`、`review_run.json`、`review_bundle/`、最终 `web/` |

**帧号与分窗**　按闭区间处理。默认 4.5 秒均衡分窗，重叠 1 秒。两个入口都可指定 `--max-chunk-s 6 --chunk-overlap-s 1 --fixed-chunks`，25 fps 下每窗 150 帧，向前移动 125 帧，最后一窗按剩余长度截断。重叠区按核心帧归属去重。起始源帧对应网页 0 秒。

**标定与缓存**　用未参与拟合的图像分区校验静态相机。完整支持集和留出集的白线均方根误差都需改善至少 3%，同时限制边缘退化并检查镜头可逆性。证据不足时保留针孔模型。API 的 `--reuse-preprocess` 校验输入目录、帧范围、帧率、分窗和相机缓存。旧版标定会重新计算，`--force-refine` 优先。移动镜头沿用针孔与光流传播。

**足球**　遇到 `flag_rejected` 时，查看 `reject_reason` 和 `ray_fallback`。没有有效物理解的段保留空值。若前后有可信触球且间隔有明确空中运动记录，双参考求解会连续处理起脚至接球，出画仍然隐藏。仅对已接受的拟合用 `trust_scale` 控制权重。 `allow_lateral_spin` 限制物理解的权重，不估算旋转速度。

**滚地证据**　当较可信的检测在约 0.32 秒以上持续给出至少 0.9 米的高度先验，检查是否有贴地阴影、衰减弹跳或接应球员的脚下触球。视觉上仍有歧义时设置 `uncertain_height_ranges`，同时解除对应的 `straight` 物理解和 `ground_roll_ranges`。明确解除约束的帧使用单参考求解器的高度权重，保留已确认的触球、弹地与相邻运动约束。单独的高先验只触发复查。

**球员**　每个球员 ID 可对应多个动作。使用 `event_frame` 定位触球，`start/end` 指定持续区间。明确脚侧、球位可达时，局部修正髋、膝、踝并保持支撑脚和骨盆。胸部转向通过脊柱调整。 `mesh_trust=1` 保持原姿态。 `role` 可明确标注门将或裁判。查看 `player_pose_summary[].mesh_stats.pose_events` 中的影响帧数、球心与脚尖距离和跳过原因。

## 二、Chat 对话重建

在新对话中指定 `soccer-3d-reconstruction`、输入、源帧区间、帧率和预览要求。需要手动执行时，按[工作区 Skill](../.agents/skills/soccer-3d-reconstruction/SKILL.md)准备每窗计划，再执行以下命令。单窗用 `--plan "$W/vlm_plan.json"` 替换 `--merge-chunks`。

```bash
export PYTHONPATH=.
P=python
W=outputs/recon_example
"$P" -m soccer_recon.reconstruction.stage_reconstruct --work-dir "$W" --fps 25 --merge-chunks --fitg-check
"$P" -m soccer_recon.reconstruction.stage_reconstruct --work-dir "$W" --fps 25 --plan "$W/vlm_plan.json"
```

如有复查意见，在第二条命令加 `--reflection-reply "$W/review.json"`。例如复查确认某个报警区间内缺乏贴地证据时，可写 `{"uncertain_height_ranges":[[100,112]]}`。复查只放开报告中有冲突的帧。移动触地时刻限 3 帧，若导致相邻弧段被意外删除，保留原始分段。

Chat 在生成初版后继续执行 [Skill 第 5 步](../.agents/skills/soccer-3d-reconstruction/SKILL.md)。助手逐窗读取四张对照图和提示词，给出本片的复核结论，核对再次渲染的结果，并保留复现包。

## 三、方式二：通过多模态大模型 API 全自动批处理执行

统一入口为[run_api_reconstruction.py](../soccer_recon/reconstruction/run_api_reconstruction.py)（纯 `requests` 实现，零额外 SDK 依赖，原生支持 OpenAI、各类 OpenAI 兼容接口、Google Gemini、Anthropic Claude 与本地离线 `mock` 验证）。

下列示例演示初版调用。需要完整视觉复核时，在命令末尾追加 `--visual-review`。默认每 60 帧一窗，最多两轮，每窗每轮 1 次多模态请求，补图和格式重试另计。已有初版可用 `--review-base 初版目录 --work-dir 新目录` 直接进入视觉复核。

### 1. OpenAI API（GPT-4.1 / GPT-4o / o4-mini）
```bash
export OPENAI_API_KEY="sk-..."
PYTHONPATH=. python -m soccer_recon.reconstruction.run_api_reconstruction \
  --raw-dir data/self/segments/validation/broadcast_m02_s0037 \
  --frame-start 81369 --frame-end 81505 --fps 50.0 \
  --work-dir outputs/api_recon_m02_s0037 \
  --provider openai --model gpt-4.1 --overview-detail low --zoom-detail high
```

### 2. 国产多模态 / 自部署 vLLM（Qwen2.5-VL / Qwen-VL-Max / SiliconFlow / OpenRouter 等 OpenAI 兼容接口）
```bash
export OPENAI_API_KEY="sk-..."
PYTHONPATH=. python -m soccer_recon.reconstruction.run_api_reconstruction \
  --video /path/to/match.mp4 --frame-start 100 --frame-end 200 --fps 25.0 \
  --work-dir outputs/api_recon_custom \
  --provider openai --base-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
  --model qwen-vl-max-latest
```

### 3. Google Gemini API（Gemini 2.5 Pro / Flash）
```bash
export GEMINI_API_KEY="<YOUR_GEMINI_API_KEY>"
PYTHONPATH=. python -m soccer_recon.reconstruction.run_api_reconstruction \
  --images-dir data/sample_frames/cam1 \
  --frame-start 1192 --frame-end 1266 --fps 25.0 \
  --issia-ball-height-dir outputs/soccer_yolo/ball_height/issia_soccer/clean_temporal_fresh25_hybrid \
  --work-dir outputs/api_recon_issia_cam1 \
  --provider gemini --model gemini-2.5-pro
```

### 4. Anthropic Claude API
```bash
export ANTHROPIC_API_KEY="sk-ant-..."
PYTHONPATH=. python -m soccer_recon.reconstruction.run_api_reconstruction \
  --raw-dir outputs/reconstruction_issia_cam1_1192_1266/raw_jsons \
  --fps 25.0 --work-dir outputs/api_recon_claude \
  --provider anthropic --model claude-sonnet-4-20250514
```

### 5. 零成本本地联调测试（`--provider mock`）
```bash
PYTHONPATH=. python -m soccer_recon.reconstruction.run_api_reconstruction \
  --raw-dir outputs/reconstruction_issia_cam1_1192_1266/raw_jsons \
  --fps 25.0 --work-dir outputs/test_pipeline_mock --provider mock
```

---

## 四、输出目录标准结构

每次重建在独立目录中写入结果。
```text
outputs/recon_<CLIP>/
├── raw_jsons/          # 逐帧 JSON (含 camera_refined, ball.uv_subpixel, ball_physics) + 图片软链
├── vlm_pack/           # 省 token 视觉包: 4 张拼图 + llm_brief.json + pack_meta.json
├── vlm_plan.json       # VLM 输出的标准化规划 (触球/弹地/Fit-g被动段/跳过段/球衣色)
├── api_usage.json      # (API 模式) 精确 prompt/completion token 统计与耗时
├── reconstruct_summary.json
├── qa/qa_verify.jpg    # 四联快速验收图 (XY, Z(t), 两帧重投影)
└── web/                # 完整独立的方案二 PBR WebGL2 交互网页 (`python3 -m http.server`)
```


两个入口均可选 `--export-offline-html` 和 `--render-videos`。离线页携带本次导出的 GLB，`--no-glb` 会隐藏对应下载入口。原机位网页与原机位视频统一使用径向投影。标准 glTF 相机保留针孔模型。

## 五、验收

- 核对每个窗口首帧、原图与回放时间，查看 `qa/qa_verify.jpg`、`qa/qa_pose_mesh.jpg` 和网页中的“深度待核”提示。
- `depth_review` 汇总画面内两种解相差至少 3 米、物理拒绝、飞行回退和贴地冲突等情况。差值用于排查单目歧义，不能当作真值误差。像素重投影低也无法证明三维准确。
- 锁定结果后再读 GT。按相同绝对帧号和画面内有效标注比较，报告覆盖率和配对帧数。使用 `web/tracks.csv` 的状态或 `data.json` 中的 `ballVisible` 过滤画外外推值。将事后指定剔除帧单列。球员框底距离是代理指标，关节准确性需要独立姿态真值。
- 运行 `python -m unittest discover -s tests -v` 执行回归。浏览器像素和下载测试需要 Playwright 与 Chromium。
