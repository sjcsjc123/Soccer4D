# 在 Chat 和 API 中复现足球场景

两种入口共用同一组复核图、提示词、JSON 校验、关节与球轨迹拟合器和导出程序。选择入口时，先确定要保留哪些判断。

| 目标 | 入口参数 | 是否请求模型 |
| --- | --- | --- |
| 原样复现已确认的场景 | `--review-bundle` 加原始帧目录 | 否，读取已保存的解并验证输出 |
| 保留复核结论，重新做数值拟合 | `--review-bundle` 加 `--refit-review` | 否，设备和库版本可能引入数值差异 |
| 只更新旧场地，保留已拟合动作与轨迹 | `--review-bundle` 加 `--refresh-pitch` | 否，重新导出并生成复核图 |
| 对已有初版重新看图和修正 | `--review-base` 加新的输出目录 | Chat 看图或 API 调用多模态模型 |
| 从新素材开始完整重建 | Chat 使用 Skill，API 加 `--visual-review` | 需要规划和视觉复核 |

## 复现这次迪马利亚片段

在项目根目录运行。原片为 `000001.jpg` 至 `000878.jpg`，50 fps。去除广告牌并更新草皮后的结果在 `outputs/di_maria_clean_pitch_v2`。复现包在 `outputs/di_maria_clean_pitch_v2/review_bundle`，包含初版、相机、原始姿态预测、规划、可见球心与估计段、遮挡前后关系、分队、关节目标、已拟合参数和校验清单。

### Chat 提示词

> 请按 soccer-3d-reconstruction 使用 outputs/di_maria_clean_pitch_v2/review_bundle 和原始帧目录 data/worldcup/ARG_FRA_2022_Di_Maria_frames，原样复现第 1–878 帧、50 fps 的已复核结果。输出到新目录，检查 15 项校验，启动本地网页预览。

Chat 实际执行以下命令。API 命令可单独运行。两者都用新目录，防止覆盖已有版本。

```bash
export PYTHONPATH=.
P=python
D=data/worldcup/ARG_FRA_2022_Di_Maria_frames
B=outputs/di_maria_clean_pitch_v2/review_bundle
"$P" -m soccer_recon.reconstruction.run_visual_review \
  --review-bundle "$B" --images-dir "$D" --frame-start 1 --frame-end 878 --fps 50 \
  --work-dir outputs/di_maria_chat_replay
```

### API 入口

```bash
PYTHONPATH=. python \
  -m soccer_recon.reconstruction.run_api_reconstruction \
  --review-bundle outputs/di_maria_clean_pitch_v2/review_bundle \
  --images-dir data/worldcup/ARG_FRA_2022_Di_Maria_frames \
  --frame-start 1 --frame-end 878 --fps 50 --work-dir outputs/di_maria_api_replay
```

此路径在读取模型配置前就进入复现流程，无需 API Key。若要从已有初版恢复，可用 `--review-base 初版目录` 代替 `--images-dir`。否则程序会在输出目录旁创建带 `_initial` 后缀的初版。源帧、初版文件、证据和拟合参数按 SHA-256 校验。帧号、帧率或文件内容不符时会报错。

### 如何验收

打开输出目录中的 `review_run.json`，确认 `different_files` 为空、`checked_files` 各项为真。此片默认校验 15 个文件，覆盖相机、球员与球轨迹、动画、草皮贴图、GLB、外观、5 套球衣和复核记录。网页缓存时间戳、打包时间与日志不计入场景校验。API 入口的 `api_usage.json` 应有空的 `api_calls`。保留默认 GLB 导出才能执行全部 15 项检查。

本次 878 帧中有 845 帧使用球心观测、33 帧估计球位，拟合使用了 1,427 个可见关节目标。近似球位和单目纵深仍有不确定性。文件一致性验证的是复现程度，独立三维精度需要另行评测。

```bash
python3 -m http.server 8743 --bind 127.0.0.1 --directory outputs/di_maria_api_replay/web
```

浏览器访问 [本地预览](http://127.0.0.1:8743/)。如果命令运行在远程机器，可转发对应端口，或在复现命令加 `--export-offline-html`，下载 `web/offline_replay.html` 直接打开。离线页包含渲染与原画，GLB 另存。

## 旧场地升级

新建场景的网页、离线 HTML 和 GLB 均不生成广告牌。草皮仅使用对齐到场地平面的草地像素，遮挡和白线位置由附近草皮补齐。白线、球门和球网由渲染器绘制。复核时对照 `comparison.jpg` 下方的草皮边缘和原机位渲染，检查固定人影、重复边线或图标残留。

使用[Skill 中的场地更新命令](../.agents/skills/soccer-3d-reconstruction/SKILL.md#select-the-requested-run)升级含旧草皮的复现包。两个入口均支持 `--refresh-pitch`，它与 `--refit-review` 互斥。需要保存好的拟合解、原始 JPG 和本地 WebGL2 复核环境。升级会跳过旧包里发生变化的 `data.json`、`scene.glb` 和 `pitch_rgb.jpg`，核验其余参考文件，并创建新的复现包。再用新包原样复现即可校验全部新文件。对带旧广告牌的复现包使用 `--refit-review` 时，会同步升级场地并重新生成复核图，场地相关文件会与旧包存在差异。只有原样重放旧包时，历史 GLB 才会保留原有几何以匹配旧校验值。

## 新片段如何复用同一套流程

### Chat 提示词

> 请按 soccer-3d-reconstruction 重建「素材路径」第 N–M 帧，帧率 F。按窗口对比原图、预测骨架和原机位渲染，复核足球、球衣、身份、动作和触球前后关系。完成两轮视觉复核，保存可复现包并启动预览。

Chat 按 [Skill](../.agents/skills/soccer-3d-reconstruction/SKILL.md) 先生成初版，再执行共享入口。下面的 `W` 指向初版，`V` 指向新目录。

```bash
W=outputs/recon_example
V=outputs/recon_example_reviewed
PYTHONPATH=. python \
  -m soccer_recon.reconstruction.run_visual_review --review-base "$W" --work-dir "$V"
```

Chat 助手负责读 `$V/review_requests/pending.json`，逐窗查看 `system.txt`、`prompt.txt` 和四张对比图，写入各自的 `reply.json` 后重复同一条命令。必要时请求 `detail_frames`，再看补图。每次恢复都会沿用已验证的答复。只有助手实际对照后确认无需调整时才写 `{}`。有待处理列表时，复核仍在进行中。

### API 自动执行

沿用 [API 配置](GUIDE.md)，将 `PROFILE` 和素材范围换成自己的值。下面示范对同一素材重新规划和看图，会使用配置的多模态服务并产生相应费用。

```bash
P=python
PROFILE=gpt-4.1
W=outputs/di_maria_new_api
PYTHONPATH=. "$P" -m soccer_recon.reconstruction.run_api_reconstruction \
  --model-name "$PROFILE" --images-dir data/worldcup/ARG_FRA_2022_Di_Maria_frames \
  --frame-start 1 --frame-end 878 --fps 50 --work-dir "$W" \
  --visual-review --review-window 60 --review-rounds 2 --review-steps 260
```

默认每 60 帧一个复核窗口，至多两轮。878 帧共 15 窗，两轮基础复核 30 次请求，另计初版规划、条件物理复查、补图和格式重试。使用 `--no-reflection` 只跳过初版的条件物理复查。为保留现有 API 命令的费用行为，从原素材运行须显式加 `--visual-review`。使用 `--provider mock` 只验证程序，不具备看图纠错能力。

若在视觉复核期间断连，保留初版、已保存的回复和相同复核参数，用下面的命令继续。手头只有初版时也可将 `--review-base` 指向该目录，并给 `--work-dir` 一个新的目录。

```bash
PYTHONPATH=. "$P" -m soccer_recon.reconstruction.run_api_reconstruction \
  --model-name "$PROFILE" --review-base "$W/initial" --work-dir "$W" \
  --review-window 60 --review-rounds 2 --review-steps 260
```

### 每轮实际检查什么

1. 每个窗口用原机位真实 WebGL 渲染抽样对照原帧，逐帧提供球区裁剪，补充球员身份对照和关节放大图。需要看清更多动作时可在回复中指定补图帧。
2. 以源帧号和初版球员 ID 记录可见球心、触球部位、遮挡顺序和换人或换队证据。看不清的球可结合前后速度、触球、重力飞行与反弹估计，保留估计标记。真实出画和镜头跳切分开处理。
3. 将原始预测网格的旋转映射到相同骨架，保持骨长，根据可见关节、轮廓、地面和触球条件调整动作。球衣与身份按本片证据修正。个别帧、球队配色和特殊动作都保存在本片记录中。
4. 合并窗口证据，从同一初版拟合。下一轮对比修订后的渲染，可新增、更新或撤销判断。最后输出抽样验收图和数值报告。达到轮次上限仍有新增修改时，应检查最后一轮的验收图，保留未解问题。

共享 [提示词与校验](../soccer_recon/reconstruction/review_schema.py)、[对照图生成](../soccer_recon/reconstruction/review_images.py)、[调度](../soccer_recon/reconstruction/run_visual_review.py) 和 [求解器](../soccer_recon/reconstruction/visual_review.py) 都位于仓库中。重新询问模型可能得到不同判断，实际效果还受模型视觉能力和原图清晰度影响。需要精确重放时保留本次证据和拟合解。

## 保存与迁移

- 新片复核结束后自动生成 `工作目录/review_bundle/`，可用 `--freeze-review 路径` 指定目的地。每次新复核使用独立目录。保留原始 JPG 目录或初版的完整 `raw_jsons`，视频输入应保留解码出的对应帧。包里的网页压缩图片不能替代原帧。
- `review_requests/` 保存逐窗材料和答复，`review_run.json` 记录每轮变化，`qa/` 保存对照图，`web/visual_review.json` 保存最终证据。API 调用统计见 `api_usage.json`。用 `sha256sum -c prediction_lock.sha256` 在输出目录检查已锁定文件。
- 复现需要本仓库对应版本和 soccer Python 环境。重新看图还需要 Playwright、Chromium 和 WebGL2。可通过 `SOCCER_PLAYWRIGHT_NODE`、`SOCCER_PLAYWRIGHT_PACKAGE`、`SOCCER_CHROMIUM_EXECUTABLE` 指定路径。重新拟合需要项目的 SMPL-X 资源，默认设备为 `cuda:0`。
- 工作区的 `outputs/` 和 `data/` 不随 Git 保存。迁移本例时保留 `outputs/di_maria_clean_pitch_v2/web/review_bundle.zip`、本仓库对应版本和原始 JPG。将 ZIP 解压到单独目录，使用其中的 `review_bundle/` 作为 `--review-bundle`。之前的 `outputs/di_maria_repro_bundle` 对应较早的拟合结果，保留原有 14 项校验。
