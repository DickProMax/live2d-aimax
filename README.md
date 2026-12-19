# Live2D AIMax

用本机 Cubism 编辑器操作模型副本，并用独立命令检查图层重组、补绘范围、动作露底和关键形插值。各命令使用本地文件。

## 安装和测试

在仓库根目录使用 Python 3.11 或更高版本。以下 PowerShell 命令使用 uv 管理环境。

```powershell
uv venv --python 3.12
uv pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -q
```

测试使用合成图层、临时工程和隔离的 MCP 服务。下面的 `python` 指已安装本项目的解释器。

## Cubism 控制

将 MCP 客户端的 stdio 启动命令设为本仓库下 `.venv\Scripts\aimax-cubism.exe` 的绝对路径。也可用 `python -m cubism_private`。

| 用途 | Windows 默认位置 | 环境变量 |
| --- | --- | --- |
| 受管工程 | `D:\AIwork\aimax_projects` | `AIMAX_WORKSPACE` 可限定为其中的子目录 |
| 编辑器 | `D:\app\Live2D Cubism 5.3` | `AIMAX_CUBISM_ROOT` |
| Turboism | `D:\AIwork\live2d-ai-factory-runtime\tools\turboism\portable` | `AIMAX_TURBOISM_ROOT` |
| 写入前的磁盘备份 | `D:\AIwork\Live2D_Cubism_Backups` | 固定目录 |

先执行 `cubism_status`，用 `cubism_launch` 打开工作区的 CMO3，确认 `cubism_inspect_model` 返回 `managed: true`。选定网格后调用 `cubism_read_mesh`，使用返回的标识和快照执行 `cubism_bind_axis` 或 `cubism_write_keyform`。每次修改后重新读网格，调用 `cubism_preview` 检查姿态，再用 `cubism_save` 保存到 `mcp-edits` 工作副本。PSD 首次导入需要在编辑器中另存为 CMO3。

## 本地检查

各检查器输出 JSON。退出码 0 表示通过，1 表示发现问题或仍有未判定项，2 表示参数错误或输入无效。图层检查把清单和文件错误归入退出码 1。

| 命令 | 输入和结果 |
| --- | --- |
| `python -m layer_acceptance --plan plan.json --source ref.png --mask mask.png --bundle layers` | 用非空二值掩码比较同尺寸 RGBA 图层与原图，核对摘要、顺序和重组误差。 |
| `python -m occlusion_plan --neutral hair.png --region skin.png --pose left hair-left.png --out masks` | 以二值灰度图限定皮肤范围。输出新目录中的 `left.png`、`union.png` 和 `report.json`。可重复传入 `--pose`。 |
| `python -m motion_acceptance sweep.json` | 对每帧的顶点检查翻转和压缩，把 `masks/left.png` 作为 `required_mask` 与单独渲染的 `support_rgba` 底层对比。 |
| `python -m pose_response checks.json` | 在固定机位的 RGBA 图像对中，检查指定矩形内发生变化的像素数。 |
| `python -m cell_review grid.json` | 输入 `meshId`、`rest`、`triangles` 和九份含 `parameters` 与 `vertices` 的 `poses`。按局部双线性插值筛查两轴相邻关键形之间的折返风险。实际形变还需查看编辑器渲染。 |

本地图层任务的 `plan.json` 示例

```json
{"job_id":"head","layer_ids":["skin","hair"],"max_error":1,"require_a100":false}
```

`layers/manifest.json` 包含相同的 `job_id`、非空 `session_id`、原图的 `source_sha256` 和从底至顶排列的 `layers`。每层提供 `id`、包内相对 PNG 路径 `path` 及 `sha256`。旧计划省略 `require_a100` 时继续核对清单的 `observed_gpu` 型号。更多输入样例见 [图层](tests/test_layer_acceptance.py)、[动作](tests/test_motion_acceptance.py)、[参数响应](tests/test_pose_response.py) 和 [九宫格](tests/test_cell_review.py) 测试。
