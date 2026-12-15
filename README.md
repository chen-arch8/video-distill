# video-distill — 本地视频链接蒸馏器

把一条视频链接（抖音 / B站 / 本地文件）蒸馏成一份紧凑的、带时间戳的
Markdown + 关键帧。给 AI agent 读的：读这份材料代替看原视频，省大量
上下文。转写和 OCR 在本地运行，不用 API key，不花钱；但抖音/B站
取材要走第三方网络接口，Whisper 模型首次运行也要联网下载（见已知限制）。

## 它做什么

1. **取材**：抖音走公开解析接口拿直链下载原片；B站走 bili-cli 拿
   信息、字幕和关键帧（不下载原片）。
2. **转写**：本地 faster-whisper（tiny 模型，CPU int8）转出带时间戳、
   带词级置信度的对白。低置信段会被标记，绝不悄悄改成「看起来对」
   的假引文。
3. **字幕 OCR 纠错**：tiny 模型中文同音字错误多、还会丢掉短促的
   开头句，而这类视频的台词都烧录在画面里。所以再跑一层
   RapidOCR（PP-OCRv4，CPU）识别烧录字幕，保守地一一配对修正
   转写，配不上的字幕行作为补录找回丢掉的台词。
4. **关键帧**：场景切换 + 均匀采样抽帧，每张带 `[MM:SS]`。
5. **产物**：`distill.md`（紧凑正文，读这个）+ `index.json`
   （机器可读：分段 / 关键帧 / 未覆盖区间 / OCR 修正记录）+
   `keyframes/*.jpg`。文末附 token 节省估算（口径写明在文件里）。

实测（单样本）：一条 B站视频约省 92% 上下文，短视频节省率明显更低；
抖音带字幕视频 18 段对白里 15 段经 OCR 修正后与原画面逐帧对上。

## 安装

需要 Python 3.10+、ffmpeg（含 ffprobe）、curl。启动时会先预检依赖，
缺什么一次性列清，不会跑到一半才崩；OCR 依赖缺失只警告并跳过 OCR。

```bash
pip install faster-whisper rapidocr-onnxruntime numpy
```

B站路径另外需要 [bili-cli](https://github.com/kukemc/bilibili-cli)
（命令名 `bili`，或用环境变量指定路径，见下）。

## 用法

```bash
python3 distill.py <抖音链接 | B站链接/BV号 | 本地视频文件> [--out 目录] [--no-ocr] [--max-frames N]
```

产物默认写到当前目录下 `output/`（目录名带链接/路径哈希，不同视频不串片）。
`--max-frames N` 取值 >=0，0 表示不要关键帧、只要转写。

## 配置（环境变量，都有默认值）

| 变量 | 默认 | 说明 |
|---|---|---|
| `VIDEO_DISTILL_WHISPER_MODEL` | `tiny` | faster-whisper 模型名或本地模型目录；想要更准可换 `small`/`medium` |
| `VIDEO_DISTILL_WHISPER_PY` | 当前 Python | 装了 faster-whisper 的 Python 路径（独立 venv 时用） |
| `VIDEO_DISTILL_OCR_PY` | 当前 Python | 装了 rapidocr-onnxruntime 的 Python 路径 |
| `VIDEO_DISTILL_BILI` | `bili` | bili-cli 命令路径 |
| `VIDEO_DISTILL_LAYZZ_HELPER` | （空） | 可选的抖音解析 helper 脚本；不设就直接走 shineyear 接口 |
| `VIDEO_DISTILL_OUT` | `./output` | 默认输出根目录 |

## 已知限制

- **长视频慢**：OCR 采样按时长稀释、覆盖全片（产物里会写明覆盖区间
  和采样步长），但 20 分钟以上的视频仍可能跑很久。超时上限随
  时长缩放，转写失败也会保留关键帧等部分产物并标注缺口；仍建议
  长视频先 `--no-ocr`，或只蒸馏需要的片段。
- **Whisper 模型首次下载**：默认 `tiny` 模型首次运行要从 HuggingFace
  联网下载约 75MB，无网环境请预先下载模型目录并用
  `VIDEO_DISTILL_WHISPER_MODEL` 指向它。
- **tiny 模型同音字多**：没有烧录字幕的视频，OCR 帮不上忙，
  转写只能当大意参考，数字和专有名词要回原片核对。换大模型
  （`VIDEO_DISTILL_WHISPER_MODEL=small`）可明显改善，代价是慢。
- **B站无字幕视频**：B站路径不下载原片，没有原生/AI 字幕的
  视频只有关键帧、没有转写。
- **抖音解析接口是第三方的**：layzz / shineyear 都是公开接口，
  可能限额或失效（失败时会报两条路由各自的原因）。本地文件不依赖
  任何接口；无音频视频可正常蒸馏（关键帧 + 字幕 OCR），纯音频
  文件会明确报错。
- **并发**：不要两个进程共用同一个 `--out` 目录，产物会互相覆盖；
  各用各的输出目录。
- OCR 只认大号居中字幕（画面上 1/4 或下 3/10 区域），背景招牌
  等小字会被滤掉——这是故意的，错改比不改更糟。

## 许可

MIT
