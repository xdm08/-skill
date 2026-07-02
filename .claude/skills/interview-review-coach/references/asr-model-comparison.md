# ASR（语音转文字）模型选型指南

> 适用于：面试录音转写，中文场景优先
> 更新日期：2026-07-01

## 1. 当前使用方案

| 项目 | 值 |
|---|---|
| 引擎 | MiMo-V2.5-ASR（云端 API） |
| API 地址 | `https://token-plan-cn.xiaomimimo.com/v1` |
| 模型 | `mimo-v2.5-asr` |
| 调用方式 | OpenAI 兼容接口（chat/completions + input_audio） |
| 音频处理 | PyAV 降采样 16kHz 单声道 + 2 分钟切片 + base64 |
| 依赖 | openai、av（PyAV）、numpy |
| 环境变量 | `MIMO_API_KEY`（在项目根目录 `.env` 中配置） |

**已知限制**：
- 依赖云端 API，需要网络和 API Key
- 每片 base64 上限 10MB，超大文件需调整切片时长
- 片段间隔 3s 防限流，429 错误自动重试（最多 3 次）
- 无时间戳输出（纯文本），Q&A 分段从文本内容推断

## 2. 方案对比（历史参考）

| 方案 | 中文准确度 | 速度 | 依赖 | 适用场景 |
|---|---|---|---|---|
| **MiMo-V2.5-ASR（当前）** | ⭐⭐⭐⭐⭐ | 云端 | openai, PyAV | **当前首选，跨平台** |
| SenseVoiceSmall (MLX) | ⭐⭐⭐⭐⭐ | 18x 实时 | mlx-audio | Apple Silicon 本地推理 |
| whisper-medium (MLX) | ⭐⭐⭐ | 快 | mlx-whisper | 多语言备选 |
| FunASR Paraformer | ⭐⭐⭐⭐⭐ | 170x 实时 | PyTorch | 工业级，需说话人分离时 |

## 3. 历史方案记录

### SenseVoiceSmall（MLX 版）— 曾用方案

- **HuggingFace**: `mlx-community/SenseVoiceSmall`
- **来源**: 阿里巴巴通义实验室
- **优势**: mlx-audio 原生支持，中文准确度极高，支持语言/情感/事件检测
- **劣势**: 仅 Apple Silicon，需安装 mlx-audio

### whisper-medium（MLX 版）— 最初方案

- **HuggingFace**: `mlx-community/whisper-medium`
- **劣势**: 中文口语转写错字较多（如「PRD」→「pid」），标点不准确

## 4. 当前工作流

```bash
# Step 1: 转写（脚本自动处理格式转换和切片）
python3 scripts/transcribe.py "面试素材/recording.m4a"

# Step 2: 输出
# → 面试素材/recording.txt（纯文本，句号后自动换行）
# → 临时 chunk 文件自动清理

# 可选参数
python3 scripts/transcribe.py audio.m4a --language zh --output output.txt --chunk 2
```

### 大文件处理建议

对于 >60 分钟的音频：
- 调大切片时长：`--chunk 5`（每片 5 分钟）
- 或手动用 ffmpeg 预切片后分别转写
- 结果文本自然拼接即可（无时间戳依赖）

## 5. 代理问题解决方案

如果 API 请求被代理阻断：

```bash
# 方案 A: 临时禁用代理
NO_PROXY="token-plan-cn.xiaomimimo.com" python3 scripts/transcribe.py audio.m4a

# 方案 B: 在 .env 中配置
NO_PROXY=token-plan-cn.xiaomimimo.com
```

## 6. 来源与参考

- [MiMo ASR](https://mimo.xiaomi.com) — 小米 MiMo 语音识别
- [FunASR GitHub](https://github.com/modelscope/FunASR) — 阿里巴巴通义实验室
- [mlx-audio GitHub](https://github.com/Blaizzy/mlx-audio) — Apple Silicon 音频库
- [SenseVoice 对比](https://whispernotes.app/blog/sensevoice-fastest-cjk-transcription) — 中文 ASR 基准
