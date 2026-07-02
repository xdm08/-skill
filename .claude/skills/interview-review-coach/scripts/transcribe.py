"""
语音转文字脚本 - 使用 MiMo-V2.5-ASR API
支持 m4a/mp3/wav 格式，自动拆分音频片段处理
使用 PyAV 进行音频解码，无需安装 ffmpeg
"""

import os
import sys
import time
import base64
import json
import argparse
from pathlib import Path

# 尝试加载 .env 文件
def load_dotenv(env_path=".env"):
    """简单的 .env 文件加载器，无需额外依赖"""
    env_file = Path(__file__).parent / env_path
    if env_file.exists():
        with open(env_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    key, value = line.split("=", 1)
                    key = key.strip()
                    value = value.strip().strip('"').strip("'")
                    if key and key not in os.environ:
                        os.environ[key] = value

# 加载 .env
load_dotenv()

# ==================== 配置 ====================
API_BASE_URL = "https://token-plan-cn.xiaomimimo.com/v1"
MODEL = "mimo-v2.5-asr"
MAX_BASE64_SIZE = 10 * 1024 * 1024  # 10MB
TARGET_SAMPLE_RATE = 16000  # 语音识别用 16kHz 足够
CHUNK_DURATION = 2 * 60  # 每片 2 分钟（16kHz mono 约 3.8MB，base64 后约 5MB）

# ==================== PyAV 音频处理 ====================

def check_pyav():
    """检查 PyAV 是否可用"""
    try:
        import av
        return True
    except ImportError:
        return False

def get_audio_info(audio_path):
    """使用 PyAV 获取音频信息"""
    import av
    container = av.open(str(audio_path))
    stream = next(s for s in container.streams if s.type == 'audio')
    duration = float(stream.duration * stream.time_base) if stream.duration else None
    sample_rate = stream.rate
    container.close()
    return duration, sample_rate

def split_audio_to_chunks(audio_path, chunk_duration_sec=CHUNK_DURATION):
    """
    使用 PyAV 将音频拆分为多个 wav 片段
    降采样到 16kHz 单声道以减小文件大小
    返回: [(chunk_path, chunk_index, start_sec, end_sec), ...]
    """
    import av
    import numpy as np

    audio_path = Path(audio_path)
    output_dir = audio_path.parent / f"{audio_path.stem}_chunks"
    output_dir.mkdir(exist_ok=True)

    # 使用 PyAV 的 resampler 降采样到 16kHz 单声道
    resampler = av.AudioResampler(
        format='s16',
        layout='mono',
        rate=TARGET_SAMPLE_RATE
    )

    # 读取整个音频并降采样
    container = av.open(str(audio_path))
    print("  读取并降采样音频数据...")
    all_audio_frames = []

    for frame in container.decode(audio=0):
        # 重采样到 16kHz 单声道
        resampled_frames = resampler.resample(frame)
        for resampled in resampled_frames:
            arr = resampled.to_ndarray()
            all_audio_frames.append(arr)

    # 刷新 resampler
    resampled_frames = resampler.resample(None)
    for resampled in resampled_frames:
        arr = resampled.to_ndarray()
        all_audio_frames.append(arr)

    container.close()

    if not all_audio_frames:
        print("❌ 无法读取音频数据")
        sys.exit(1)

    # 合并所有帧（单声道，shape = (1, samples)）
    all_audio = np.concatenate(all_audio_frames, axis=1)
    sample_rate = TARGET_SAMPLE_RATE

    # 计算总样本数和每片样本数
    total_samples = all_audio.shape[1]
    samples_per_chunk = int(chunk_duration_sec * sample_rate)

    print(f"  采样率: {sample_rate} Hz (已降采样)")
    print(f"  声道: 单声道")
    print(f"  总样本数: {total_samples}")
    print(f"  每片样本数: {samples_per_chunk}")

    # 拆分并保存为 wav
    chunks_info = []
    chunk_index = 0
    start_sample = 0

    while start_sample < total_samples:
        end_sample = min(start_sample + samples_per_chunk, total_samples)
        chunk_audio = all_audio[:, start_sample:end_sample]

        # 保存为 wav 文件
        chunk_path = output_dir / f"chunk_{chunk_index:03d}.wav"

        # 使用 PyAV 写入 wav
        out_container = av.open(str(chunk_path), mode='w')
        out_stream = out_container.add_stream('pcm_s16le', rate=sample_rate)
        out_stream.layout = 'mono'

        # float32 -> int16 转换
        if chunk_audio.dtype == np.float32 or chunk_audio.dtype == np.float64:
            chunk_audio = (chunk_audio * 32767).clip(-32768, 32767).astype(np.int16)

        frame = av.AudioFrame.from_ndarray(chunk_audio, format='s16', layout='mono')
        frame.rate = sample_rate
        frame.pts = 0

        for packet in out_stream.encode(frame):
            out_container.mux(packet)
        for packet in out_stream.encode():
            out_container.mux(packet)

        out_container.close()

        start_sec = start_sample / sample_rate
        end_sec = end_sample / sample_rate
        chunks_info.append((str(chunk_path), chunk_index, start_sec, end_sec))

        file_size_mb = chunk_path.stat().st_size / 1024 / 1024
        print(f"  片段 {chunk_index}: {start_sec:.0f}s - {end_sec:.0f}s ({file_size_mb:.1f} MB)")

        start_sample = end_sample
        chunk_index += 1

    return chunks_info

def encode_audio_base64(audio_path):
    """将音频文件编码为 base64"""
    with open(audio_path, "rb") as f:
        audio_bytes = f.read()
    return base64.b64encode(audio_bytes).decode("utf-8")

def get_mime_type(audio_path):
    """获取音频文件的 MIME 类型"""
    ext = Path(audio_path).suffix.lower()
    mime_map = {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".m4a": "audio/mp4",
    }
    return mime_map.get(ext, "audio/mpeg")

def call_asr_api(audio_base64, mime_type, language="zh"):
    """调用 MiMo ASR API（单个片段），支持重试"""
    try:
        from openai import OpenAI
        from openai import APIStatusError

        api_key = os.environ.get("MIMO_API_KEY")
        if not api_key:
            print("❌ 错误: 未设置 MIMO_API_KEY")
            print("  请在 .env 文件中设置: MIMO_API_KEY=your_api_key_here")
            sys.exit(1)

        client = OpenAI(api_key=api_key, base_url=API_BASE_URL)

        max_retries = 3
        for attempt in range(max_retries):
            try:
                completion = client.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "input_audio",
                                    "input_audio": {
                                        "data": f"data:{mime_type};base64,{audio_base64}"
                                    }
                                }
                            ]
                        }
                    ],
                    extra_body={
                        "asr_options": {
                            "language": language
                        }
                    }
                )
                return completion.choices[0].message.content
            except APIStatusError as e:
                if e.status_code == 402:
                    print(f"❌ 账户余额不足，请充值后重试")
                    print(f"  充值地址: https://mimo.xiaomi.com")
                    sys.exit(1)
                elif e.status_code == 429:
                    wait = 5 * (attempt + 1)
                    print(f"     ⚠️ 请求过于频繁，等待 {wait} 秒后重试 ({attempt + 1}/{max_retries})...")
                    time.sleep(wait)
                    continue
                else:
                    raise
        print("❌ 重试次数已用完")
        return None

    except ImportError:
        return call_asr_api_urllib(audio_base64, mime_type, language)

def call_asr_api_urllib(audio_base64, mime_type, language="zh"):
    """使用 urllib 调用 API（备用方案），支持重试"""
    import urllib.request
    import urllib.error

    api_key = os.environ.get("MIMO_API_KEY")
    if not api_key:
        print("❌ 错误: 未设置 MIMO_API_KEY")
        print("  请在 .env 文件中设置: MIMO_API_KEY=your_api_key_here")
        sys.exit(1)

    url = f"{API_BASE_URL}/chat/completions"

    payload = json.dumps({
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_audio",
                        "input_audio": {
                            "data": f"data:{mime_type};base64,{audio_base64}"
                        }
                    }
                ]
            }
        ],
        "asr_options": {
            "language": language
        }
    })

    headers = {
        "api-key": api_key,
        "Content-Type": "application/json"
    }

    max_retries = 3
    for attempt in range(max_retries):
        req = urllib.request.Request(url, data=payload.encode("utf-8"), headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=120) as response:
                result = json.loads(response.read().decode("utf-8"))
                return result["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            error_body = e.read().decode("utf-8")
            if e.code == 402:
                print(f"❌ 账户余额不足，请充值后重试")
                print(f"  充值地址: https://mimo.xiaomi.com")
                sys.exit(1)
            elif e.code == 429:
                wait = 5 * (attempt + 1)
                print(f"     ⚠️ 请求过于频繁，等待 {wait} 秒后重试 ({attempt + 1}/{max_retries})...")
                time.sleep(wait)
                continue
            else:
                print(f"❌ API 调用失败: {e.code}")
                print(f"  错误信息: {error_body}")
                return None
    print("❌ 重试次数已用完")
    return None

def process_chunks(chunks_info, language="zh"):
    """
    逐片调用 ASR API，返回合并结果
    """
    results = []
    total = len(chunks_info)

    for chunk_path, chunk_index, start_sec, end_sec in chunks_info:
        # 片段间延迟，避免触发限流
        if chunk_index > 0:
            print(f"     ⏳ 等待 3 秒...")
            time.sleep(3)

        print(f"\n  📤 处理片段 {chunk_index + 1}/{total} ({start_sec:.0f}s - {end_sec:.0f}s)")

        # 编码
        audio_base64 = encode_audio_base64(chunk_path)
        base64_size_mb = len(audio_base64) / 1024 / 1024
        print(f"     Base64 大小: {base64_size_mb:.1f} MB")

        if len(audio_base64) > MAX_BASE64_SIZE:
            print(f"     ⚠️ 片段过大，跳过")
            results.append(f"[片段 {chunk_index + 1} 过大，无法处理]")
            continue

        # 调用 API
        mime_type = get_mime_type(chunk_path)
        result = call_asr_api(audio_base64, mime_type, language)

        if result:
            print(f"     ✅ 转写成功 ({len(result)} 字)")
            results.append(result)
        else:
            print(f"     ❌ 转写失败")
            results.append(f"[片段 {chunk_index + 1} 转写失败]")

    return results

def cleanup_chunks(chunks_info):
    """清理临时文件"""
    for chunk_path, _, _, _ in chunks_info:
        path = Path(chunk_path)
        if path.exists():
            path.unlink()
    # 删除临时目录
    if chunks_info:
        chunk_dir = Path(chunks_info[0][0]).parent
        if chunk_dir.exists() and not any(chunk_dir.iterdir()):
            chunk_dir.rmdir()

def main():
    parser = argparse.ArgumentParser(description="语音转文字 - MiMo ASR")
    default_audio = next(Path(".").glob("*.m4a"), None)
    parser.add_argument("audio", nargs="?", default=str(default_audio) if default_audio else None,
                        help="音频文件路径 (默认: 当前目录第一个 .m4a 文件)")
    parser.add_argument("--language", "-l", default="zh",
                        choices=["zh", "en", "auto"],
                        help="语言 (默认: zh)")
    parser.add_argument("--output", "-o", help="输出文件路径 (默认: 与输入同名 .txt)")
    parser.add_argument("--env", default=".env", help=".env 文件路径 (默认: .env)")
    parser.add_argument("--chunk", type=int, default=2,
                        help="每片时长（分钟，默认: 2）")

    args = parser.parse_args()

    # 加载指定的 .env 文件
    if args.env != ".env":
        load_dotenv(args.env)

    if args.audio is None:
        print("❌ 错误: 当前目录未找到 .m4a 文件，请指定音频文件路径")
        sys.exit(1)

    audio_path = Path(args.audio)
    if not audio_path.exists():
        print(f"❌ 错误: 文件不存在: {audio_path}")
        sys.exit(1)

    # 输出文件路径
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = audio_path.parent / f"{audio_path.stem}.txt"

    print("=" * 50)
    print("🎤 语音转文字 - MiMo ASR")
    print("=" * 50)
    print(f"输入文件: {audio_path}")
    print(f"输出文件: {output_path}")
    print(f"语言: {args.language}")
    print(f"每片时长: {args.chunk} 分钟")
    print()

    # 检查 PyAV
    if not check_pyav():
        print("❌ 错误: 需要安装 PyAV 库")
        print("  pip install av")
        sys.exit(1)

    # 1. 获取音频信息
    print("📁 步骤 1: 分析音频")
    try:
        duration, sample_rate = get_audio_info(audio_path)
        print(f"  时长: {duration:.1f} 秒 ({duration/60:.1f} 分钟)")
        print(f"  采样率: {sample_rate} Hz")
    except Exception as e:
        print(f"  ⚠️ 无法获取音频信息: {e}")
        duration = None
    print()

    # 2. 拆分音频
    print("✂️ 步骤 2: 拆分音频片段")
    chunk_duration_sec = args.chunk * 60
    chunks_info = split_audio_to_chunks(audio_path, chunk_duration_sec)
    print(f"  共 {len(chunks_info)} 个片段")
    print()

    # 3. 逐片转写
    print("🌐 步骤 3: 调用 ASR API 转写")
    results = process_chunks(chunks_info, args.language)
    print()

    # 4. 合并结果
    print("📝 步骤 4: 合并转写结果")

    def format_chunk(text):
        """在句子结束标点后插入换行，让文本更易读"""
        import re
        # 在中文句号、问号、感叹号后面加换行
        text = re.sub(r'([。！？])', r'\1\n', text)
        # 去掉多余空行
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()

    results = [format_chunk(r) for r in results]
    final_text = "\n\n".join(results)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(final_text)
    print(f"  ✅ 转写结果已保存到: {output_path}")
    print()

    # 5. 清理临时文件
    print("🗑️ 步骤 5: 清理临时文件")
    cleanup_chunks(chunks_info)
    print("  ✅ 已清理")
    print()

    # 显示结果预览
    print("=" * 50)
    print("📝 转写结果预览:")
    print("-" * 50)
    preview = final_text[:500] + ("..." if len(final_text) > 500 else "")
    print(preview)
    print("=" * 50)

if __name__ == "__main__":
    main()
