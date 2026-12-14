"""下載 YouTube 影片（720p）並產生英文逐字稿 (.srt)，給「看片學單字」使用。

用法：
    python get_video.py <YouTube 網址> [<網址2> ...]

流程：
  1. 用 yt-dlp 下載 720p（沒有就取最接近的較低畫質）的 mp4。
  2. 先抓 YouTube 上的人工英文字幕，轉成 .srt。
  3. 如果影片沒有人工英文字幕，或加上 --whisper，就用 faster-whisper 在本機語音辨識產生 .srt。

  4. 用 translate_srt.py 翻成繁體中文，另存中英雙語的 .en-zh.srt（加 --no-zh 可略過）。

產生的檔案在 ./videos/ 裡：同一個檔名的 .mp4、.srt（英文）和 .en-zh.srt（中英雙語）。
在網站上用「電腦裡的影片檔」選 .mp4，再用字幕的「上傳檔案」選 .en-zh.srt 即可。

需要先安裝：
    pip install -U yt-dlp faster-whisper "av<16"
中文翻譯另外需要：pip install -U transformers sentencepiece sacremoses torch opencc-python-reimplemented
有 NVIDIA 顯示卡想加速語音辨識的話再加裝：pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
以及 ffmpeg（Windows: winget install ffmpeg；Mac: brew install ffmpeg）。

請只下載你有權保存的影片（例如自己的影片、創用 CC 授權，或作者允許下載的內容），並遵守 YouTube 服務條款。
"""
import argparse
import glob
import os
import subprocess
import sys

OUT = os.path.join(os.getcwd(), "videos")


def download(url, use_whisper):
    os.makedirs(OUT, exist_ok=True)
    tpl = os.path.join(OUT, "%(title).100B [%(id)s].%(ext)s")
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "-f", "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]/b[height<=720]",
        "--merge-output-format", "mp4",
        "-o", tpl,
        "--print", "after_move:filepath",
        "--no-simulate", "--progress",
    ]
    if not use_whisper:
        # 只取人工字幕；YouTube 自動字幕時間重疊、斷句很亂，不如用語音辨識
        cmd += ["--write-subs", "--sub-langs", "en.*,en",
                "--convert-subs", "srt"]
    cmd.append(url)
    print(">", " ".join(cmd))
    p = subprocess.run(cmd, stdout=subprocess.PIPE, text=True)
    if p.returncode != 0:
        print("下載失敗：", url)
        return None
    mp4 = p.stdout.strip().splitlines()[-1]
    base = os.path.splitext(mp4)[0]
    target = base + ".srt"

    if not use_whisper:
        subs = sorted(glob.glob(glob.escape(base) + ".en*.srt"), key=len)
        if subs:
            os.replace(subs[0], target)
            for extra in subs[1:]:
                os.remove(extra)
            print("✓ 使用 YouTube 字幕：", target)
            return target
        print("這部影片沒有人工英文字幕，改用語音辨識…")
    return transcribe(mp4, target)


def ts(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def add_cuda_dlls():
    """Windows：把 pip 裝的 NVIDIA 程式庫（nvidia-cublas-cu12、nvidia-cudnn-cu12）加進 DLL 搜尋路徑。"""
    if os.name != "nt":
        return
    for sub in ("cublas", "cudnn"):
        for base in sys.path:
            d = os.path.join(base, "nvidia", sub, "bin")
            if os.path.isdir(d):
                os.add_dll_directory(d)
                os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")


def transcribe(mp4, target):
    add_cuda_dlls()
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print("請先安裝：pip install faster-whisper")
        return None
    size = os.environ.get("WHISPER_MODEL", "small.en")
    print(f"語音辨識中（模型 {size}，第一次會下載模型，較慢）…")
    try:
        model = WhisperModel(size, device="auto", compute_type="auto")
        segments, _ = model.transcribe(mp4, language="en", vad_filter=True)
        segments = iter(segments)
        first = next(segments, None)
    except RuntimeError as e:  # 例如找不到 CUDA 程式庫：改用 CPU
        print("顯示卡無法使用，改用 CPU：", e)
        model = WhisperModel(size, device="cpu", compute_type="int8")
        segments, _ = model.transcribe(mp4, language="en", vad_filter=True)
        segments = iter(segments)
        first = next(segments, None)
    import itertools
    segments = itertools.chain([first] if first else [], segments)
    with open(target, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments, 1):
            f.write(f"{i}\n{ts(seg.start)} --> {ts(seg.end)}\n{seg.text.strip()}\n\n")
            print(f"  {ts(seg.start)}  {seg.text.strip()}")
    print("✓ 逐字稿完成：", target)
    return target


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="下載 720p 影片並產生英文逐字稿")
    ap.add_argument("urls", nargs="+")
    ap.add_argument("--whisper", action="store_true", help="不用 YouTube 字幕，一律用本機語音辨識")
    ap.add_argument("--no-zh", action="store_true", help="不要產生中文翻譯")
    a = ap.parse_args()
    for u in a.urls:
        srt = download(u, a.whisper)
        if srt and not a.no_zh:
            sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
            from translate_srt import translate_file
            translate_file(srt)
