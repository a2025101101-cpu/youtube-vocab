# 看片學單字

看 YouTube 學英文：同步字幕、點單字存進生詞本、生詞測驗（克漏字、選意思、聽寫）。

整個工具就是一個 `index.html`，生詞只存在你自己瀏覽器的 localStorage，不會上傳。

## 自動產生逐字稿（在自己電腦上執行）

`tools/get_video.py` 會下載 720p 影片，並產生英文逐字稿 `.srt`：有人工英文字幕就直接用，沒有的話用 faster-whisper 在本機做語音辨識。接著用 `tools/translate_srt.py`（本機翻譯模型＋OpenCC 台灣用語）產生中英雙語的 `.en-zh.srt`。

```
pip install -U yt-dlp faster-whisper "av<16" transformers sentencepiece sacremoses torch opencc-python-reimplemented
# 有 NVIDIA 顯示卡想加速：pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
python tools/get_video.py https://www.youtube.com/watch?v=XXXXXXXXXXX
```

另外需要 ffmpeg。產生的 `.mp4` 和 `.srt` 會放在 `videos/`；在網站上用「電腦裡的影片檔」選 mp4，字幕欄上傳 `.en-zh.srt` 即可。已有英文 srt 的話，可以單獨執行 `python tools/translate_srt.py 檔名.srt`。請只下載你有權保存的影片。
