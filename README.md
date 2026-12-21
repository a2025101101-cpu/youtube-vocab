# 看片學單字

看 YouTube 學英文：同步字幕、點單字存進生詞本、生詞測驗（克漏字、選意思、聽寫）。另有「逐字稿」頁：貼上任何影片網址或選本機影片，自動產生中英對照逐字稿。

整個工具就是一個 `index.html`，生詞只存在你自己瀏覽器的 localStorage，不會上傳。

## 「逐字稿」頁：貼網址自動下載＋逐字稿

網頁沒辦法直接下載網路上的影片，所以要先在自己電腦上啟動小程式：

```
pip install -U yt-dlp faster-whisper "av<16" transformers sentencepiece sacremoses torch opencc-python-reimplemented
python tools/server.py
```

（另外需要 ffmpeg。）它會自動打開 `http://localhost:8765/#trans`，在「逐字稿」頁：

1. 貼上影片網址（YouTube、Vimeo、Bilibili、TED 等 yt-dlp 支援的網站都可以），或選電腦裡的影片檔；再選影片語言：自動辨識／英文／中文，或「不要逐字稿（只要影片）」只把影片存進暫存區。
2. 按「產生逐字稿」。網址的影片會下載、本機影片會複製到系統暫存資料夾裡的 `youtube-vocab` 資料夾（啟動時會印出位置）。有人工字幕就用字幕，沒有就用 faster-whisper 語音辨識；英文影片翻成繁體中文，中文影片翻成英文。
3. 下載完成後可以：整篇閱讀（英文或中文）或逐句中英對照、點句子跳到影片那一段、點英文單字存進生詞本、匯出 SRT 字幕（雙語或單一語言）、txt 或 Word（.docx）。

同一部影片（同一個網址，或同名同大小的本機檔）在暫存區只存一份：再貼一次、換語言都直接用暫存區的檔案，不會重新下載或複製。只有影片、或逐字稿失敗（例如還沒裝 faster-whisper）的影片仍然可以開來看，按清單上的「做逐字稿」就用暫存區的影片補做。不要的影片按清單上的 ✕ 從暫存區刪除。小程式只接受本機連線。第一次語音辨識和翻譯會下載模型，比較久。可用 `WHISPER_MODEL=medium` 換更準的辨識模型。

## 自動產生逐字稿（命令列）

`tools/get_video.py` 會下載 720p 影片，並產生英文逐字稿 `.srt`：有人工英文字幕就直接用，沒有的話用 faster-whisper 在本機做語音辨識。接著用 `tools/translate_srt.py`（本機翻譯模型＋OpenCC 台灣用語）產生中英雙語的 `.en-zh.srt`。

```
pip install -U yt-dlp faster-whisper "av<16" transformers sentencepiece sacremoses torch opencc-python-reimplemented
# 有 NVIDIA 顯示卡想加速：pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
python tools/get_video.py https://www.youtube.com/watch?v=XXXXXXXXXXX
```

另外需要 ffmpeg。產生的 `.mp4` 和 `.srt` 會放在 `videos/`；在網站上用「電腦裡的影片檔」選 mp4，字幕欄上傳 `.en-zh.srt` 即可。已有英文 srt 的話，可以單獨執行 `python tools/translate_srt.py 檔名.srt`。請只下載你有權保存的影片。
