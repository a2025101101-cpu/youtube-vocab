"""「看片學單字」的本機小伺服器：在網頁「逐字稿」頁貼上影片網址，就能下載影片、產生中英逐字稿。

用法：
    python tools/server.py            # 然後打開 http://localhost:8765
    python tools/server.py --port 9000

流程（每個網址一個背景工作）：
  1. 用 yt-dlp 下載影片（720p 以下）到暫存區；YouTube 以外的網站也可以（yt-dlp 支援的都行）。
  2. 有人工字幕就用字幕；沒有的話用 faster-whisper 語音辨識。語言可選「自動辨識／英文／中文」。
  3. 英文影片翻成繁體中文，中文影片翻成英文，網頁上就能中英對照、點英文單字存進生詞本。

暫存區在系統暫存資料夾裡的 youtube-vocab 資料夾（啟動時會印出位置），同一個網址第二次貼上會直接用暫存的檔案。
伺服器只接受本機（localhost）的連線。

需要先安裝（和 get_video.py 一樣）：
    pip install -U yt-dlp faster-whisper "av<16" transformers sentencepiece sacremoses torch opencc-python-reimplemented
以及 ffmpeg。請只下載你有權保存的影片，並遵守各網站的服務條款。
"""
import argparse
import glob
import hashlib
import itertools
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
# index.html 可以放在 server.py 旁邊，或上一層（repo 的 tools/ 結構）
INDEX = next((p for p in (os.path.join(HERE, "index.html"), os.path.join(os.path.dirname(HERE), "index.html")) if os.path.exists(p)),
             os.path.join(os.path.dirname(HERE), "index.html"))
sys.path.insert(0, HERE)
TMP = os.environ.get("YV_TMP") or os.path.join(tempfile.gettempdir(), "youtube-vocab")
CJK = re.compile(r"[㐀-鿿豈-﫿]")

jobs = {}  # id -> dict（也存成暫存資料夾裡的 job.json）
lock = threading.Lock()
work_lock = threading.Lock()  # 一次只跑一個辨識／翻譯，避免吃光記憶體


def job_id(url):
    return hashlib.sha1(url.strip().encode()).hexdigest()[:12]


def job_dir(jid):
    return os.path.join(TMP, jid)


def save(job):
    with open(os.path.join(job_dir(job["id"]), "job.json"), "w", encoding="utf-8") as f:
        json.dump({k: v for k, v in job.items() if k != "log"}, f, ensure_ascii=False)


def update(job, **kw):
    with lock:
        job.update(kw)
        job["at"] = time.time()
    save(job)


def public(job):
    keys = ("id", "url", "title", "lang", "status", "stage", "pct", "msg", "video", "at", "src", "local")
    return {k: job.get(k) for k in keys}


def load_jobs():
    os.makedirs(TMP, exist_ok=True)
    for p in glob.glob(os.path.join(TMP, "*", "job.json")):
        try:
            with open(p, encoding="utf-8") as f:
                j = json.load(f)
        except (OSError, ValueError):
            continue
        if j.get("status") not in ("done", "error"):
            j.update(status="error", msg="上次執行時被中斷，請重新下載。")
        jobs[j["id"]] = j


# ---------- 字幕 ----------
def ts(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def tsec(s):
    s = s.strip().replace(",", ".")
    return sum(float(x) * 60 ** i for i, x in enumerate(reversed(s.split(":"))))


def read_srt(path):
    with open(path, encoding="utf-8-sig") as f:
        blocks = re.split(r"\n\s*\n", f.read().replace("\r", "").strip())
    out = []
    for b in blocks:
        lines = b.split("\n")
        i = next((k for k, l in enumerate(lines) if "-->" in l), None)
        if i is None:
            continue
        m = re.match(r"\s*([\d:.,]+)\s*-->\s*([\d:.,]+)", lines[i])
        text = " ".join(re.sub(r"<[^>]+>|\{[^}]+\}", "", l).strip() for l in lines[i + 1:])
        text = re.sub(r"\s+", " ", text).strip()
        if m and text and (not out or out[-1]["t"] != text):
            out.append({"s": tsec(m.group(1)), "e": tsec(m.group(2)), "t": text})
    return out


def write_bilingual(path, cues):
    with open(path, "w", encoding="utf-8") as f:
        for n, c in enumerate(cues, 1):
            lines = [x for x in (c.get("en", ""), c.get("zh", "")) if x]
            f.write(f"{n}\n{ts(c['s'])} --> {ts(c['e'])}\n" + "\n".join(lines) + "\n\n")


# ---------- 下載 ----------
SUB_LANGS = {"en": "en.*,en", "zh": "zh-Hant,zh-TW,zh-HK,zh-Hans,zh-CN,zh", "auto": "en.*,en,zh-Hant,zh-TW,zh-HK,zh-Hans,zh-CN,zh"}


def download(job):
    d = job_dir(job["id"])
    cmd = [
        sys.executable, "-m", "yt_dlp",
        "-f", "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720][ext=mp4]/bv*[height<=720]+ba/b[height<=720]/b",
        "--merge-output-format", "mp4",
        "-o", os.path.join(d, "video.%(ext)s"),
        "--no-playlist", "--newline", "--progress", "--no-simulate",
        "--print", "after_move:@@TITLE %(title)s",
        "--print", "after_move:@@FILE %(filepath)s",
        "--write-subs", "--sub-langs", SUB_LANGS[job["lang"]], "--convert-subs", "srt",
        "--", job["url"],
    ]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         encoding="utf-8", errors="replace", bufsize=1)
    title, path, tail = "", "", []
    for line in p.stdout:
        line = line.rstrip()
        tail = (tail + [line])[-8:]
        if line.startswith("@@TITLE "):
            title = line[8:]
        elif line.startswith("@@FILE "):
            path = line[7:]
        else:
            m = re.search(r"\[download\]\s+([\d.]+)%", line)
            if m:
                update(job, pct=float(m.group(1)), msg=line.replace("[download]", "").strip())
    p.wait()
    if p.returncode != 0 or not path or not os.path.exists(path):
        err = next((l for l in reversed(tail) if "ERROR" in l), tail[-1] if tail else "")
        raise RuntimeError("下載失敗：" + err)
    return title, path


def pick_subs(d, want):
    """找 yt-dlp 抓下來的人工字幕，回傳 (語言, 路徑)。"""
    files = glob.glob(os.path.join(d, "video.*.srt"))
    order = ["en", "zh"] if want == "auto" else [want]
    for lang in order:
        hits = sorted((f for f in files if os.path.basename(f).split(".")[1].lower().startswith(lang)), key=len)
        if hits:
            return lang, hits[0]
    return None, None


# ---------- 語音辨識 ----------
def transcribe(job, video, want):
    from get_video import add_cuda_dlls
    add_cuda_dlls()
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        raise RuntimeError("沒有安裝 faster-whisper，請執行：pip install faster-whisper \"av<16\"")
    size = os.environ.get("WHISPER_MODEL") or ("small.en" if want == "en" else "small")
    update(job, stage="辨識", pct=0, msg=f"載入語音辨識模型 {size}（第一次會下載，比較久）…")
    kw = dict(language=None if want == "auto" else want, vad_filter=True)
    if want == "zh":
        kw["initial_prompt"] = "以下是普通話的句子，使用繁體中文。"
    try:
        model = WhisperModel(size, device="auto", compute_type="auto")
        segs, info = model.transcribe(video, **kw)
        segs = iter(segs)
        first = next(segs, None)
    except RuntimeError as e:  # 顯示卡不能用就改 CPU
        print("顯示卡無法使用，改用 CPU：", e)
        model = WhisperModel(size, device="cpu", compute_type="int8")
        segs, info = model.transcribe(video, **kw)
        segs = iter(segs)
        first = next(segs, None)
    out = []
    for seg in itertools.chain([first] if first else [], segs):
        out.append({"s": seg.start, "e": seg.end, "t": seg.text.strip()})
        if info.duration:
            update(job, pct=min(99.0, seg.end / info.duration * 100), msg=f"已辨識到 {int(seg.end // 60)}:{int(seg.end % 60):02}")
    return info.language, out


# ---------- 整個流程 ----------
def run(job):
    d = job_dir(job["id"])
    try:
        if job.get("local"):  # 從網頁上傳的本機影片，已經存在暫存區
            video = os.path.join(d, job["video"])
        else:
            update(job, status="working", stage="下載", pct=0, msg="開始下載…")
            title, video = download(job)
            update(job, title=title or job["url"], video=os.path.basename(video))
        with work_lock:
            lang, path = (None, None) if job.get("local") else pick_subs(d, job["lang"])
            if path:
                cues, src = read_srt(path), "字幕"
                update(job, stage="字幕", msg="使用影片附的字幕")
            else:
                lang, cues = transcribe(job, video, job["lang"])
                src = "語音辨識"
            if not cues:
                raise RuntimeError("沒有辨識出任何句子（影片可能沒有人聲）。")
            if lang == "zh" or (lang not in ("en", "zh") and any(CJK.search(c["t"]) for c in cues[:20])):
                lang = "zh"
            texts = [c["t"] for c in cues]
            if lang == "zh":
                try:
                    import opencc
                    cc = opencc.OpenCC("s2twp")
                    texts = [cc.convert(t) for t in texts]
                except ImportError:
                    pass
            update(job, lang=lang, src=src, stage="翻譯", pct=0, msg="翻譯中（第一次會下載翻譯模型）…")
            other = [""] * len(texts)
            if lang in ("en", "zh"):
                try:
                    from translate_srt import translate_texts
                    other = translate_texts(texts, lang, progress=lambda a, b: update(job, pct=a / b * 100, msg=f"已翻譯 {a}/{b} 句"))
                except ImportError:
                    update(job, msg="沒有安裝翻譯套件，只產生原文逐字稿。")
            for c, t, o in zip(cues, texts, other):
                c["en"], c["zh"] = (t, o) if lang != "zh" else (o, t)
            write_bilingual(os.path.join(d, "transcript.srt"), cues)
        update(job, status="done", stage="完成", pct=100, msg=f"完成：{len(cues)} 句")
    except Exception as e:  # noqa: BLE001 - 任何錯誤都要回報給網頁
        update(job, status="error", msg=str(e) or e.__class__.__name__)


def start(url, lang):
    jid = job_id(url + "|" + lang)
    with lock:
        j = jobs.get(jid)
        if j and j.get("status") in ("working", "queued", "done"):
            return j
        os.makedirs(job_dir(jid), exist_ok=True)
        j = {"id": jid, "url": url, "lang": lang, "title": "", "status": "queued", "stage": "排隊", "pct": 0, "msg": "", "video": "", "at": time.time()}
        jobs[jid] = j
    save(j)
    threading.Thread(target=run, args=(j,), daemon=True).start()
    return j


def start_local(name, lang, size, rfile):
    """接收網頁上傳的本機影片檔，存到暫存區後開始辨識。"""
    name = os.path.basename(name.replace("\\", "/")).strip() or "video.mp4"
    ext = os.path.splitext(name)[1].lower()
    ext = ext if re.fullmatch(r"\.[a-z0-9]{1,5}", ext) else ".mp4"
    jid = job_id(f"file:{name}:{size}|{lang}")
    with lock:
        j = jobs.get(jid)
        busy = j and j.get("status") in ("working", "queued", "done")
    if busy:
        left = size
        while left > 0:  # 已經有了：把上傳內容讀掉就好
            b = rfile.read(min(1 << 20, left))
            if not b:
                break
            left -= len(b)
        return j
    d = job_dir(jid)
    os.makedirs(d, exist_ok=True)
    j = {"id": jid, "url": "本機檔案：" + name, "lang": lang, "title": os.path.splitext(name)[0], "status": "working",
         "stage": "複製", "pct": 0, "msg": "複製影片到暫存區…", "video": "video" + ext, "local": True, "at": time.time()}
    with lock:
        jobs[jid] = j
    left = size
    with open(os.path.join(d, j["video"]), "wb") as f:
        while left > 0:
            b = rfile.read(min(1 << 20, left))
            if not b:
                break
            f.write(b)
            left -= len(b)
    if left:
        update(j, status="error", msg="上傳中斷，請再選一次檔案。")
        return j
    update(j, status="queued", stage="排隊", pct=0, msg="")
    threading.Thread(target=run, args=(j,), daemon=True).start()
    return j


# ---------- HTTP ----------
class H(BaseHTTPRequestHandler):
    server_version = "yv/1"

    def log_message(self, fmt, *a):
        if "/api/jobs/" not in self.path:
            sys.stderr.write("  " + fmt % a + "\n")

    def ok_host(self):
        host = (self.headers.get("Host") or "").split(":")[0]
        if host not in ("localhost", "127.0.0.1", "[::1]"):
            self.send_error(403)
            return False
        return True

    def send_json(self, obj, code=200):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(b)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if not self.ok_host():
            return
        path = unquote(urlparse(self.path).path)
        if path in ("/", "/index.html"):
            return self.send_file(INDEX)
        if path == "/api/ping":
            return self.send_json({"ok": True, "tmp": TMP})
        if path == "/api/jobs":
            with lock:
                L = sorted((public(j) for j in jobs.values()), key=lambda j: -j["at"])
            return self.send_json(L)
        m = re.fullmatch(r"/api/jobs/(\w+)", path)
        if m:
            j = jobs.get(m.group(1))
            if not j:
                return self.send_json({"error": "找不到這個工作"}, 404)
            out = public(j)
            srt = os.path.join(job_dir(j["id"]), "transcript.srt")
            if j.get("status") == "done" and os.path.exists(srt):
                with open(srt, encoding="utf-8") as f:
                    out["srt"] = f.read()
            return self.send_json(out)
        m = re.fullmatch(r"/media/(\w+)/([^/]+)", path)
        if m and m.group(1) in jobs and m.group(2) == jobs[m.group(1)].get("video"):
            return self.send_file(os.path.join(job_dir(m.group(1)), m.group(2)))
        self.send_error(404)

    def do_POST(self):
        if not self.ok_host():
            return
        u = urlparse(self.path)
        if u.path == "/api/upload":
            if (self.headers.get("Content-Type") or "") != "application/octet-stream":
                return self.send_json({"error": "格式錯誤"}, 415)
            q = parse_qs(u.query)
            lang = (q.get("lang") or ["auto"])[0]
            lang = lang if lang in ("auto", "en", "zh") else "auto"
            size = int(self.headers.get("Content-Length") or 0)
            if size <= 0:
                return self.send_json({"error": "檔案是空的"}, 400)
            return self.send_json(public(start_local((q.get("name") or [""])[0], lang, size, self.rfile)))
        if (self.headers.get("Content-Type") or "").split(";")[0] != "application/json":
            return self.send_json({"error": "需要 JSON"}, 415)
        n = int(self.headers.get("Content-Length") or 0)
        try:
            body = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return self.send_json({"error": "格式錯誤"}, 400)
        path = urlparse(self.path).path
        if path == "/api/jobs":
            url = str(body.get("url", "")).strip()
            lang = body.get("lang", "auto")
            if not re.match(r"https?://\S+$", url):
                return self.send_json({"error": "請貼上 http:// 或 https:// 開頭的網址"}, 400)
            if lang not in ("auto", "en", "zh"):
                lang = "auto"
            return self.send_json(public(start(url, lang)))
        m = re.fullmatch(r"/api/jobs/(\w+)/delete", path)
        if m and m.group(1) in jobs:
            j = jobs[m.group(1)]
            if j.get("status") in ("working", "queued"):
                return self.send_json({"error": "還在處理中，完成後才能刪除"}, 409)
            with lock:
                jobs.pop(j["id"], None)
            shutil.rmtree(job_dir(j["id"]), ignore_errors=True)
            return self.send_json({"ok": True})
        self.send_error(404)

    def send_file(self, p):
        try:
            size = os.path.getsize(p)
            f = open(p, "rb")
        except OSError:
            return self.send_error(404)
        with f:
            ctype = mimetypes.guess_type(p)[0] or "application/octet-stream"
            if ctype.startswith("text/"):
                ctype += "; charset=utf-8"
            start_, end = 0, size - 1
            rng = re.match(r"bytes=(\d*)-(\d*)", self.headers.get("Range") or "")
            if rng and size:
                if rng.group(1):
                    start_ = int(rng.group(1))
                    if rng.group(2):
                        end = min(int(rng.group(2)), size - 1)
                elif rng.group(2):
                    start_ = max(0, size - int(rng.group(2)))
                if start_ > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {start_}-{end}/{size}")
            else:
                self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start_ + 1))
            if p.endswith(".html"):
                self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            f.seek(start_)
            left = end - start_ + 1
            try:
                while left > 0:
                    b = f.read(min(1 << 16, left))
                    if not b:
                        break
                    self.wfile.write(b)
                    left -= len(b)
            except (BrokenPipeError, ConnectionResetError):
                pass


def main():
    ap = argparse.ArgumentParser(description="看片學單字的本機伺服器（下載影片＋產生逐字稿）")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true", help="啟動後不要自動打開瀏覽器")
    a = ap.parse_args()
    load_jobs()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    url = f"http://localhost:{a.port}/#trans"
    print(f"看片學單字已啟動：{url}")
    print(f"影片暫存區：{TMP}")
    print("按 Ctrl+C 結束。")
    if not a.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已結束。")


if __name__ == "__main__":
    main()
