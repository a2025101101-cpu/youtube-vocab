"""把英文 .srt 翻成繁體中文，輸出中英雙語 .srt（每句英文下面一行中文）。

用法：
    python translate_srt.py <英文字幕.srt> [...]

輸出檔名：原檔名加上 .en-zh.srt，例如 video.srt -> video.en-zh.srt。
在「看片學單字」網站上傳這個雙語檔，就會在英文字幕下面顯示中文。

使用本機翻譯模型（Helsinki-NLP/opus-mt-en-zh），再用 OpenCC 轉成台灣繁體用語；
第一次執行會下載模型（約 300 MB），之後不需要網路。

需要先安裝：
    pip install -U transformers sentencepiece sacremoses torch opencc-python-reimplemented
"""
import os
import re
import sys

MODEL = os.environ.get("ZH_MODEL", "Helsinki-NLP/opus-mt-en-zh")
EN_MODEL = os.environ.get("EN_MODEL", "Helsinki-NLP/opus-mt-zh-en")
CJK = re.compile(r"[㐀-鿿]")
SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")
ZH_SPLIT = re.compile(r"(?<=[。！？!?])")


def read_srt(path):
    with open(path, encoding="utf-8-sig") as f:
        blocks = re.split(r"\n\s*\n", f.read().replace("\r", "").strip())
    cues = []
    for b in blocks:
        lines = b.split("\n")
        i = next((k for k, l in enumerate(lines) if "-->" in l), None)
        if i is None:
            continue
        text = " ".join(l.strip() for l in lines[i + 1:] if l.strip() and not CJK.search(l))
        cues.append((lines[i].strip(), text))
    return cues


class Translator:
    """英翻中（預設）；model=EN_MODEL、to_zh=False 時是中翻英。"""

    def __init__(self, model=MODEL, to_zh=True):
        import torch
        from transformers import MarianMTModel, MarianTokenizer
        import opencc

        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"載入翻譯模型 {model}（{self.dev}）…")
        self.tok = MarianTokenizer.from_pretrained(model)
        self.model = MarianMTModel.from_pretrained(model).to(self.dev).eval()
        self.to_zh = to_zh
        # 英翻中：輸出轉台灣繁體；中翻英：輸入先轉簡體，模型比較熟
        self.cc = opencc.OpenCC("s2twp" if to_zh else "t2s")

    def __call__(self, texts, batch=32, progress=None):
        out = []
        for k in range(0, len(texts), batch):
            chunk = texts[k:k + batch]
            if not self.to_zh:
                chunk = [self.cc.convert(t) for t in chunk]
            enc = self.tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=256).to(self.dev)
            with self.torch.no_grad():
                gen = self.model.generate(**enc, num_beams=4, max_new_tokens=256,
                                         no_repeat_ngram_size=3, repetition_penalty=1.2)
            dec = self.tok.batch_decode(gen, skip_special_tokens=True)
            out += [re.sub(r"\{[^}]*\}", "", self.cc.convert(t) if self.to_zh else t).strip() for t in dec]
            print(f"  已翻譯 {min(k + batch, len(texts))}/{len(texts)} 句", end="\r")
            if progress:
                progress(min(k + batch, len(texts)), len(texts))
        print()
        return out


_tr = None


def merge_short(ps):
    """只有 1–2 個字的句子（如「Coat.」）單獨翻時模型會一直重複，所以黏到下一句一起翻。"""
    out, carry = [], ""
    for p in ps:
        p = (carry + " " + p).strip() if carry else p
        if len(p.split()) <= 2:
            carry = p
        else:
            out.append(p)
            carry = ""
    if carry:
        if out:
            out[-1] += " " + carry
        else:
            out.append(carry)
    return out


_tr_en = None


def translate_texts(texts, src="en", progress=None):
    """把每句字幕翻成另一種語言：src="en" 英翻中，src="zh" 中翻英。回傳同樣長度的清單。"""
    global _tr, _tr_en
    if src == "zh":
        if _tr_en is None:
            _tr_en = Translator(EN_MODEL, to_zh=False)
        tr, parts = _tr_en, [[x for x in ZH_SPLIT.split(t) if x.strip()] or ["。"] for t in texts]
    else:
        if _tr is None:
            _tr = Translator()
        tr, parts = _tr, [merge_short([x for x in SPLIT.split(t) if x.strip()]) or ["."] for t in texts]
    flat = tr([x for ps in parts for x in ps], progress=progress)
    out, k = [], 0
    for t, ps in zip(texts, parts):
        out.append(" ".join(flat[k:k + len(ps)]) if t.strip() else "")
        k += len(ps)
    return out


def translate_file(path):
    global _tr
    if _tr is None:
        try:
            _tr = Translator()
        except ImportError as e:
            print("缺少套件，請先執行：pip install -U transformers sentencepiece sacremoses torch opencc-python-reimplemented")
            print(e)
            return None
    cues = read_srt(path)
    # 一句字幕常包含好幾句話，整段丟給模型容易漏翻，所以先拆成單句再翻
    parts = [merge_short([x for x in SPLIT.split(t) if x.strip()]) or ["."] for _, t in cues]
    flat = _tr([x for ps in parts for x in ps])
    zh, k = [], 0
    for ps in parts:
        zh.append(" ".join(flat[k:k + len(ps)]))
        k += len(ps)
    target = re.sub(r"(\.en-zh)?\.srt$", "", path, flags=re.I) + ".en-zh.srt"
    with open(target, "w", encoding="utf-8") as f:
        for n, ((times, en), z) in enumerate(zip(cues, zh), 1):
            f.write(f"{n}\n{times}\n{en}\n{z if en else ''}\n\n")
    print("✓ 雙語字幕完成：", target)
    return target


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    for p in sys.argv[1:]:
        translate_file(p)
