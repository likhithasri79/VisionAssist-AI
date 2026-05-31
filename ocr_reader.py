import time
import cv2
import numpy as np
import easyocr

class OCRReader:
    def __init__(self, lang=("en",), interval=0.6, crop_ratio=0.7, conf_thres=0.4):
        self.interval = float(interval)
        self.crop_ratio = float(crop_ratio)
        self.conf_thres = float(conf_thres)

        self.reader = easyocr.Reader(list(lang), gpu=False)

        self.last_time = 0.0
        self.last_text = ""

    def extract_text(self, frame: np.ndarray):
        now = time.time()
        if now - self.last_time < self.interval:
            return None
        self.last_time = now

        if frame is None:
            return None

        # center crop
        h, w = frame.shape[:2]
        cw, ch = int(w * self.crop_ratio), int(h * self.crop_ratio)
        x1 = (w - cw) // 2
        y1 = (h - ch) // 2
        roi = frame[y1:y1 + ch, x1:x1 + cw]

        # preprocess
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)

        res = self.reader.readtext(gray)

        print("[OCR] blocks:", len(res))
        if not res:
            return None

        # keep confident texts only
        texts = []
        for bbox, text, conf in res:
            if conf >= self.conf_thres:
                text = (text or "").strip()
                if text:
                    texts.append(text)

        if not texts:
            return None

        final_text = " ".join(texts)
        final_text = " ".join(final_text.split())

        # avoid repeating too frequently
        if final_text == self.last_text:
            return None
        self.last_text = final_text

        return final_text
