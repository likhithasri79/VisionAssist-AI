"""
BLIP Captioner (lightweight scene captioning)
"""

import time
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import BlipProcessor, BlipForConditionalGeneration


class BLIPCaptioner:
    def __init__(self, interval=3.0, max_new_tokens=30, device=None):
        self.interval = float(interval)
        self.max_new_tokens = int(max_new_tokens)

        self.last_time = 0.0
        self.last_caption = ""

        # device
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        print(f"[BLIP] Loading model on {self.device}...")

        self.processor = BlipProcessor.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        )
        self.model = BlipForConditionalGeneration.from_pretrained(
            "Salesforce/blip-image-captioning-base"
        ).to(self.device)

        self.model.eval()
        print("[BLIP] Model loaded")

    def generate_caption(self, frame: np.ndarray):
        """
        Returns caption (str) or None (if interval not reached / duplicate)
        """
        now = time.time()
        if (now - self.last_time) < self.interval:
            return None
        self.last_time = now

        if frame is None:
            return None

        # Convert OpenCV BGR -> RGB -> PIL
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)

        inputs = self.processor(images=pil_img, return_tensors="pt").to(self.device)

        with torch.no_grad():
            out = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens
            )

        caption = self.processor.decode(out[0], skip_special_tokens=True).strip()
        caption = " ".join(caption.split())

        if not caption:
            return None

        # suppress repeating captions
        if caption == self.last_caption:
            return None
        self.last_caption = caption

        return caption

