"""
User controls and modes for the system
"""

from typing import Callable, Optional


class UserControls:
    """Manages user controls and system modes."""

    def __init__(self):
        self.narration_enabled = True
        self.ocr_enabled = False
        self.distance_threshold = 3.0  # meters
        # ✅ ADD THIS
        self.blip_enabled = False
        # callbacks
        self.on_start: Optional[Callable] = None
        self.on_pause: Optional[Callable] = None
        self.on_mute: Optional[Callable] = None
        self.on_unmute: Optional[Callable] = None

    def set_callbacks(self, on_start=None, on_pause=None, on_mute=None, on_unmute=None):
        self.on_start = on_start
        self.on_pause = on_pause
        self.on_mute = on_mute
        self.on_unmute = on_unmute

    # Narration controls
    def is_narration_enabled(self) -> bool:
        return self.narration_enabled

    def start_narration(self):
        self.narration_enabled = True
        if self.on_start:
            self.on_start()
        print("[Controls] Narration started")

    def pause_narration(self):
        self.narration_enabled = False
        if self.on_pause:
            self.on_pause()
        print("[Controls] Narration paused")

    def toggle_narration(self):
        if self.narration_enabled:
            self.pause_narration()
        else:
            self.start_narration()

    # OCR controls
    def toggle_ocr(self):
        self.ocr_enabled = not self.ocr_enabled
        print(f"[Controls] OCR {'ON' if self.ocr_enabled else 'OFF'}")

    def is_ocr_enabled(self) -> bool:
        return self.ocr_enabled

    # Voice controls
    def mute_voice(self):
        if self.on_mute:
            self.on_mute()
        print("[Controls] Voice muted")

    def unmute_voice(self):
        if self.on_unmute:
            self.on_unmute()
        print("[Controls] Voice unmuted")

    def set_distance_threshold(self, threshold: float):
        self.distance_threshold = threshold
        print(f"[Controls] Distance threshold set to {threshold:.1f} meters")
# ✅ BLIP
    def toggle_blip(self):
        self.blip_enabled = not self.blip_enabled
        print(f"[Controls] BLIP {'ON' if self.blip_enabled else 'OFF'}")

    def is_blip_enabled(self) -> bool:
        return self.blip_enabled