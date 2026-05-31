import pyttsx3
import threading
import queue
import time


class TTSEngine:
    """
    Windows-safe pyttsx3 wrapper.
    Fix: Reinitialize engine for every message.
    Prevents SAPI5 deadlock after first speech.
    """

    def __init__(self, rate: int = 150, volume: float = 0.9):
        self.rate = rate
        self.volume = volume
        self.queue = queue.Queue()
        self.muted = False
        self._stop = False

        self.last_text = ""
        self.last_time = 0.0

        self.thread = threading.Thread(target=self._worker, daemon=True)
        self.thread.start()

        print("TTS engine initialized successfully")

    def speak(self, text: str, priority: str = "normal"):
        if self.muted:
            return

        text = (text or "").strip()
        if not text:
            return

        # avoid repeating same quickly
        now = time.time()
        if text == self.last_text and (now - self.last_time) < 1.0:
            return
        self.last_text = text
        self.last_time = now

        # ✅ HIGH priority: interrupt + clear queue
        if priority == "high":
            self._clear_queue()
            try:
                if self.engine:
                    self.engine.stop()   # ✅ interrupt current speech
            except:
                pass

        else:
            # ✅ NORMAL priority: keep ONLY latest narration (drop backlog)
            self._clear_queue()

        print("Speak:", text)
        self.queue.put(text)

    def _clear_queue(self):
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
            except:
                break

    def _worker(self):
        while not self._stop:
            try:
                text = self.queue.get(timeout=0.5)
            except queue.Empty:
                continue

            if self.muted:
                continue

            # ✅ KEY FIX: create engine every time
            try:
                engine = pyttsx3.init()
                engine.setProperty("rate", self.rate)
                engine.setProperty("volume", self.volume)

                engine.say(text)
                engine.runAndWait()

                engine.stop()
                del engine

            except Exception as e:
                print("TTS ERROR:", e)
                continue

    def _clear_queue(self):
        while not self.queue.empty():
            try:
                self.queue.get_nowait()
            except queue.Empty:
                break

    def mute(self):
        self.muted = True
        self._clear_queue()

    def unmute(self):
        self.muted = False

    def stop(self):
        self._clear_queue()
    def shutdown(self):
        """Shutdown TTS engine safely."""
        try:
            self.stop()
            if self.engine:
                self.engine.stop()
        except Exception:
            pass
