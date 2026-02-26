"""
virtualkeyboard.py — Brain-controlled word keyboard (optimised).

Receives EEG via OSC from Mind Monitor, classifies with TFLite,
and drives a Pygame word-selection UI with HID output and TTS.
"""

import os
import sys
import time
import socket
import threading
from collections import deque

import numpy as np
import tensorflow as tf
import pygame
from pygame.locals import *
from pythonosc import dispatcher, osc_server
from pynput.keyboard import Controller

from shared_dsp import features, NUM_FEATURES

# ---------------------------------------------------------------------------
#  Configuration
# ---------------------------------------------------------------------------

CONFIDENCE_THRESHOLD = 0.15
BACKGROUND_SCALE = 0.85        # scale down background prob so left/right/blink can win more often
BLINK_COOLDOWN = 0.5           # seconds between blink selections
WINDOW_SAMPLES = 512          # 2 s × 256 Hz
BUFFER_MAXLEN = 1024          # cap at 2× window to bound memory

IP = "0.0.0.0"
OSC_PORT = 5000

WORDS = ["who", "what", "where", "when", "why", "how"]
WORD_WIDTH = 110
ROW_HEIGHT = 120
MARGIN = 8
SELECTOR_THICKNESS = 3

SCREEN_W, SCREEN_H = 800, 400
BG_COLOR = (255, 255, 255)
BUTTON_COLOR = (0, 102, 204)   # blue (TD Snap-style)
TEXT_COLOR = (255, 255, 255)   # white on blue
BLINK_COLOR = (255, 0, 0)
SELECTOR_COLOR = (255, 0, 0)

# ---------------------------------------------------------------------------
#  Global mutable state
# ---------------------------------------------------------------------------

word_selector = 0
blink_active = False
last_blink_time = 0.0
_need_redraw = True           # dirty flag — skip redraws when nothing changed

hid_keyboard = Controller()

# ---------------------------------------------------------------------------
#  OSC / EEG buffering
# ---------------------------------------------------------------------------

sample_buffer: deque = deque(maxlen=BUFFER_MAXLEN)
sample_event = threading.Event()


def _eeg_handler(address, *args):
    """Append one raw 4-channel EEG sample; signal when window is full."""
    sample_buffer.append(args[:4])          # tuple of 4 floats
    if len(sample_buffer) >= WINDOW_SAMPLES:
        sample_event.set()


def _osc_default_handler(address, *args):
    if address.lower().endswith("/eeg"):
        _eeg_handler(address, *args)


# ---------------------------------------------------------------------------
#  Text-to-speech  (initialised once, cross-platform)
# ---------------------------------------------------------------------------

if sys.platform == "darwin":
    import subprocess

    def speak_word(word):
        subprocess.Popen(["say", word])     # non-blocking
else:
    try:
        import pyttsx3
        _tts_engine = pyttsx3.init()

        def speak_word(word):
            _tts_engine.say(word)
            _tts_engine.runAndWait()
    except Exception:
        def speak_word(word):
            print(f"[TTS] {word}")


# ---------------------------------------------------------------------------
#  HID + TTS (runs in background thread)
# ---------------------------------------------------------------------------

def _type_and_speak(word):
    try:
        hid_keyboard.type(word + " ")
    except Exception as e:
        print(f"[HID] keyboard.type() failed: {e}")
    speak_word(word)


# ---------------------------------------------------------------------------
#  Keyboard navigation
# ---------------------------------------------------------------------------

def select_key(direction):
    global word_selector, blink_active, last_blink_time, _need_redraw

    if direction == "L":
        if word_selector > 0:
            word_selector -= 1
            _need_redraw = True
    elif direction == "R":
        if word_selector < len(WORDS) - 1:
            word_selector += 1
            _need_redraw = True
    elif direction == "b":
        now = time.time()
        if now - last_blink_time < BLINK_COOLDOWN:
            return
        last_blink_time = now
        blink_active = True
        _need_redraw = True
        word = WORDS[word_selector]
        threading.Thread(target=_type_and_speak, args=(word,), daemon=True).start()


# ---------------------------------------------------------------------------
#  Pygame rendering  (font cached once)
# ---------------------------------------------------------------------------

# Path for word images (place who.png, what.png, etc. in assets/word_images/ to show symbols)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_WORD_IMAGES_DIR = os.path.join(_SCRIPT_DIR, "assets", "word_images")
_ICON_SIZE = 56   # max width/height for symbol on button

pygame.init()
screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
pygame.display.set_caption("Virtual Word Keyboard")
_font = pygame.font.Font(None, 36)
_small_font = pygame.font.Font(None, 28)   # for fallback letter when no image


def _load_word_images():
    """Load one Surface per word from assets/word_images/<word>.png; None if missing."""
    out = []
    for word in WORDS:
        path = os.path.join(_WORD_IMAGES_DIR, f"{word}.png")
        try:
            if os.path.isfile(path):
                img = pygame.image.load(path)
                img = img.convert_alpha()
                w, h = img.get_size()
                scale = min(_ICON_SIZE / w, _ICON_SIZE / h, 1.0)
                if scale < 1.0:
                    new_w, new_h = int(w * scale), int(h * scale)
                    img = pygame.transform.smoothscale(img, (new_w, new_h))
                out.append(img)
            else:
                out.append(None)
        except Exception:
            out.append(None)
    return out


_word_images = _load_word_images()


def _draw_fallback_icon(surface, rect, word):
    """Draw a simple fallback (first letter) when no image is available."""
    letter = word[0].upper() if word else "?"
    surf = _small_font.render(letter, True, TEXT_COLOR)
    r = surf.get_rect(center=rect.center)
    surface.blit(surf, r)


def draw_keyboard():
    global blink_active, _need_redraw

    total_w = WORD_WIDTH * len(WORDS) + MARGIN * 2
    total_h = ROW_HEIGHT + MARGIN * 2
    pygame.draw.rect(screen, BG_COLOR, (0, 0, total_w, total_h))

    for i, word in enumerate(WORDS):
        btn_rect = pygame.Rect(MARGIN + i * WORD_WIDTH, MARGIN, WORD_WIDTH, ROW_HEIGHT)
        pygame.draw.rect(screen, BUTTON_COLOR, btn_rect)

        # Symbol area (top): image or fallback letter
        icon_rect = pygame.Rect(btn_rect.x, btn_rect.y + 6, btn_rect.width, ROW_HEIGHT // 2 - 6)
        if i < len(_word_images) and _word_images[i] is not None:
            img = _word_images[i]
            iw, ih = img.get_size()
            dest = (btn_rect.x + (btn_rect.width - iw) // 2, btn_rect.y + 8)
            screen.blit(img, dest)
        else:
            _draw_fallback_icon(screen, icon_rect, word)

        # Word label (bottom), white text
        word_surf = _font.render(word, True, TEXT_COLOR)
        word_rect = word_surf.get_rect(centerx=btn_rect.centerx, bottom=btn_rect.bottom - 8)
        screen.blit(word_surf, word_rect)

        # Selection border
        if i == word_selector:
            border_color = BLINK_COLOR if blink_active else SELECTOR_COLOR
            pygame.draw.rect(screen, border_color, btn_rect, SELECTOR_THICKNESS)

    if blink_active:
        blink_active = False

    _need_redraw = False


# ---------------------------------------------------------------------------
#  Networking helper
# ---------------------------------------------------------------------------

def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "unknown"


# ---------------------------------------------------------------------------
#  TFLite model
# ---------------------------------------------------------------------------

MODEL_PATH = "brain_keyboard_model.tflite"
interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
_input_details = interpreter.get_input_details()
_output_details = interpreter.get_output_details()

# Pre-allocate inference buffer (reused every cycle)
_input_buf = np.zeros((1, NUM_FEATURES), dtype=np.float32)


# ---------------------------------------------------------------------------
#  Start OSC server
# ---------------------------------------------------------------------------

disp = dispatcher.Dispatcher()
disp.set_default_handler(_osc_default_handler)
_osc_server = osc_server.ThreadingOSCUDPServer((IP, OSC_PORT), disp)
threading.Thread(target=_osc_server.serve_forever, daemon=True).start()

local_ip = get_local_ip()
print(f"\nListening for OSC on UDP port {OSC_PORT} ...")
print(f"Host local IP: {local_ip}")
print(f"In Mind Monitor, set OSC target to {local_ip}:{OSC_PORT}\n")


# ---------------------------------------------------------------------------
#  Initial draw + TTS readiness check
# ---------------------------------------------------------------------------

screen.fill(BG_COLOR)
draw_keyboard()
pygame.display.flip()
speak_word("Virtual keyboard ready")

# ---------------------------------------------------------------------------
#  Main loop
# ---------------------------------------------------------------------------

first_window = True
running = True

while running:

    # ---- Keep Pygame responsive while waiting for samples ----
    for event in pygame.event.get():
        if event.type == QUIT:
            pygame.quit()
            sys.exit()

    while len(sample_buffer) < WINDOW_SAMPLES:
        sample_event.wait(timeout=0.1)
        for event in pygame.event.get():
            if event.type == QUIT:
                pygame.quit()
                sys.exit()

    sample_event.clear()

    # ---- Batch-pop 512 samples into a numpy array ----
    raw_samples = [sample_buffer.popleft() for _ in range(WINDOW_SAMPLES)]

    # Sanity check on first window
    if first_window:
        flat = np.array(raw_samples).ravel()
        mn, mx, avg = flat.min(), flat.max(), flat.mean()
        print(f"[SANITY] raw EEG  min={mn:.4f}  max={mx:.4f}  mean={avg:.4f}  (n={len(flat)})")
        if mx <= 2.0:
            print("[SANITY] WARNING: values look normalised (0-1), model expects raw µV (~700-900).")
        elif mx > 100:
            print("[SANITY] OK: values look like raw microvolts.")
        first_window = False

    # ---- Feature extraction ----
    flat_samples = [v for sample in raw_samples for v in sample]   # 2048 values
    feat = features(flat_samples)

    # ---- TFLite inference (reuse pre-allocated buffer) ----
    _input_buf[0, :] = feat[:NUM_FEATURES]
    interpreter.set_tensor(_input_details[0]["index"], _input_buf)
    interpreter.invoke()
    probs = interpreter.get_tensor(_output_details[0]["index"])[0]
    probs = np.array(probs, dtype=np.float64)
    probs[3] *= BACKGROUND_SCALE
    probs /= probs.sum()

    blink_p, right_p, left_p, bg_p = probs[0], probs[1], probs[2], probs[3]

    print(f"blink={blink_p:.3f}  right={right_p:.3f}  left={left_p:.3f}  "
          f"background={bg_p:.3f}  |  sum={probs.sum():.3f}")

    # ---- Decision logic (require clear win: left/right only when that side beats the other) ----
    if left_p >= CONFIDENCE_THRESHOLD and right_p >= CONFIDENCE_THRESHOLD:
        select_key("L" if left_p >= right_p else "R")
    elif left_p >= CONFIDENCE_THRESHOLD and left_p > right_p:
        select_key("L")
    elif right_p >= CONFIDENCE_THRESHOLD and right_p > left_p:
        select_key("R")
    elif blink_p >= CONFIDENCE_THRESHOLD:
        select_key("b")

    # ---- Redraw only when state changed ----
    if _need_redraw:
        screen.fill(BG_COLOR)
        draw_keyboard()
        pygame.display.flip()