"""
virtualkeyboard.py — Brain-controlled word keyboard (optimised).

Receives EEG via OSC from Mind Monitor, classifies with TFLite,
and drives a Pygame word-selection UI with HID output and TTS.
"""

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
BLINK_COOLDOWN = 0.5          # seconds between blink selections
WINDOW_SAMPLES = 512          # 2 s × 256 Hz
BUFFER_MAXLEN = 1024          # cap at 2× window to bound memory

IP = "0.0.0.0"
OSC_PORT = 5000

WORDS = ["who", "what", "where", "when", "why", "how"]
WORD_WIDTH = 90
SELECTOR_THICKNESS = 2

SCREEN_W, SCREEN_H = 800, 400
BG_COLOR = (255, 255, 255)
TEXT_COLOR = (0, 0, 0)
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

pygame.init()
screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
pygame.display.set_caption("Virtual Word Keyboard")
_font = pygame.font.Font(None, 32)        # cached — not re-created per frame

ROW_HEIGHT = 40
MARGIN = 5


def draw_keyboard():
    global blink_active, _need_redraw

    total_w = WORD_WIDTH * len(WORDS) + MARGIN * 2
    pygame.draw.rect(screen, BG_COLOR, (0, 0, total_w, ROW_HEIGHT + MARGIN * 2))

    for i, word in enumerate(WORDS):
        color = BLINK_COLOR if (i == word_selector and blink_active) else TEXT_COLOR
        surf = _font.render(word, True, color)
        cx = MARGIN + WORD_WIDTH * i + WORD_WIDTH // 2
        rect = surf.get_rect(center=(cx, MARGIN + ROW_HEIGHT // 2))
        screen.blit(surf, rect)

    sel_x = MARGIN + word_selector * WORD_WIDTH
    pygame.draw.rect(screen, SELECTOR_COLOR,
                     (sel_x, MARGIN, WORD_WIDTH, ROW_HEIGHT), SELECTOR_THICKNESS)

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

    blink_p, right_p, left_p, bg_p = probs[0], probs[1], probs[2], probs[3]

    print(f"blink={blink_p:.3f}  right={right_p:.3f}  left={left_p:.3f}  "
          f"background={bg_p:.3f}  |  sum={probs.sum():.3f}")

    # ---- Decision logic ----
    if left_p >= CONFIDENCE_THRESHOLD:
        select_key("L")
    elif right_p >= CONFIDENCE_THRESHOLD:
        select_key("R")
    elif blink_p >= CONFIDENCE_THRESHOLD:
        select_key("b")

    # ---- Redraw only when state changed ----
    if _need_redraw:
        screen.fill(BG_COLOR)
        draw_keyboard()
        pygame.display.flip()