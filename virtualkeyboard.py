import tensorflow as tf
import numpy as np
from pythonosc import dispatcher, osc_server
import threading
from collections import deque
import socket
import dsp

import pygame
from pygame.locals import *
import pygame.font
import pygame.draw

from pynput.keyboard import Key, Controller
from timeit import default_timer as timer
import subprocess
import sys
import time
import os

# macOS HID permissions: for pynput to simulate keystrokes system-wide,
# the app running this script (Terminal, VS Code, iTerm, etc.) must be
# added to System Settings > Privacy & Security > Accessibility.
# Without this, keyboard.type() calls will silently do nothing.

confidence_threshold = 0.15
wordSelector = 0  # index of the currently selected word
selector_x = 0
blink_active = False  # turns True on blink, resets after one draw cycle
words = ["who", "what", "where", "when", "why", "how"]

# UI layout
CELL_WIDTH = 140
CELL_HEIGHT = 220
ICON_SIZE = 110
CELL_MARGIN = 10
TOP_PAD = 20

# Colors
BG_BLUE = (45, 110, 195)
TEXT_WHITE = (255, 255, 255)
TEXT_RED = (235, 40, 40)
SELECTOR_WHITE = (255, 255, 255)

keyboard = Controller()
last_blink_time = 0.0
BLINK_COOLDOWN = 0.5  # seconds; prevents repeated typing from a single blink


# OSC streaming configuration
IP = "0.0.0.0"
OSC_PORT = 5000

sample_buffer = deque()
sample_event = threading.Event()


def get_local_ip():
    """Return the Mac's local IP on the current Wi-Fi network."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "unknown"


def eeg_handler(address, *args):
    """Receive one raw EEG sample from Mind Monitor via OSC.

    Accepts any OSC path ending in /eeg (e.g. /muse/eeg, /person1/eeg).
    Called by the default dispatcher handler which filters by path suffix.
    """
    sample = list(args[:4])  # TP9, AF7, AF8, TP10
    sample_buffer.append(sample)
    if len(sample_buffer) >= 512:
        sample_event.set()


def osc_default_handler(address, *args):
    """Route any OSC path ending in /eeg to the EEG handler."""
    if address.lower().endswith("/eeg"):
        eeg_handler(address, *args)


def speak_word(word):
    """Speak the given word using system text-to-speech."""
    if sys.platform == "darwin":
        subprocess.run(["say", word], check=False)
    else:
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.say(word)
            engine.runAndWait()
        except Exception:
            print(word)


def _type_and_speak(word):
    """Type the word system-wide via HID and speak it aloud. Runs in a thread."""
    try:
        keyboard.type(word + " ")
    except Exception as e:
        print(f"[HID] keyboard.type() failed: {e}")
    speak_word(word)


def select_key(dir):
    global selector_x, wordSelector, blink_active, last_blink_time

    if dir == "L":
        wordSelector = (wordSelector - 1) % len(words)
        selector_x = wordSelector * CELL_WIDTH
    elif dir == "R":
        wordSelector = (wordSelector + 1) % len(words)
        selector_x = wordSelector * CELL_WIDTH
    elif dir == "b":
        now = time.time()
        if now - last_blink_time < BLINK_COOLDOWN:
            return
        last_blink_time = now
        blink_active = True
        word = words[wordSelector]
        threading.Thread(target=_type_and_speak, args=(word,), daemon=True).start()
    elif dir == "-":
        pass


def features(raw_data):

    implementation_version = 4 # 4 is latest versions

    raw_data = np.array(raw_data)

    axes = ['TP9', 'AF7', 'AF8', 'TP10']                        # Axes names.
    sampling_freq = 250                                         # Sampling frequency of the data.

    #Parameters specific to the spectral analysis DSP block [Default Values].
    scale_axes = 1                                             
    input_decimation_ratio = 1                                  
    filter_type = 'none'                                        
    filter_cutoff = 0                                           
    filter_order = 0                                            
    analysis_type = 'FFT'    
    draw_graphs = False                                  

    # The following parameters only apply to FFT analysis type.  Even if you choose wavelet analysis, these parameters still need dummy values
    fft_length = 64                                             

    # Deprecated parameters. Only for backwards compatibility.  
    spectral_peaks_count = 0                                    
    spectral_peaks_threshold = 0                                
    spectral_power_edges = "0"                                 

    # Current FFT parameters
    do_log = True                                               # Log of the spectral powers from the FFT frames
    do_fft_overlap = True                                       # Overlap FFT frames by 50%.  If false, no overlap
    extra_low_freq = False                                      # Decimate the input window by 10 and perform another FFT on the decimated window.
                                                                # This is useful to extract low frequency data.  The features will be appended to the normal FFT features

    # These parameters only apply to Wavelet analysis type.  Even if you choose FFT analysis, these parameters still need dummy values
    wavelet_level = 2                                           # Level of wavelet decomposition
    wavelet = "rbio3.1"                                         # Wavelet kernel to use

    output = dsp.generate_features(implementation_version, draw_graphs, raw_data, axes, sampling_freq, scale_axes, input_decimation_ratio,
                        filter_type, filter_cutoff, filter_order, analysis_type, fft_length, spectral_peaks_count,
                        spectral_peaks_threshold, spectral_power_edges, do_log, do_fft_overlap,
                        wavelet_level, wavelet, extra_low_freq)


    return output["features"]

def load_word_icons():
    """Load the 6 word PNGs from assets/word_images and make their white
    backgrounds transparent so the blue UI shows through. Returns a dict
    mapping word -> pygame.Surface scaled to ICON_SIZE x ICON_SIZE."""
    icons = {}
    icon_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "assets", "word_images")
    for word in words:
        path = os.path.join(icon_dir, f"{word}.png")
        surf = pygame.image.load(path).convert_alpha()

        # Replace near-white pixels with transparent so the icon sits on blue.
        pixels = pygame.surfarray.pixels3d(surf)
        alpha = pygame.surfarray.pixels_alpha(surf)
        white_mask = (pixels[:, :, 0] > 235) & \
                     (pixels[:, :, 1] > 235) & \
                     (pixels[:, :, 2] > 235)
        alpha[white_mask] = 0
        del pixels, alpha  # release surfarray locks

        icons[word] = pygame.transform.smoothscale(surf, (ICON_SIZE, ICON_SIZE))
    return icons


def draw_keyboard():
    global blink_active

    screen.fill(BG_BLUE)

    word_font = pygame.font.SysFont("Arial", 36, bold=True)

    for i, word in enumerate(words):
        cell_x = CELL_MARGIN + i * CELL_WIDTH
        cell_y = TOP_PAD
        cell_rect = pygame.Rect(cell_x, cell_y, CELL_WIDTH, CELL_HEIGHT)

        # Icon (centered in upper portion of the cell)
        icon = word_icons[word]
        icon_rect = icon.get_rect(
            center=(cell_x + CELL_WIDTH // 2, cell_y + ICON_SIZE // 2 + 10)
        )
        screen.blit(icon, icon_rect)

        # Word label (white normally, red when selected word is being chosen)
        is_selected = (i == wordSelector)
        text_color = TEXT_RED if (is_selected and blink_active) else TEXT_WHITE
        text_surface = word_font.render(word, True, text_color)
        text_rect = text_surface.get_rect(
            center=(cell_x + CELL_WIDTH // 2, cell_y + ICON_SIZE + 50)
        )
        screen.blit(text_surface, text_rect)

        # White selection box around the currently selected cell
        if is_selected:
            pygame.draw.rect(screen, SELECTOR_WHITE, cell_rect, width=3,
                             border_radius=4)

    if blink_active:
        blink_active = False
    

# Load the TensorFlow Lite model
model_path = "brain_keyboard_model.tflite"
interpreter = tf.lite.Interpreter(model_path=model_path)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print()
print(input_details)
print()
print(output_details)

# Start OSC server to receive EEG from Mind Monitor
disp = dispatcher.Dispatcher()
disp.set_default_handler(osc_default_handler)
server = osc_server.ThreadingOSCUDPServer((IP, OSC_PORT), disp)
server_thread = threading.Thread(target=server.serve_forever, daemon=True)
server_thread.start()

local_ip = get_local_ip()
print(f"\nListening for OSC on UDP port {OSC_PORT}...")
print(f"Mac local IP: {local_ip}")
print(f"In Mind Monitor, set OSC target to {local_ip}:{OSC_PORT}\n")

nr_samples = 1                                                  # nr_samples = number of samples to collect

#Creating the game 
pygame.init()
screen_width = CELL_MARGIN * 2 + CELL_WIDTH * len(words)
screen_height = TOP_PAD * 2 + CELL_HEIGHT
screen = pygame.display.set_mode((screen_width, screen_height))
pygame.display.set_caption("Virtual Word Keyboard")

# Load icons once (white backgrounds become transparent)
word_icons = load_word_icons()

# Draw and flip immediately so the window shows the keyboard while waiting for EEG
draw_keyboard()
pygame.display.flip()

# Audio test: speak once at startup to verify TTS works
speak_word("Virtual keyboard ready")

first_window = True
running = True

while running:

    # ---- Process pygame events every iteration to keep the window responsive ----
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            pygame.quit()
            sys.exit()

    # ---- Wait for 512 samples, but keep UI alive while waiting ----
    while len(sample_buffer) < 512:
        sample_event.wait(timeout=0.1)  # short timeout so we can pump pygame events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()

    sample_event.clear()

    all_samples = []
    for _ in range(512):
        all_samples.append(sample_buffer.popleft())

    # Raw-value sanity check on the first window
    if first_window:
        flat_check = [v for s in all_samples for v in s]
        mn, mx, avg = min(flat_check), max(flat_check), sum(flat_check) / len(flat_check)
        print(f"[SANITY] raw EEG  min={mn:.4f}  max={mx:.4f}  mean={avg:.4f}  (n={len(flat_check)})")
        if mx <= 2.0:
            print("[SANITY] WARNING: values look normalized (0-1), but model expects raw uV (~700-900).")
            print("[SANITY] Check Mind Monitor settings or retrain on this data format.")
        elif mx > 100:
            print("[SANITY] OK: values look like raw microvolts.")
        first_window = False

    #### Flatten & Extract Features ####
    all_samples = [val for sample in all_samples for val in sample]
    all_samples = features(all_samples)

    #### Prepare Input for Model ####
    # Use the full feature vector the DSP block produces (148 = 4 channels × 37
    # features) so AF8 and TP10 are not silently dropped. The model's input
    # tensor is sized at training time, so we slice to whatever it expects.
    expected_input_size = int(input_details[0]['shape'][1])
    input_samples = np.array(all_samples[:expected_input_size], dtype=np.float32)
    input_samples = np.expand_dims(input_samples, axis=0)

    ### Run Inference ###
    interpreter.set_tensor(input_details[0]['index'], input_samples)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])

    ### Extract Probabilities ###
    # Match training CLASS_MAP: blink=0, right=1, left=2, background=3
    probs       = output_data[0]
    blink       = probs[0]
    right       = probs[1]
    left        = probs[2]
    background  = probs[3]

    print(f"blink={blink:.3f}  right={right:.3f}  left={left:.3f}  background={background:.3f}  |  sum={blink+right+left+background:.3f}")

    ### Decision Logic ###
    # Pick the single most likely class instead of an if/elif threshold ladder.
    # The old code biased toward LEFT whenever both left and right crossed the
    # threshold simultaneously (which is common with a 4-class softmax).
    top = int(np.argmax(probs))
    if probs[top] >= confidence_threshold:
        if   top == 0: select_key("b")
        elif top == 1: select_key("R")
        elif top == 2: select_key("L")
        # top == 3 (background) → do nothing

    # ---- Redraw every cycle ----
    draw_keyboard()
    pygame.display.flip()