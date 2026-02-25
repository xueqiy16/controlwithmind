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

# macOS HID permissions: for pynput to simulate keystrokes system-wide,
# the app running this script (Terminal, VS Code, iTerm, etc.) must be
# added to System Settings > Privacy & Security > Accessibility.
# Without this, keyboard.type() calls will silently do nothing.

confidence_threshold = 0.15
wordSelector = 0  # index of the currently selected word
selector_x = 0
blink_active = False  # turns True on blink, resets after one draw cycle
words = ["who", "what", "where", "when", "why", "how"]
word_width = 90   # width of each word cell (enough for "where")
selector_width = 5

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
        if wordSelector > 0:
            wordSelector -= 1
        selector_x = wordSelector * word_width
    elif dir == "R":
        if wordSelector < len(words) - 1:
            wordSelector += 1
        selector_x = wordSelector * word_width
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

def draw_keyboard():
    global blink_active

    row_height = 40
    margin = 5
    selector_color = (255, 0, 0)  # Red

    total_width = word_width * len(words) + margin * 2
    pygame.draw.rect(screen, (255, 255, 255), (0, 0, total_width, row_height + margin * 2))

    for i, word in enumerate(words):
        font = pygame.font.Font(None, 32)
        if i == wordSelector and blink_active:
            text_color = (255, 0, 0)
        else:
            text_color = (0, 0, 0)
        text_surface = font.render(word, True, text_color)
        cell_center_x = margin + word_width * i + word_width / 2
        text_rect = text_surface.get_rect(center=(cell_center_x, margin + row_height / 2))
        screen.blit(text_surface, text_rect)

    pygame.draw.rect(screen, selector_color, (margin + selector_x, margin, word_width, row_height), 2)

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
screen_width = 800  # Adjust as needed
screen_height = 400  # Adjust as needed
white = (255, 255, 255)
green = (0, 255, 0)
blue = (0, 0, 128)
screen = pygame.display.set_mode((screen_width, screen_height))
pygame.display.set_caption("Virtual Word Keyboard")

# Draw and flip immediately so the window shows the keyboard (not black) while waiting for EEG
screen.fill(white)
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
    input_samples = np.array(all_samples[:65], dtype=np.float32)
    input_samples = np.expand_dims(input_samples, axis=0)

    ### Run Inference ###
    interpreter.set_tensor(input_details[0]['index'], input_samples)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])

    ### Extract Probabilities ###
    # Match training CLASS_MAP: blink=0, right=1, left=2, background=3
    blink       = output_data[0][0]
    right       = output_data[0][1]
    left        = output_data[0][2]
    background  = output_data[0][3]

    print(f"blink={blink:.3f}  right={right:.3f}  left={left:.3f}  background={background:.3f}  |  sum={blink+right+left+background:.3f}")

    ### Decision Logic ###
    if left >= confidence_threshold:
        select_key("L")
    elif right >= confidence_threshold:
        select_key("R")
    elif blink >= confidence_threshold:
        select_key("b")

    # ---- Redraw every cycle ----
    screen.fill(white)
    draw_keyboard()
    pygame.display.flip()