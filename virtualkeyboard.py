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
import subprocess # Speaks word
import sys # Checks if the subprocess system is macOS

confidence_threshold = 0.15
wordSelector = 0  # index of the currently selected word
selector_x = 0
words = ["who", "what", "where", "when", "why", "how"]
word_width = 90   # width of each word cell (enough for "where")
selector_width = 5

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
    """Receive one raw EEG sample from Mind Monitor via OSC."""
    sample = list(args[:4])  # TP9, AF7, AF8, TP10
    sample_buffer.append(sample)
    if len(sample_buffer) >= 512:
        sample_event.set()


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


def select_key(dir):
    global selector_x, wordSelector

    if dir == "L":
        if wordSelector > 0:
            wordSelector -= 1
        selector_x = wordSelector * word_width
    elif dir == "R":
        if wordSelector < len(words) - 1:
            wordSelector += 1
        selector_x = wordSelector * word_width
    elif dir == "b":
        speak_word(words[wordSelector])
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
    # Key dimensions and spacing
    row_height = 40
    margin = 5
    selector_color = (255, 0, 0)  # Red

    # Draw background rectangle
    total_width = word_width * len(words) + margin * 2
    pygame.draw.rect(screen, (255, 255, 255), (0, 0, total_width, row_height + margin * 2))

    # Draw words
    for i, word in enumerate(words):
        font = pygame.font.Font(None, 32)
        text_surface = font.render(word, True, (0, 0, 0))
        cell_center_x = margin + word_width * i + word_width / 2
        text_rect = text_surface.get_rect(center=(cell_center_x, margin + row_height / 2))
        screen.blit(text_surface, text_rect)

    # Draw selector over the current word (full cell width)
    pygame.draw.rect(screen, selector_color, (margin + selector_x, margin, word_width, row_height), 2)
    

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
disp.map("/muse/eeg", eeg_handler)
disp.map("/person1/eeg", eeg_handler)  # Mind Monitor may use this path instead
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

while True:

    # Declares and initalizes variables that will track EEG activity
    back_nr = left_nr = right_nr = blink_nr = uncertain_nr = 0
    
    # Makes background screen white
    screen.fill(white)

    for iter in range (nr_samples):                                              
        # Wait until at least 512 samples have arrived from OSC
        sample_event.wait()
        sample_event.clear()
        all_samples = []
        for _ in range(512):                                                         # 2 sec × 256 Hz = 512 samples per window
            while not sample_buffer:
                pass  # brief spin-wait; data arrives at 256 Hz
            all_samples.append(sample_buffer.popleft())

        # now all_samples is a list of 512 lists, each inner list containing 4 numbers (EEG readings from one electrode)


        #### Flatten & Extract Features ####
        all_samples = [val for sample in all_samples for val in sample]             # converts the 2D list (512 samples × 4 channels) into a flat 1D list of 2048 values. This is the format the features() function expects.
        all_samples = features(all_samples)                                         # calls the dsp function. Performs FFT-based spectral analysis on raw EEG data, extracting PSD. Returns "features" containing 1D array of extracted values

        #### Prepare Input for Model ####
        input_samples = np.array(all_samples[:65], dtype=np.float32)                # all_samples[:65]takes the first 65 values from the spectal analysis output (matches input size the TensorFlow Lite model was trained on)
                                                                                    # converts all_sample[:65] to a numpy array of 32-bit floats
        input_samples = np.expand_dims(input_samples, axis=0)                        # Reshapes from shape (65,) to (1, 65). TFLife models expect input in the shape (batch_size, features), even for a single input.


        ### Run Inference ###
        interpreter.set_tensor(input_details[0]['index'], input_samples)            # input_details[0]['index'] = the index which accepts the input
        interpreter.invoke()                                                        # run the inference
        output_data = interpreter.get_tensor(output_details[0]['index'])            # output_details[0]['index'] = the index which provides the input
                                                                                    # retrieves the model's output tensor. Output data is always of shape (1, 4), with one probability per class.

        ### Extract Probabilities ###
        # Match training CLASS_MAP: blink=0, right=1, left=2, background=3
        blink       = output_data[0][0]
        right       = output_data[0][1]
        left        = output_data[0][2]
        background  = output_data[0][3]

        # DEBUG: print model outputs every inference
        print(f"blink={blink:.3f}  right={right:.3f}  left={left:.3f}  background={background:.3f}  |  sum={blink+right+left+background:.3f}")

        ### Decision Logic ###
        if left >= confidence_threshold:    # We prioritize the left
            predicted_key = "L"  # Adjust based on your model's output mapping
            select_key(predicted_key)
        elif right >= confidence_threshold:
            predicted_key = "R"  # Adjust based on your model's output mapping
            select_key(predicted_key)
        elif blink >= confidence_threshold:
            predicted_key = "b"  # Adjust based on your model's output mapping
            select_key(predicted_key)

    draw_keyboard()
    
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
             pygame.quit()
             quit()

    pygame.display.flip()

    #print(f"Left: {left:.8f}  Background: {background:.8f}  Right: {right:.8f} Blink: {blink:.8f}")       # this is used to show the confidence level of each brain activity.