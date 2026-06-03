
# A Consumer EEG–Driven Word Keyboard for Assistive Communication

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This repository contains the full source code and training data accompanying our research paper:

> **A Consumer EEG–Driven Word Keyboard for Assistive Communication**  
> Alexander Vicol, Xueqi Yang, Bingxuan Yang
> *Supervised by Prof. Steve Mann*  
> 39th IEEE International Symposium on Computer-Based Medical Systems (CBMS 2026), Limassol, Cyprus  
> IEEE Xplore proceedings link: *coming soon*

---

Setup :D

What this project does (so the steps make sense):
A Muse 2 EEG headset streams 4-channel raw EEG over Bluetooth to your phone.
The phone runs the Mind Monitor app, which forwards the EEG to your Mac as OSC (UDP) packets.
virtualkeyboard.py opens a UDP server on port 5000, buffers 512 samples (2 s @ 256 Hz), runs dsp.generate_features() → 65 features → brain_keyboard_model.tflite → outputs blink / right / left / background probabilities → moves the on-screen selector and types/speaks the chosen word.

There are two phases: (A) Train the model once to produce brain_keyboard_model.tflite, then (B) Run the runtime with the headset connected.

------ 1. One-time hardware / app setup ------
1a. Muse 2 headset (make sure it has batteries)
1b. Use Mind Monitor (the only supported phone app)
1c. Network requirement: Phone and Mac must be on the same Wi-Fi network, with client-to-client traffic allowed. Turn on Personal Hotspot on the phone, connect the Mac to the phone's hotspot.

------ Step 2: One-Time Software Setup ------
(Note: Ensure you have Python 3.11 installed before starting, as TensorFlow does not cleanly support newer versions.)

Windows:
1. Open Command Prompt, PowerShell, or your VS Code terminal.
2. Create and activate a virtual environment:

DOS
python -m venv .venv
.venv\Scripts\activate

3. Install dependencies:

DOS
pip install -r requirements.txt

(Permissions: Windows handles keyboard control natively, so no extra OS settings are needed. However, the first time you run the script, a Windows Security/Firewall prompt may appear. Click Allow access so the OSC server can communicate over your local network on port 5000.)

Mac:
1. Open Terminal, iTerm, or your VS Code terminal.
2. Create and activate a virtual environment:

Bash
python3.11 -m venv .venv
source .venv/bin/activate

3. Install dependencies:

Bash
pip install -r requirements.txt
Grant Permissions (Crucial):

4. Go to System Settings → Privacy & Security.
5. Under Accessibility AND Input Monitoring, add and enable your terminal app (Terminal, iTerm, or VS Code). Without this, the code cannot simulate keystrokes.
6. Fully quit and restart your terminal to apply the settings.
7. Local Network: Click "Allow" if macOS prompts you when the code runs (needed for port 5000).

------ 3. Upload training data and train TFLite model (one-time) ------
1. Upload training data into your folder (cursorselection_data/name). Make sure files are named correctly (5 trials in total):

background_#.csv
blinking_#.csv
left_#.csv
right_#.csv

Go to line 24 in the file train_and_export_model.py. It should look smth like this:

DATA_DIR = "cursorselection_data/XQ"

So it will train on the XQ subject's data by default. If you want to use any other subject, edit that line to "cursorselection_data/name," so for you Alex (yes this readme was not chatgpt'd), it would be "cursorselection_data/Alex"

Then, run: python train_and_export_model.py

This will:
1. Load all 20 CSVs (5 per class × 4 classes).
2. Cut each into 2-second / 512-sample windows with 1-second step.
3. Run dsp.generate_features() → 65 features per window.
4. Train (50 epochs, EarlyStopping) using files 1–4 of each class for training, file 5 for validation.
5. Print accuracy + a confusion matrix.
6. Output brain_keyboard_saved_model.keras, brain_keyboard_saved_model/ (SavedModel dir), and brain_keyboard_model.tflite (Expected: overall val accuracy ≥ 75 %, blink ≥ 90 %. If much lower, the confusion matrix at the end of the run tells you which classes are getting confused (typically left vs right))

------ 4. Verify OSC connectivity------  ------ 
Before launching the full app, confirm packets are actually arriving from the phone. In your activated venv, run: python test_osc.py

It will print your Mac's local IP. For example:

Mac local IP :  192.168.1.42
Listening on :  0.0.0.0:5000 (UDP)

------ 5. Configure Mind Monitor on the phone ------ 
In the Mind Monitor app:
Tap the gear / Settings icon.
Find OSC Stream Target IP → enter the Mac's local IP (printed by test_osc.py above; e.g. 192.168.1.42).
OSC Stream Port → 5000
Make sure the OSC stream is set to send raw EEG (the path should be /muse/eeg, not /muse/elements/...). In Mind Monitor this is typically the "Raw EEG" toggle.
Toggle OSC streaming = ON (sometimes labeled "Stream").
Make sure the headset connection is still good (4 green channels).

------ 6. Run! ------ 
In a fresh terminal (with the venv still activated), run: python virtualkeyboard.py
You should see:
A short audio test: the computer says "Virtual keyboard ready".
The pygame window opens showing six words (who what where when why how) with a red selector box.
The console prints something like: