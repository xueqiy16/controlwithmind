Here is a formatted `README.md` tailored specifically for your paper, **Control with Mind**. It updates the paper details, feature counts, and technical specifications according to your PDF while preserving the exact setup flow and structure of your original template.

```markdown
# Control with Mind: A Lightweight Consumer-EEG Framework for Assistive Communication

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

This repository contains the full source code, training pipeline, and dataset accompanying our research paper:

> **Control with Mind**  
> Alexander Vicol, Xueqi Yang, Bingxuan Yang  
> *Supervised by Prof. Steve Mann*  
> Dept. of Electrical & Computer Engineering & Dept. of Engineering Science, University of Toronto  
> IEEE Xplore proceedings link: *coming soon*

---

### Overview

This project provides an end-to-end, open-source BCI-AAC pipeline using sub-$300 consumer hardware:
1. A **Muse 2** EEG headband captures 4-channel raw EEG at 256 Hz and streams it via Bluetooth to a smartphone.
2. **Mind Monitor** (on iOS/Android) relays the raw stream to a local Mac/PC over OSC (UDP) packets on port 5000.
3. `virtualkeyboard.py` hosts an OSC UDP server that buffers 512 samples (2 seconds @ 256 Hz).
4. The signal processing module (`dsp.py` / `shared_dsp.py`) extracts a **143-dimensional feature vector** (spectral power, log scaling, RMS, skewness, kurtosis) per window.
5. A lightweight **TensorFlow Lite** model (~2,700 parameters) classifies the window into one of 4 states: **Blink**, **Look-Left**, **Look-Right**, or **Background**.
6. The Pygame interface translates directional signals into on-screen navigation across 6 TD Snap-inspired question words (*who, what, where, when, why, how*), triggers selection on deliberate blinks, and executes both Text-to-Speech (TTS) and HID keyboard output.

---

### Setup Instructions

There are two main phases:
- **Phase A:** Train the model once on subject EEG data to generate `brain_keyboard_model.tflite`.
- **Phase B:** Launch the real-time runtime with the headset connected.

---

#### 1. Hardware & Network Setup

1. **Muse 2 Headband:** Ensure it is charged and powered on.
2. **Mind Monitor:** Install Mind Monitor on your mobile device (the required mobile relay app).
3. **Network Configuration:** Both your phone and laptop must be on the same local network with client-to-client traffic enabled. *Recommendation: Enable Personal Hotspot on your phone and connect your laptop to it.*

---

#### 2. Software Installation

> **Note:** Python 3.11 is required. Newer Python versions may cause compatibility issues with TensorFlow.

##### Windows

```cmd
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

```

*(Allow Windows Security / Firewall access for port 5000 when prompted on the first run.)*

##### macOS

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

```

**Required macOS Permissions:**

1. Open **System Settings → Privacy & Security**.
2. Under both **Accessibility** and **Input Monitoring**, add and grant permissions to your terminal application (Terminal, iTerm, or VS Code). *Required for HID keystroke simulation.*
3. Restart your terminal application to apply changes.

---

#### 3. Model Training (One-Time Setup)

1. Place trial CSV files inside `cursorselection_data/<subject_folder>/`. Each folder should contain 5 trials per class (20 files total):
* `background_1.csv` ... `background_5.csv`
* `blinking_1.csv` ... `blinking_5.csv`
* `left_1.csv` ... `left_5.csv`
* `right_1.csv` ... `right_5.csv`


2. In `train_and_export_model.py`, set `DATA_DIR` on line 24 to your target directory:
```python
DATA_DIR = "cursorselection_data/XQ"

```


3. Execute the training script:
```bash
python train_and_export_model.py

```



**Training Process:**

* Slices raw data into 2-second (512-sample) windows with a 1-second step.
* Generates 143 spectral/statistical features per window via Edge Impulse-style DSP.
* Performs leave-one-file-out validation (files 1–4 for training, file 5 for validation).
* Exports `brain_keyboard_saved_model.keras`, `brain_keyboard_saved_model/`, and `brain_keyboard_model.tflite`.
* Prints accuracy metrics and a confusion matrix upon completion.

---

#### 4. OSC Connectivity Check

Verify that local UDP streaming is functioning before running the full interface:

```bash
python test_osc.py

```

The terminal will display your machine's IP address:

```text
Mac local IP : 192.168.1.42
Listening on : 0.0.0.0:5000 (UDP)

```

---

#### 5. Configure Mind Monitor

1. Open **Mind Monitor** on your mobile device and tap **Settings**.
2. Set **OSC Stream Target IP** to your laptop's IP address (from Step 4).
3. Set **OSC Stream Port** to `5000`.
4. Ensure the stream is set to **Raw EEG** (`/muse/eeg`).
5. Toggle **OSC Stream** to **ON** and verify all 4 channels (TP9, AF7, AF8, TP10) show good signal quality.

---

#### 6. Run the Real-Time Keyboard

Start the virtual keyboard application:

```bash
python virtualkeyboard.py

```

* System plays an initial audio diagnostic: *"Virtual keyboard ready"*.
* Pygame launches the interactive grid displaying six target words.
* Incoming OSC packets are processed in 2-second windows to drive navigation and word selection.

---

### Repository Structure

```text
├── assets/word_images/      # UI asset files for keyboard interface
├── common/                  # Shared helper scripts and utilities
├── cursorselection_data/    # Subject EEG datasets organized by folder
├── paper/                   # Latex source files and paper documentation
├── dsp.py                   # Feature extraction logic (143-dim DSP)
├── dsp_lite.py              # Lightweight DSP module
├── shared_dsp.py            # Shared signal processing functions
├── test_osc.py              # Diagnostic script to test local OSC network connection
├── train_and_export_model.py # Model training and TFLite conversion pipeline
└── virtualkeyboard.py       # Main runtime app (OSC server, TFLite inference, Pygame UI)

```

---

### Citation & Acknowledgment

If you find this codebase or research useful, please consider citing our work:

```bibtex
@inproceedings{vicol2026controlwithmind,
  title={Control with Mind: A Lightweight Consumer-EEG Framework for Assistive Communication},
  author={Vicol, Alexander and Yang, Xueqi and Yang, Bingxuan and Mann, Steve},
  booktitle={39th IEEE International Symposium on Computer-Based Medical Systems (CBMS)},
  year={2026}
}

```

*Special thanks to **MannLab Canada Inc.** and **Holland Bloorview Kids Rehabilitation Hospital** for their support.*

```

```