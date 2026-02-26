"""
test_osc.py — Minimal OSC receiver for diagnosing Mind Monitor connectivity.

Usage:
    python test_osc.py               # Listen and print every OSC message
    python test_osc.py --selftest    # Send a fake /muse/eeg packet to yourself (loopback)
    python test_osc.py --inspect     # Collect 5s of data, then print path/value diagnostics

If --selftest prints "SELF-TEST PASSED", the OSC server code works.
If normal mode prints nothing when Mind Monitor is streaming, the network
path between your phone and Mac is blocked (e.g. campus Wi-Fi client isolation).
"""

import argparse
import socket
import sys
import time
import threading
from collections import defaultdict
from datetime import datetime
from pythonosc import dispatcher, osc_server, udp_client

PORT = 5000
received_count = 0

# --inspect data collection
inspect_data = defaultdict(list)  # { osc_path: [ [v1,v2,...], [v1,v2,...], ... ] }
inspect_lock = threading.Lock()


def get_local_ip():
    """Return the host's local IP on the current network."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "unknown"


def any_handler(address, *args):
    """Print every OSC message received."""
    global received_count
    received_count += 1
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    vals = ", ".join(f"{a:.2f}" if isinstance(a, float) else str(a) for a in args)
    print(f"  [{ts}] {address}  ->  {vals}")


def inspect_handler(address, *args):
    """Silently collect OSC messages for later analysis."""
    global received_count
    received_count += 1
    float_vals = [a for a in args if isinstance(a, (int, float))]
    with inspect_lock:
        inspect_data[address].append(float_vals)


def run_server(handler=None):
    """Start the OSC UDP server on all interfaces."""
    disp = dispatcher.Dispatcher()
    disp.set_default_handler(handler or any_handler)
    server = osc_server.ThreadingOSCUDPServer(("0.0.0.0", PORT), disp)
    server.serve_forever()


def selftest():
    """Send a loopback /muse/eeg packet to prove the server works."""
    print(f"Starting OSC server on UDP port {PORT} ...")
    t = threading.Thread(target=run_server, daemon=True)
    t.start()
    time.sleep(0.5)

    print(f"Sending fake /muse/eeg to 127.0.0.1:{PORT} ...")
    client = udp_client.SimpleUDPClient("127.0.0.1", PORT)
    client.send_message("/muse/eeg", [100.0, 200.0, 300.0, 400.0])
    time.sleep(0.5)

    if received_count > 0:
        print("\n  SELF-TEST PASSED — OSC server received the loopback packet.")
    else:
        print("\n  SELF-TEST FAILED — packet was not received. Port may be in use.")
    sys.exit(0)


def inspect(duration=5):
    """Collect OSC data for `duration` seconds, then print diagnostics."""
    local_ip = get_local_ip()
    print("=" * 60)
    print("  OSC Data Inspector")
    print("=" * 60)
    print(f"  Mac local IP :  {local_ip}")
    print(f"  Listening on :  0.0.0.0:{PORT} (UDP)")
    print(f"  Collecting for {duration} seconds ...")
    print()

    t = threading.Thread(target=run_server, args=(inspect_handler,), daemon=True)
    t.start()
    time.sleep(duration)

    print("=" * 60)
    print(f"  Results after {duration}s  ({received_count} total packets)")
    print("=" * 60)

    if received_count == 0:
        print("\n  NO DATA RECEIVED.")
        print("  Check:")
        print("    1. Mind Monitor is streaming (not just connected)")
        print(f"    2. OSC target IP in Mind Monitor = {local_ip}")
        print(f"    3. OSC port = {PORT}")
        print("    4. Phone and Mac on same Wi-Fi / hotspot")
        sys.exit(1)

    with inspect_lock:
        for path in sorted(inspect_data.keys()):
            samples = inspect_data[path]
            count = len(samples)
            print(f"\n  Path: {path}")
            print(f"    Packets received : {count}")
            print(f"    Rate             : ~{count / duration:.0f} packets/sec")

            if not samples or not samples[0]:
                print("    Values           : (no numeric values)")
                continue

            n_vals = len(samples[0])
            print(f"    Values per packet: {n_vals}")

            # Show first sample
            first = samples[0]
            print(f"    First sample     : {', '.join(f'{v:.4f}' for v in first)}")

            # Compute stats across all samples, per channel
            all_flat = []
            for s in samples:
                all_flat.extend(s)

            if all_flat:
                mn = min(all_flat)
                mx = max(all_flat)
                avg = sum(all_flat) / len(all_flat)
                print(f"    Min (all ch)     : {mn:.4f}")
                print(f"    Max (all ch)     : {mx:.4f}")
                print(f"    Mean (all ch)    : {avg:.4f}")

                # Verdict for EEG paths
                if "eeg" in path.lower():
                    print()
                    if mx > 100:
                        print(f"    VERDICT: Raw EEG (microvolts). Range matches training data.")
                        print(f"    Training expects ~700-900 uV. Your range: {mn:.1f} - {mx:.1f}")
                    elif mx <= 2:
                        print(f"    VERDICT: Normalized / relative values (0-1 range).")
                        print(f"    Training expects ~700-900 uV. THIS DOES NOT MATCH.")
                        print(f"    >> Check Mind Monitor settings for raw EEG output.")
                    else:
                        print(f"    VERDICT: Unclear range ({mn:.1f} - {mx:.1f}).")
                        print(f"    Training expects ~700-900 uV.")

    print()
    sys.exit(0)


def listen():
    """Listen and print all incoming OSC messages."""
    local_ip = get_local_ip()
    print("=" * 55)
    print("  OSC Test Listener")
    print("=" * 55)
    print(f"  Mac local IP :  {local_ip}")
    print(f"  Listening on :  0.0.0.0:{PORT} (UDP)")
    print()
    print("  In Mind Monitor, set:")
    print(f"    OSC Stream Target IP  =  {local_ip}")
    print(f"    OSC Stream Port       =  {PORT}")
    print()
    print("  Waiting for packets (Ctrl+C to quit) ...")
    print("-" * 55)

    run_server()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--selftest", action="store_true",
                        help="Send a loopback packet to verify OSC server works")
    parser.add_argument("--inspect", action="store_true",
                        help="Collect 5s of data and print diagnostics (paths, value ranges)")
    args = parser.parse_args()

    if args.selftest:
        selftest()
    elif args.inspect:
        inspect()
    else:
        listen()
