"""
test_osc.py — Minimal OSC receiver for diagnosing Mind Monitor connectivity.

Usage:
    python test_osc.py               # Listen and print every OSC message
    python test_osc.py --selftest    # Send a fake /muse/eeg packet to yourself (loopback)

If --selftest prints "SELF-TEST PASSED", the OSC server code works.
If normal mode prints nothing when Mind Monitor is streaming, the network
path between your phone and Mac is blocked (e.g. campus Wi-Fi client isolation).
"""

import argparse
import socket
import sys
import time
import threading
from datetime import datetime
from pythonosc import dispatcher, osc_server, udp_client

PORT = 5000
received_count = 0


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


def any_handler(address, *args):
    """Print every OSC message received."""
    global received_count
    received_count += 1
    ts = datetime.now().strftime("%H:%M:%S.%f")[:-3]
    vals = ", ".join(f"{a:.2f}" if isinstance(a, float) else str(a) for a in args)
    print(f"  [{ts}] {address}  ->  {vals}")


def run_server():
    """Start the OSC UDP server on all interfaces."""
    disp = dispatcher.Dispatcher()
    disp.set_default_handler(any_handler)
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
    args = parser.parse_args()

    if args.selftest:
        selftest()
    else:
        listen()
