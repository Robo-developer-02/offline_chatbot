#!/usr/bin/env python3
"""
Offline Speech-to-Speech Chatbot for Raspberry Pi 5
Stack: whisper.cpp (STT) -> Qwen2.5-1.5B-Instruct via llama.cpp server (LLM) -> Piper (TTS)

Mode: push-to-talk (press Enter to start recording, press Enter again to stop).
This avoids self-listening/echo issues entirely since mic capture and
speaker playback never overlap.

Prereqs: run setup.sh first, and start the llama.cpp server separately:
    llama.cpp/build/bin/llama-server -m llama.cpp/models/qwen2.5-1.5b-instruct-q4_k_m.gguf -c 4096 --port 8080
"""

import subprocess
import tempfile
import wave
import os
import sys
import requests
import numpy as np
import sounddevice as sd

# ---------------------------------------------------------------------------
# Config — adjust paths if you installed to a different location
# ---------------------------------------------------------------------------
ROOT = os.path.expanduser("~/Desktop/offline_bot")

WHISPER_BIN = f"{ROOT}/whisper.cpp/build/bin/whisper-cli"
WHISPER_MODEL = f"{ROOT}/whisper.cpp/models/ggml-base.en.bin"
WHISPER_LANG = "en"          # set to "hi" for Hindi, or "auto" for auto-detect

LLAMA_SERVER_URL = "http://127.0.0.1:8080/v1/chat/completions"

PIPER_BIN = f"{ROOT}/piper/piper/piper"
PIPER_VOICE = f"{ROOT}/piper/en_US-lessac-medium.onnx"

SAMPLE_RATE = 16000           # target rate required by whisper.cpp
MIC_SAMPLE_RATE = 48000       # native rate of the USB mic (confirmed via query_devices) — recorded at this rate then resampled down
MAX_HISTORY_TURNS = 6         # keep last N user+assistant turn pairs for context

# sounddevice index for the mic — confirmed via `python3 -c "import sounddevice as sd; print(sd.query_devices())"`
# (USB Composite Device / hw:3,0). Re-check this if you plug in a different mic or reboot with different USB ordering.
INPUT_DEVICE = 2

SYSTEM_PROMPT = (
    "You are a helpful, friendly voice assistant. Always answer in 2-3 "
    "short sentences maximum, since your answers are spoken aloud. Be "
    "direct and concise. Never use lists, markdown, or special formatting."
)

# ---------------------------------------------------------------------------
# Recording (push-to-talk)
# ---------------------------------------------------------------------------
def record_audio() -> str:
    """Record from mic until user presses Enter again. Returns path to a wav file."""
    print("\n[Press Enter to start recording]")
    input()
    print("Recording... [Press Enter to stop]")

    frames = []

    def callback(indata, frame_count, time_info, status):
        if status:
            print(f"Mic status: {status}", file=sys.stderr)
        frames.append(indata.copy())

    stream = sd.InputStream(
        samplerate=MIC_SAMPLE_RATE, channels=1, dtype="int16",
        device=INPUT_DEVICE, callback=callback
    )
    with stream:
        input()  # blocks until Enter is pressed again, recording continues via callback

    audio = np.concatenate(frames, axis=0) if frames else np.zeros((0, 1), dtype="int16")
    audio = audio.flatten()

    # Resample from mic's native rate (48kHz) down to whisper.cpp's required 16kHz
    if MIC_SAMPLE_RATE != SAMPLE_RATE and len(audio) > 0:
        duration = len(audio) / MIC_SAMPLE_RATE
        n_target_samples = int(duration * SAMPLE_RATE)
        x_old = np.linspace(0, duration, num=len(audio))
        x_new = np.linspace(0, duration, num=n_target_samples)
        audio = np.interp(x_new, x_old, audio).astype(np.int16)

    tmp_path = tempfile.mktemp(suffix=".wav")
    with wave.open(tmp_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # int16
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(audio.tobytes())

    return tmp_path


# ---------------------------------------------------------------------------
# STT — whisper.cpp
# ---------------------------------------------------------------------------
def transcribe(wav_path: str) -> str:
    out_prefix = wav_path.replace(".wav", "")
    cmd = [
        WHISPER_BIN,
        "-m", WHISPER_MODEL,
        "-f", wav_path,
        "-l", WHISPER_LANG,
        "-otxt",
        "-of", out_prefix,
        "-nt",          # no timestamps in output
    ]
    subprocess.run(cmd, check=True, capture_output=True)

    txt_path = out_prefix + ".txt"
    if not os.path.exists(txt_path):
        return ""
    with open(txt_path, "r") as f:
        text = f.read().strip()

    os.remove(wav_path)
    os.remove(txt_path)
    return text


# ---------------------------------------------------------------------------
# LLM — Qwen2.5-1.5B-Instruct via llama.cpp server (OpenAI-compatible API)
# ---------------------------------------------------------------------------
def chat_llm(history: list) -> str:
    payload = {
        "model": "qwen2.5-1.5b-instruct",
        "messages": history,
        "temperature": 0.7,
        "max_tokens": 60,
    }
    resp = requests.post(LLAMA_SERVER_URL, json=payload, timeout=60)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


# ---------------------------------------------------------------------------
# TTS — Piper
# ---------------------------------------------------------------------------
def speak(text: str):
    if not text:
        return
    wav_path = tempfile.mktemp(suffix=".wav")
    cmd = [PIPER_BIN, "--model", PIPER_VOICE, "--output_file", wav_path]
    subprocess.run(cmd, input=text.encode("utf-8"), check=True, capture_output=True)

    subprocess.run(["aplay", "-q", wav_path], check=True)
    os.remove(wav_path)


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------
def main():
    history = [{"role": "system", "content": SYSTEM_PROMPT}]

    print("Offline Speech-to-Speech Chatbot ready. Ctrl+C to quit.")
    while True:
        try:
            wav_path = record_audio()
            print("Transcribing...")
            user_text = transcribe(wav_path)
            if not user_text:
                print("(nothing heard, try again)")
                continue
            print(f"You said: {user_text}")

            history.append({"role": "user", "content": user_text})

            print("Thinking...")
            reply = chat_llm(history)
            print(f"Bot: {reply}")
            history.append({"role": "assistant", "content": reply})

            # trim history to last N turns (+ system prompt)
            if len(history) > (2 * MAX_HISTORY_TURNS + 1):
                history = [history[0]] + history[-(2 * MAX_HISTORY_TURNS):]

            speak(reply)

        except KeyboardInterrupt:
            print("\nExiting.")
            break
        except subprocess.CalledProcessError as e:
            print(f"Subprocess error: {e.stderr.decode(errors='ignore') if e.stderr else e}")
        except requests.RequestException as e:
            print(f"LLM server error (is llama-server running on :8080?): {e}")


if __name__ == "__main__":
    main()