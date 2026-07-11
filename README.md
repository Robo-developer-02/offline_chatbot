# Offline Speech-to-Speech Chatbot (RPi5)

Fully offline, general-purpose (non-RAG) voice chatbot.

**Stack**
- STT: whisper.cpp (`base.en` model)
- LLM: Qwen2.5-1.5B-Instruct (GGUF, Q4_K_M) via llama.cpp server
- TTS: Piper (`en_US-lessac-medium` voice)

## 1. Setup

```bash
chmod +x setup.sh
./setup.sh
```

This builds whisper.cpp and llama.cpp, downloads the Qwen2.5-1.5B GGUF and a
Piper voice, and creates a Python venv with `sounddevice`/`numpy`/`requests`.

## 2. Start the LLM server (separate terminal / systemd service)

```bash
~/offline_bot/llama.cpp/build/bin/llama-server \
    -m ~/offline_bot/llama.cpp/models/qwen2.5-1.5b-instruct-q4_k_m.gguf \
    -c 4096 --port 8080
```

## 3. Run the chatbot

```bash
cd ~/offline_bot
source venv/bin/activate
python speech_chatbot.py
```

Press Enter to start recording, speak, press Enter again to stop. The bot
transcribes, replies via the LLM, and speaks the answer back.

## Notes / next steps

- **Push-to-talk by design** — no self-listening/echo issues since mic and
  speaker are never active at the same time. Once this is stable, this can be
  upgraded to auto-VAD (like your Lucy/RoboBot noise-floor calibration
  approach) for hands-free operation.
- **Hindi support**: swap `WHISPER_MODEL` to the multilingual `base` (or
  `small`) ggml model, set `WHISPER_LANG = "hi"` (or `"auto"`), and use a
  Hindi Piper voice (e.g. `hi_IN-*`) instead of `en_US-lessac-medium`.
- **Performance on RPi5**: Q4_K_M for a 1.5B model should give sub-second to
  a few seconds per response depending on token count — no GPU needed. If
  it's too slow, try `Q4_0` (faster, slightly lower quality) or reduce
  `max_tokens` in `chat_llm()`.
- **Systemd deployment**: wrap `speech_chatbot.py` in a systemd user service
  the same way you did for Lucy (`nyla.service`) — just make sure
  `llama-server` is a separate service/unit that starts first.
