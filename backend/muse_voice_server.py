#!/usr/bin/env python3
"""MUSE English-only orchestration server: ESP32 PCM -> Whisper -> Ollama -> Edge TTS."""

import io
from queue import Queue, Empty
import json
import os
import re
import shutil
import subprocess
import threading
import time
import wave
import urllib.error
import urllib.request
from datetime import datetime, timezone, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from ai_engine import generate_response, stream_response, load_knowledge

HOST, PORT = "0.0.0.0", 8080
WHISPER_URL = "http://127.0.0.1:9000/transcribe"
EDGE_TTS_URL = "http://127.0.0.1:8000/tts"
MODEL = "qwen2.5:3b"
RATE, CHANNELS, WIDTH = 16000, 1, 2
MAX_AUDIO_BYTES = RATE * CHANNELS * WIDTH * 11
IST = timezone(timedelta(hours=5, minutes=30))

# Response style and length are controlled by BASE_SYSTEM_PROMPT in ai_engine.py.

conversation = []
conversation_lock = threading.Lock()
latest_text = {"heard": "", "reply": ""}
latest_text_lock = threading.Lock()


def post_json(url, payload, timeout=60):
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json", "Connection": "close"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read()


def pcm_to_wav(pcm):
    if not pcm or len(pcm) % 2:
        raise ValueError(f"Invalid 16-bit PCM length: {len(pcm)} bytes")
    output = io.BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(CHANNELS)
        wav_file.setsampwidth(WIDTH)
        wav_file.setframerate(RATE)
        wav_file.writeframes(pcm)
    return output.getvalue()


def transcribe(pcm):
    wav_data = pcm_to_wav(pcm)
    boundary = "----MUSEFormBoundary7MA4YWxkTrZu0gW"
    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="muse.wav"\r\n'
        "Content-Type: audio/wav\r\n\r\n"
    ).encode("ascii") + wav_data + f"\r\n--{boundary}--\r\n".encode("ascii")

    request = urllib.request.Request(
        WHISPER_URL,
        data=body,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "Connection": "close",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        result = json.loads(response.read().decode("utf-8"))

    if result.get("error"):
        print(f"[WHISPER NOTICE] {result['error']}")
    return str(result.get("text", "")).strip(), result


def clock_answer(text):
    lowered = text.lower()
    now = datetime.now(IST)
    time_question = bool(re.search(r"\b(time|clock)\b|what time|current time", lowered))
    date_question = bool(re.search(r"\b(date|today's date|what is the date)\b", lowered))
    day_question = bool(re.search(r"\b(what day|which day)\b", lowered))

    if not (time_question or date_question or day_question):
        return None

    parts = []
    if day_question or date_question:
        parts.append(now.strftime("%A, %d %B %Y"))
    if time_question:
        parts.append(now.strftime("%I:%M %p") + " IST")
    return ". ".join(parts) + "."


def ask_ollama(user_text):
    """Generate a reply through ai_engine.py, which injects local knowledge files."""
    global conversation
    with conversation_lock:
        answer = generate_response(
            user_message=user_text,
            conversation_history=conversation,
        )
        conversation.append({"role": "user", "content": user_text})
        conversation.append({"role": "assistant", "content": answer})
        if len(conversation) > 8:
            del conversation[:-8]
        return answer


def mp3_to_pcm(mp3_data):
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        candidates = [
            r"C:\Users\SHIVA\Downloads\ffmpeg-9.1-essentials_build\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe",
            r"C:\ffmpeg\bin\ffmpeg.exe",
        ]
        ffmpeg = next((path for path in candidates if os.path.isfile(path)), None)
    if not ffmpeg:
        raise RuntimeError("FFmpeg not found. Add ffmpeg.exe to PATH.")

    process = subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error",
            "-i", "pipe:0",
            "-f", "s16le", "-acodec", "pcm_s16le",
            "-ar", str(RATE), "-ac", str(CHANNELS), "pipe:1",
        ],
        input=mp3_data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=45,
    )
    if process.returncode:
        raise RuntimeError(process.stderr.decode(errors="ignore"))
    return process.stdout


def make_speech(text):
    mp3_data = post_json(EDGE_TTS_URL, {"text": text}, timeout=60)
    if not mp3_data:
        raise RuntimeError("Edge TTS returned an empty audio response")
    return mp3_to_pcm(mp3_data)


def split_complete_sentences(buffer):
    """Return completed spoken sentences and the uncompleted tail."""
    parts = re.split(r'(?<=[.!?])\s+', buffer.strip())
    if len(parts) <= 1:
        return [], buffer
    complete = [part.strip() for part in parts[:-1] if part.strip()]
    tail = parts[-1]
    return complete, tail


def stream_voice_reply(handler, heard, direct_text=None):
    """
    Stream raw 16 kHz/16-bit mono PCM to the ESP32.
    Ollama keeps generating in a producer thread while this handler converts
    completed sentences with Edge TTS and writes each audio segment immediately.
    """
    global conversation

    with conversation_lock:
        history = list(conversation)

    sentence_queue = Queue()
    sentinel = object()
    full_answer = []
    producer_error = []

    def produce_sentences():
        pending = ""
        try:
            source = [direct_text] if direct_text is not None else stream_response(heard, history)
            for token in source:
                full_answer.append(token)
                pending += token
                sentences, pending = split_complete_sentences(pending)
                for sentence in sentences:
                    sentence = clean_for_speech(sentence)
                    if sentence:
                        sentence_queue.put(sentence)

            tail = clean_for_speech(pending)
            if tail:
                sentence_queue.put(tail)
        except Exception as exc:
            producer_error.append(exc)
            if not full_answer:
                sentence_queue.put(
                    "I heard you, but my AI engine is temporarily unavailable."
                )
        finally:
            sentence_queue.put(sentinel)

    def clean_for_speech(text):
        # Reuse the same spoken-text cleanup as the normal AI response.
        from ai_engine import clean_spoken_answer
        return clean_spoken_answer(text)

    # Headers are sent only after successful transcription. No Content-Length
    # is used: closing the connection marks the end of the PCM stream.
    handler.send_response(200)
    handler.send_header("Content-Type", "application/octet-stream")
    handler.send_header("X-Audio-Format", "PCM")
    handler.send_header("X-Sample-Rate", str(RATE))
    handler.send_header("X-Channels", str(CHANNELS))
    handler.send_header("X-Bits-Per-Sample", "16")
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler.wfile.flush()

    producer = threading.Thread(target=produce_sentences, daemon=True)
    producer.start()

    spoken_count = 0
    try:
        while True:
            item = sentence_queue.get()
            if item is sentinel:
                break
            print(f"[STREAM TTS] Starting sentence: {item[:100]}")
            tts_started = time.perf_counter()
            pcm = make_speech(item)
            if pcm:
                handler.wfile.write(pcm)
                handler.wfile.flush()
                spoken_count += 1
                print(
                    f"[STREAM TTS] Sent sentence {spoken_count}: "
                    f"{len(pcm)} bytes in {(time.perf_counter()-tts_started)*1000:.0f} ms"
                )
    except (BrokenPipeError, ConnectionResetError):
        print("[STREAM] ESP32 disconnected during playback")
    except Exception as exc:
        print(f"[STREAM ERROR] {type(exc).__name__}: {exc}")
    finally:
        producer.join(timeout=2)
        handler.close_connection = True

    answer = "".join(full_answer).strip()
    if not answer and producer_error:
        answer = "I heard you, but my AI engine is temporarily unavailable."
    if answer:
        with latest_text_lock:
            latest_text["heard"] = heard
            latest_text["reply"] = answer
        print(f"\n========== MUSE TEXT ==========")
        print(f"YOU: {heard}")
        print(f"MUSE: {answer}")
        print("===============================\n")
        with conversation_lock:
            conversation.extend([
                {"role": "user", "content": heard},
                {"role": "assistant", "content": answer},
            ])
            if len(conversation) > 8:
                del conversation[:-8]

    print(f"[STREAM] Finished. Sent {spoken_count} sentence(s).")


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def send_json(self, obj, status=200):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)
        self.close_connection = True

    def do_GET(self):
        if self.path == "/last-text":
            with latest_text_lock:
                snapshot = dict(latest_text)
            return self.send_json(snapshot)
        if self.path == "/":
            return self.send_json({
                "status": "ok",
                "service": "MUSE English-only",
                "model": MODEL,
            })
        return self.send_json({"error": "Not found"}, 404)

    def do_POST(self):
        started = time.perf_counter()
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if size <= 0:
                return self.send_json({"error": "Empty request body"}, 400)
            if self.path in ("/voice", "/voice-stream") and size > MAX_AUDIO_BYTES:
                return self.send_json({"error": "Audio exceeds 11-second limit"}, 413)

            data = self.rfile.read(size)
            if len(data) != size:
                return self.send_json({"error": "Incomplete request body"}, 400)

            if self.path in ("/voice", "/voice-stream"):
                if len(data) % 2:
                    return self.send_json({"error": "PCM must contain complete 16-bit samples"}, 400)

                audio_seconds = len(data) / (RATE * CHANNELS * WIDTH)
                print(f"\n[MUSE] Audio received: {len(data)} bytes ({audio_seconds:.2f}s)")

                stage = time.perf_counter()
                try:
                    heard, diagnostics = transcribe(data)
                except Exception as exc:
                    print(f"[WHISPER CONNECTION ERROR] {type(exc).__name__}: {exc}")
                    return self.send_json({
                        "heard": "",
                        "reply": "I'm having trouble reaching speech recognition. Please try again.",
                        "error": str(exc),
                    }, 503)

                print(
                    f"[TIME] Whisper request: {(time.perf_counter()-stage)*1000:.0f} ms | "
                    f"heard={heard!r} | diagnostics={diagnostics}"
                )

                if not heard:
                    with latest_text_lock:
                        latest_text["heard"] = ""
                        latest_text["reply"] = "I couldn't hear that clearly. Please speak a little louder and try again."
                    return self.send_json({
                        "heard": "",
                        "reply": "I couldn't hear that clearly. Please speak a little louder and try again.",
                    })

                if self.path == "/voice-stream":
                    with latest_text_lock:
                        latest_text["heard"] = heard
                        latest_text["reply"] = ""
                    direct_reply = clock_answer(heard)
                    # Clock answers bypass Ollama but use the same PCM stream.
                    stream_voice_reply(self, heard, direct_text=direct_reply)
                    print(f"[TIME] Total /voice-stream: {(time.perf_counter()-started)*1000:.0f} ms")
                    return

                reply = clock_answer(heard)
                if reply is None:
                    stage = time.perf_counter()
                    try:
                        reply = ask_ollama(heard)
                    except Exception as exc:
                        print(f"[OLLAMA ERROR] {type(exc).__name__}: {exc}")
                        return self.send_json({
                            "heard": heard,
                            "reply": "I heard you, but my AI engine is temporarily unavailable.",
                            "error": str(exc),
                        }, 503)
                    print(f"[TIME] Ollama: {(time.perf_counter()-stage)*1000:.0f} ms")

                self.send_json({"heard": heard, "reply": reply})
                print(f"[TIME] Total /voice: {(time.perf_counter()-started)*1000:.0f} ms")
                return

            if self.path == "/tts":
                request_data = json.loads(data.decode("utf-8"))
                speech_text = str(request_data.get("text", "")).strip()
                if not speech_text:
                    return self.send_json({"error": "Text is empty"}, 400)

                print(f"[TTS] Generating: {speech_text[:90]}")
                stage = time.perf_counter()
                try:
                    pcm = make_speech(speech_text)
                except Exception as exc:
                    print(f"[TTS ERROR] {type(exc).__name__}: {exc}")
                    return self.send_json({"error": f"TTS failed: {exc}"}, 503)

                print(
                    f"[TIME] TTS+convert: {(time.perf_counter()-stage)*1000:.0f} ms | "
                    f"{len(pcm)} PCM bytes"
                )
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(pcm)))
                self.send_header("X-Audio-Format", "PCM")
                self.send_header("X-Sample-Rate", str(RATE))
                self.send_header("X-Channels", str(CHANNELS))
                self.send_header("X-Bits-Per-Sample", "16")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(pcm)
                self.close_connection = True
                return

            if self.path == "/reset":
                global conversation
                with conversation_lock:
                    conversation = []
                return self.send_json({"status": "conversation cleared"})

            return self.send_json({"error": "Not found"}, 404)

        except (BrokenPipeError, ConnectionResetError) as exc:
            print(f"[CLIENT DISCONNECTED] {type(exc).__name__}: {exc}")
        except Exception as exc:
            print(f"[SERVER ERROR] {type(exc).__name__}: {exc}")
            try:
                self.send_json({"error": str(exc)}, 500)
            except Exception:
                pass

    def log_message(self, fmt, *args):
        print("[HTTP]", fmt % args)


class MuseHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


if __name__ == "__main__":
    print("=" * 54)
    print("MUSE ENGLISH-ONLY VOICE SERVER :8080")
    print("Whisper :9000 | Ollama :11434 | Edge TTS :8000")
    knowledge_text = load_knowledge()
    print(f"Knowledge loaded: {len(knowledge_text)} characters")
    if not knowledge_text:
        print(f"[WARNING] No .txt/.md knowledge files found in: {os.path.join(os.path.dirname(__file__), 'knowledge')}")
    print("=" * 54)
    server = MuseHTTPServer((HOST, PORT), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[MUSE] Shutting down...")
    finally:
        server.server_close()
