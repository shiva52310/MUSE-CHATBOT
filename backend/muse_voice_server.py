import json
import io
import wave
import urllib.request
import urllib.error
import subprocess
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST = "0.0.0.0"
PORT = 8080

WHISPER_URL = "http://127.0.0.1:9000/transcribe"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
TTS_URL = "http://127.0.0.1:8000/tts"

MODEL = "qwen2.5:3b"

SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2

SYSTEM_PROMPT = (
    "You are MUSE, a helpful voice assistant. "
    "Answer naturally, conversationally and concisely. "
    "Keep spoken answers short unless more detail is requested."
)

conversation = []
conversation_lock = threading.Lock()


# ---------------------------------------------------------
# AUDIO: PCM -> WAV
# ---------------------------------------------------------

def pcm_to_wav(pcm_data):
    buffer = io.BytesIO()

    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(CHANNELS)
        wav.setsampwidth(SAMPLE_WIDTH)
        wav.setframerate(SAMPLE_RATE)
        wav.writeframes(pcm_data)

    return buffer.getvalue()


# ---------------------------------------------------------
# WHISPER
# ---------------------------------------------------------

def transcribe(pcm_data):
    wav_data = pcm_to_wav(pcm_data)

    boundary = "----MUSEBoundary123456"

    body = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="file"; filename="audio.wav"\r\n'
        "Content-Type: audio/wav\r\n\r\n"
    ).encode() + wav_data + f"\r\n--{boundary}--\r\n".encode()

    req = urllib.request.Request(
        WHISPER_URL,
        data=body,
        headers={
            "Content-Type": f"multipart/form-data; boundary={boundary}"
        },
        method="POST"
    )

    with urllib.request.urlopen(req, timeout=120) as response:
        result = json.loads(response.read().decode())

    return result.get("text", "").strip()


# ---------------------------------------------------------
# OLLAMA
# ---------------------------------------------------------

def ask_ollama(user_text):
    global conversation

    with conversation_lock:
        conversation.append({
            "role": "user",
            "content": user_text
        })

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT}
        ] + conversation[-10:]

        payload = json.dumps({
            "model": MODEL,
            "messages": messages,
            "stream": False
        }).encode()

        req = urllib.request.Request(
            OLLAMA_URL,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        with urllib.request.urlopen(req, timeout=180) as response:
            result = json.loads(response.read().decode())

        reply = result["message"]["content"].strip()

        conversation.append({
            "role": "assistant",
            "content": reply
        })

        return reply


# ---------------------------------------------------------
# EDGE TTS -> MP3
# ---------------------------------------------------------

def generate_mp3(text):
    payload = json.dumps({"text": text}).encode()

    req = urllib.request.Request(
        TTS_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    with urllib.request.urlopen(req, timeout=120) as response:
        return response.read()


# ---------------------------------------------------------
# MP3 -> RAW PCM USING FFMPEG
# ---------------------------------------------------------

def convert_mp3_to_pcm(mp3_data):

    FFMPEG_PATH = r"C:\Users\SHIVA\Downloads\ffmpeg-9.1-essentials_build\ffmpeg-9.1-essentials_build\bin\ffmpeg.exe"

    process = subprocess.run(
        [
            FFMPEG_PATH,
            "-hide_banner",
            "-loglevel", "error",
            "-i", "pipe:0",
            "-f", "s16le",
            "-acodec", "pcm_s16le",
            "-ar", str(SAMPLE_RATE),
            "-ac", str(CHANNELS),
            "pipe:1"
        ],
        input=mp3_data,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=120
    )

    if process.returncode != 0:
        error = process.stderr.decode(errors="ignore")
        raise RuntimeError(f"FFmpeg conversion failed: {error}")

    return process.stdout

# ---------------------------------------------------------
# HTTP SERVER
# ---------------------------------------------------------

class MuseHandler(BaseHTTPRequestHandler):

    def send_json(self, data, status=200):
        output = json.dumps(data).encode()

        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(output)))
        self.end_headers()
        self.wfile.write(output)

    def send_audio(self, pcm_data):
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(pcm_data)))
        self.send_header("X-Audio-Format", "PCM")
        self.send_header("X-Sample-Rate", str(SAMPLE_RATE))
        self.send_header("X-Channels", str(CHANNELS))
        self.send_header("X-Bits-Per-Sample", "16")
        self.end_headers()
        self.wfile.write(pcm_data)

    def do_POST(self):

        try:

            content_length = int(self.headers.get("Content-Length", 0))
            data = self.rfile.read(content_length)

            # ---------------------------------------------
            # /voice: AUDIO -> TEXT -> LLM -> TEXT
            # ---------------------------------------------

            if self.path == "/voice":

                print("\n[MUSE] Audio received")

                heard = transcribe(data)

                if not heard:
                    self.send_json({
                        "heard": "",
                        "reply": "I couldn't hear you. Please try again."
                    })
                    return

                print("[STT]", heard)

                reply = ask_ollama(heard)

                print("[MUSE]", reply)

                self.send_json({
                    "heard": heard,
                    "reply": reply
                })

            # ---------------------------------------------
            # /tts: TEXT -> MP3 -> PCM
            # ---------------------------------------------

            elif self.path == "/tts":

                try:
                    request_data = json.loads(data.decode())
                    text = request_data.get("text", "").strip()

                    if not text:
                        self.send_json({"error": "Text is empty"}, 400)
                        return

                    print("[TTS] Generating:", text)

                    mp3_data = generate_mp3(text)

                    pcm_data = convert_mp3_to_pcm(mp3_data)

                    print(
                        f"[TTS] PCM ready: {len(pcm_data)} bytes"
                    )

                    self.send_audio(pcm_data)

                except Exception as e:
                    print("[TTS ERROR]", e)
                    self.send_json({"error": str(e)}, 500)

            # ---------------------------------------------
            # /reset: CLEAR CONVERSATION
            # ---------------------------------------------

            elif self.path == "/reset":

                global conversation

                with conversation_lock:
                    conversation = []

                self.send_json({"status": "conversation cleared"})

            else:
                self.send_json({"error": "Unknown endpoint"}, 404)

        except Exception as e:

            print("[SERVER ERROR]", e)

            try:
                self.send_json({"error": str(e)}, 500)
            except Exception:
                pass

    def log_message(self, format, *args):
        print("[HTTP]", format % args)


# ---------------------------------------------------------
# START
# ---------------------------------------------------------

if __name__ == "__main__":

    print("=" * 50)
    print("MUSE VOICE SERVER")
    print("=" * 50)
    print(f"Listening: http://{HOST}:{PORT}")
    print("Endpoints:")
    print("  POST /voice  -> PCM audio to text reply JSON")
    print("  POST /tts    -> text to raw PCM audio")
    print("  POST /reset  -> clear conversation")
    print("=" * 50)

    server = ThreadingHTTPServer((HOST, PORT), MuseHandler)
    server.serve_forever()