#!/usr/bin/env python3
"""
=============================================================================
MUSE — Local Edge TTS Server for Laptop
=============================================================================
This server provides ultra-fast, high-quality, completely free speech synthesis
for the ESP32 MUSE assistant using Microsoft Edge TTS.

Installation:
  pip install edge-tts fastapi uvicorn

Usage:
  python edge_tts_server.py
  (The server will bind to 0.0.0.0:8000)

Endpoint:
  POST http://<laptop-ip>:8000/tts
  JSON: {"text": "Hello! I am Muse."}
  Response: Raw MP3 audio stream (audio/mpeg)
=============================================================================
"""

import sys
import io
import asyncio
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel

try:
    import edge_tts
except ImportError:
    print("\n[ERROR] edge-tts is not installed!")
    print("Please run: pip install edge-tts fastapi uvicorn\n")
    sys.exit(1)

app = FastAPI(title="MUSE Edge TTS Server")

# High quality natural voices:
# English (US): "en-US-AriaNeural", "en-US-GuyNeural", "en-US-JennyNeural"
VOICE = "en-US-AriaNeural"

class TtsRequest(BaseModel):
    text: str

@app.post("/tts")
async def generate_speech(req: TtsRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty text provided")

    print(f"\n[TTS Request] '{text[:60]}...' ({len(text)} chars)")

    try:
        communicate = edge_tts.Communicate(text, VOICE)
        mp3_buffer = io.BytesIO()

        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                mp3_buffer.write(chunk["data"])

        audio_bytes = mp3_buffer.getvalue()
        print(f"[TTS Generated] {len(audio_bytes)} MP3 bytes delivered.")

        return Response(content=audio_bytes, media_type="audio/mpeg")
    except Exception as e:
        print(f"[TTS Error] {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/")
def health_check():
    return {"status": "ok", "service": "MUSE Edge TTS Server", "voice": VOICE}

if __name__ == "__main__":
    import uvicorn
    print("\n" + "=" * 60)
    print("      MUSE — LOCAL EDGE TTS SERVER READY ON PORT 8000      ")
    print("=" * 60)
    print("Binding to 0.0.0.0:8000...")
    print("Ensure your laptop firewall allows incoming traffic on port 8000.\n")
    uvicorn.run(app, host="0.0.0.0", port=8000)
