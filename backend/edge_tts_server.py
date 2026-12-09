#!/usr/bin/env python3
"""MUSE English-only Edge TTS service."""

import io
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from pydantic import BaseModel
import edge_tts
import uvicorn

app = FastAPI(title="MUSE English Edge TTS")

VOICE = "en-US-JennyNeural"
RATE = "+0%"
PITCH = "-2Hz"
VOLUME = "+20%"


class SpeechRequest(BaseModel):
    text: str


@app.get("/")
def health():
    return {
        "status": "ok",
        "service": "MUSE English Edge TTS",
        "voice": VOICE,
        "rate": RATE,
        "pitch": PITCH
    }


@app.post("/tts")
async def tts(req: SpeechRequest):
    text = req.text.strip()

    if not text:
        raise HTTPException(status_code=400, detail="Text is empty")

    try:
        communicate = edge_tts.Communicate(
            text,
            VOICE,
            rate=RATE,
            pitch=PITCH,
            volume=VOLUME
        )

        output = io.BytesIO()

        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                output.write(chunk["data"])

        audio = output.getvalue()

        if not audio:
            raise RuntimeError("Edge TTS returned empty audio")

        print(
            f"[TTS] English/{VOICE} | "
            f"Rate: {RATE} | Pitch: {PITCH} | "
            f"{len(text)} chars | {len(audio)} bytes"
        )

        return Response(content=audio, media_type="audio/mpeg")

    except Exception as exc:
        print("[TTS ERROR]", repr(exc))
        raise HTTPException(status_code=502, detail=str(exc))


if __name__ == "__main__":
    print("[TTS] Starting English-only service on 0.0.0.0:8000")
    print(f"[TTS] Voice: {VOICE} | Rate: {RATE} | Pitch: {PITCH}")

    uvicorn.run(app, host="0.0.0.0", port=8000)