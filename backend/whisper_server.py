#!/usr/bin/env python3

import os
import io
import time
import wave
import numpy as np

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import uvicorn

from faster_whisper import WhisperModel


app = FastAPI(title="MUSE faster-whisper Server")

MODEL_SIZE = "small.en"


# ==========================================
# LOAD WHISPER MODEL
# ==========================================

def init_whisper_model():

    try:
        print("[Whisper] Checking NVIDIA GPU...")

        test_model = WhisperModel(
            MODEL_SIZE,
            device="cuda",
            compute_type="float16"
        )

        dummy = np.zeros(16000, dtype=np.float32)
        list(test_model.transcribe(dummy, beam_size=1)[0])

        print("[Whisper] NVIDIA GPU acceleration enabled!")

        return test_model, "cuda", "float16"

    except Exception as e:

        print("[Whisper] GPU unavailable:", e)
        print("[Whisper] Switching to CPU...")

        cpu_model = WhisperModel(
            MODEL_SIZE,
            device="cpu",
            compute_type="int8",
            cpu_threads=6
        )

        print("[Whisper] CPU model loaded!")

        return cpu_model, "cpu", "int8"


model, device_name, compute_type = init_whisper_model()


# ==========================================
# TRANSCRIPTION
# ==========================================

@app.post("/transcribe")
async def transcribe_audio(file: UploadFile = File(...)):

    start_time = time.time()

    try:

        content = await file.read()

        if len(content) < 44:
            return JSONResponse(
                content={"text": "", "error": "Audio too small"}
            )

        # Read WAV file

        with wave.open(io.BytesIO(content), "rb") as wf:

            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            frames = wf.getnframes()

            raw_audio = wf.readframes(frames)

        duration = frames / sample_rate

        print("\n" + "=" * 50)
        print(f"[AUDIO] Duration: {duration:.2f} seconds")
        print(f"[AUDIO] Channels: {channels}")
        print(f"[AUDIO] Sample rate: {sample_rate}")
        print(f"[AUDIO] Bit depth: {sample_width * 8}")

        # Convert audio to float32

        if sample_width == 2:

            audio = (
                np.frombuffer(raw_audio, dtype=np.int16)
                .astype(np.float32) / 32768.0
            )

        else:
            raise ValueError("Expected 16-bit PCM audio")

        # Convert stereo to mono if necessary

        if channels > 1:
            audio = audio.reshape(-1, channels).mean(axis=1)

        # Check audio levels

        peak = float(np.max(np.abs(audio)))
        rms = float(np.sqrt(np.mean(audio ** 2)))

        print(f"[AUDIO] Peak level: {peak:.4f}")
        print(f"[AUDIO] RMS level: {rms:.4f}")

        if peak < 0.003:
            print("[WARNING] Audio level is extremely low!")

        # ==================================
        # WHISPER TRANSCRIPTION
        # ==================================

        segments, info = model.transcribe(

            audio,

            language="en",

            beam_size=5,
            best_of=5,

            temperature=0.0,

            vad_filter=True,

            vad_parameters={
                "min_silence_duration_ms": 400,
                "speech_pad_ms": 300
            },

            condition_on_previous_text=False,

            no_speech_threshold=0.6,

            log_prob_threshold=-1.0,

            compression_ratio_threshold=2.4
        )

        transcription = " ".join(
            segment.text.strip()
            for segment in segments
        ).strip()

        # ==================================
        # RESULT
        # ==================================

        elapsed = int((time.time() - start_time) * 1000)

        print(f"[RESULT] {transcription}")
        print(f"[TIME] {elapsed} ms")
        print("=" * 50)

        return JSONResponse(
            content={
                "text": transcription,
                "duration_ms": elapsed
            }
        )

    except Exception as e:

        print("[STT ERROR]", e)

        import traceback
        traceback.print_exc()

        return JSONResponse(
            status_code=500,
            content={
                "text": "",
                "error": str(e)
            }
        )


# ==========================================
# HEALTH CHECK
# ==========================================

@app.get("/")
def health_check():

    return {
        "status": "ok",
        "service": "MUSE Whisper Server",
        "model": MODEL_SIZE,
        "device": device_name,
        "compute_type": compute_type
    }


# ==========================================
# START SERVER
# ==========================================

if __name__ == "__main__":

    print("\n==========================================")
    print("       MUSE WHISPER SERVER ONLINE")
    print("==========================================")

    print("Device:", device_name)
    print("Model:", MODEL_SIZE)

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=9000
    )