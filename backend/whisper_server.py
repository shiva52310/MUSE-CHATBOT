#!/usr/bin/env python3
"""MUSE English-only Faster-Whisper speech-to-text service."""

import io
import os
import site
import time
import wave
from pathlib import Path

import numpy as np
import uvicorn
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
from faster_whisper import WhisperModel

# CUDA DLL configuration
site_packages = Path(site.getusersitepackages())

cuda_dirs = [
    site_packages / "nvidia/cublas/bin",
    site_packages / "nvidia/cuda_runtime/bin",
    site_packages / "nvidia/cuda_nvrtc/bin",
    site_packages / "ctranslate2",
]

dll_handles = []

if hasattr(os, "add_dll_directory"):
    for directory in cuda_dirs:
        if directory.exists():
            dll_handles.append(
                os.add_dll_directory(str(directory))
            )

app = FastAPI(title="MUSE English Whisper")

MODEL_SIZE = "small.en"
SAMPLE_RATE = 16000
MIN_AUDIO_SECONDS = 0.25


def load_model():

    try:
        print(f"[Whisper] Loading {MODEL_SIZE} on CUDA...")

        candidate = WhisperModel(
            MODEL_SIZE,
            device="cuda",
            compute_type="float16"
        )

        # Warm up model
        list(candidate.transcribe(
            np.zeros(SAMPLE_RATE, dtype=np.float32),
            language="en",
            beam_size=1,
            vad_filter=False
        )[0])

        print("[Whisper] CUDA ready (float16)")

        return candidate, "cuda", "float16"

    except Exception as exc:

        print("[Whisper] CUDA unavailable:", repr(exc))
        print("[Whisper] Loading CPU int8 fallback...")

        candidate = WhisperModel(
            MODEL_SIZE,
            device="cpu",
            compute_type="int8",
            cpu_threads=6
        )

        print("[Whisper] CPU fallback ready")

        return candidate, "cpu", "int8"


model, device_name, compute_type = load_model()


@app.get("/")
def health():

    return {
        "status": "ok",
        "service": "MUSE English Whisper",
        "model": MODEL_SIZE,
        "device": device_name,
        "compute_type": compute_type
    }


@app.post("/transcribe")
async def transcribe(file: UploadFile = File(...)):

    started = time.perf_counter()

    try:

        content = await file.read()

        if not content:
            return JSONResponse(
                status_code=400,
                content={
                    "text": "",
                    "error": "Empty upload"
                }
            )

        # Read WAV file
        with wave.open(io.BytesIO(content), "rb") as wf:

            channels = wf.getnchannels()
            width = wf.getsampwidth()
            rate = wf.getframerate()
            frames = wf.getnframes()

            raw = wf.readframes(frames)

        # Validate audio format
        if width != 2 or rate != SAMPLE_RATE or channels < 1:

            return JSONResponse(
                status_code=400,
                content={
                    "text": "",
                    "error": (
                        f"Expected 16-bit PCM at 16000 Hz; "
                        f"received channels={channels}, "
                        f"width={width}, rate={rate}"
                    )
                }
            )

        audio_i16 = np.frombuffer(raw, dtype="<i2")

        if channels > 1:

            if audio_i16.size % channels:
                return JSONResponse(
                    status_code=400,
                    content={
                        "text": "",
                        "error": "Invalid multichannel PCM length"
                    }
                )

            audio_i16 = (
                audio_i16.reshape(-1, channels)
                .mean(axis=1)
                .astype(np.int16)
            )

        # Convert to float audio
        audio = audio_i16.astype(np.float32) / 32768.0

        duration = len(audio) / SAMPLE_RATE

        if duration < MIN_AUDIO_SECONDS:

            return {
                "text": "",
                "error": "Recording too short",
                "duration_seconds": round(duration, 2)
            }

        # Microphone diagnostics
        rms = float(
            np.sqrt(np.mean(np.square(audio)))
        ) if audio.size else 0.0

        peak = float(
            np.max(np.abs(audio))
        ) if audio.size else 0.0

        rms_db = 20.0 * np.log10(max(rms, 1e-8))

        print(
            f"[STT INPUT] {duration:.2f}s | "
            f"{len(content)} WAV bytes | "
            f"RMS={rms:.5f} ({rms_db:.1f} dBFS) | "
            f"peak={peak:.5f}"
        )

        # Detect extremely quiet audio
        if peak < 0.001 or rms < 0.00015:

            elapsed = int(
                (time.perf_counter() - started) * 1000
            )

            print("[STT] Audio level extremely low")

            return {
                "text": "",
                "language": "en",
                "duration_ms": elapsed,
                "duration_seconds": round(duration, 2),
                "rms": round(rms, 6),
                "peak": round(peak, 6),
                "error": "Audio level too low"
            }

        # Gentle gain correction for quiet recordings
        if 0.00015 <= rms < 0.035:

            gain = min(
                4.0,
                0.08 / max(rms, 1e-8)
            )

            audio = np.clip(
                audio * gain,
                -1.0,
                1.0
            )

            print(
                f"[STT] Applied quiet-audio gain: {gain:.2f}x"
            )

        # English-only transcription
        # VAD disabled during microphone diagnosis
        segments, info = model.transcribe(

            audio,

            language="en",

            beam_size=3,

            best_of=3,

            temperature=0.0,

            vad_filter=False,

            condition_on_previous_text=False,

            no_speech_threshold=0.6,

            log_prob_threshold=-1.0,

            compression_ratio_threshold=2.4
        )

        segment_list = list(segments)

        text = " ".join(
            segment.text.strip()
            for segment in segment_list
        ).strip()

        elapsed = int(
            (time.perf_counter() - started) * 1000
        )

        print(
            f"[STT RESULT] {elapsed} ms | "
            f"language=en | "
            f"language_probability="
            f"{getattr(info, 'language_probability', 0):.2f} | "
            f"segments={len(segment_list)} | "
            f"text={text!r}"
        )

        return {
            "text": text,
            "language": "en",
            "duration_ms": elapsed,
            "duration_seconds": round(duration, 2),
            "rms": round(rms, 6),
            "peak": round(peak, 6),
            "segments": len(segment_list)
        }

    except wave.Error as exc:

        print("[STT WAV ERROR]", repr(exc))

        return JSONResponse(
            status_code=400,
            content={
                "text": "",
                "error": f"Invalid WAV: {exc}"
            }
        )

    except Exception as exc:

        print("[STT ERROR]", repr(exc))

        return JSONResponse(
            status_code=500,
            content={
                "text": "",
                "error": str(exc)
            }
        )


if __name__ == "__main__":

    print(
        f"[Whisper] Starting on 0.0.0.0:9000 | "
        f"{MODEL_SIZE} | {device_name}/{compute_type}"
    )

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=9000,
        log_level="info"
    )