from fastapi import FastAPI, UploadFile, File
import os
import wave
import uvicorn
import main as muse

app = FastAPI(title="MUSE Voice API")

# Path to save incoming audio for debugging and inspection
DEBUG_AUDIO_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "debug_audio.wav")


@app.post("/voice")
async def process_voice(file: UploadFile = File(...)):
    try:
        audio_data = await file.read()
        file_size = len(audio_data)

        print("\n" + "=" * 55)
        print("          MUSE VOICE API: INCOMING AUDIO           ")
        print("=" * 55)
        print(f"[VOICE API] Received upload from ESP32: {file_size} bytes")

        # Task 9: Save the received audio as debug_audio.wav
        with open(DEBUG_AUDIO_PATH, "wb") as debug_file:
            debug_file.write(audio_data)
        print(f"[VOICE API] Saved audio to: {DEBUG_AUDIO_PATH}")

        # Task 8: Diagnostic logging for WAV properties
        try:
            with wave.open(DEBUG_AUDIO_PATH, "rb") as wf:
                channels = wf.getnchannels()
                sample_width = wf.getsampwidth()
                framerate = wf.getframerate()
                num_frames = wf.getnframes()
                duration = num_frames / float(framerate) if framerate > 0 else 0.0

                print(f"[VOICE API WAV Check]:")
                print(f"  • Sample Rate:  {framerate} Hz (Expected: 16000)")
                print(f"  • Channels:     {channels} (Expected: 1 Mono)")
                print(f"  • Sample Width: {sample_width} bytes ({sample_width * 8}-bit signed PCM)")
                print(f"  • Total Frames: {num_frames} ({duration:.2f} seconds)")

                if channels != 1 or framerate != 16000 or sample_width != 2:
                    print("[VOICE API WARNING] Audio format does not match expected 16kHz Mono 16-bit PCM!")
        except Exception as wav_err:
            print(f"[VOICE API ERROR] Could not parse WAV header: {wav_err}")

        # Task 6: Pass WAV to faster-whisper
        print("\n[VOICE API] Forwarding audio to faster-whisper on port 9000...")
        question = muse.transcribe_audio(DEBUG_AUDIO_PATH)

        if not question:
            print("[VOICE API] Whisper returned no transcription (empty result).")
            return {"error": "No speech detected"}

        print(f"\nYOU: {question}")

        # Task: AI response using Ollama
        print("[VOICE API] Generating AI response with Ollama...")
        answer = muse.ask_muse(question)
        print(f"\nMUSE: {answer}")

        # Task: Speak through laptop speakers
        print("[VOICE API] Synthesizing speech via Edge TTS and playing on laptop...")
        muse.speak(answer)

        print("=" * 55)
        return {
            "transcript": question,
            "response": answer
        }

    except Exception as e:
        print("[VOICE API ERROR]", e)
        import traceback
        traceback.print_exc()
        return {"error": str(e)}


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("          MUSE VOICE API READY ON PORT 7000          ")
    print("=" * 60)
    print("Binding to 0.0.0.0:7000...")
    print("Ensure laptop firewall allows incoming traffic on port 7000.\n")
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=7000
    )
