from fastapi 
import FastAPI, UploadFile, File
import uvicorn
import os

app = FastAPI()

SAVE_DIR = "received_audio"
os.makedirs(SAVE_DIR, exist_ok=True)

@app.post("/upload")
async def upload_audio(file: UploadFile = File(...)):
    path = os.path.join(SAVE_DIR, "esp32_recording.wav")

    data = await file.read()

    with open(path, "wb") as f:
        f.write(data)

    print(f"\n[ESP32] Audio received: {len(data)} bytes")
    print(f"[ESP32] Saved to: {os.path.abspath(path)}")

    return {"status": "success", "bytes": len(data)}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=7001)
    