import ollama
import requests
import pygame
import tempfile
import os

MODEL = "qwen2.5:3b"
TTS_URL = "http://127.0.0.1:8000/tts"

SYSTEM_PROMPT = """
You are MUSE, a smart, friendly AI assistant.
Give natural, conversational answers.
Keep answers reasonably concise unless asked for detail.
"""

conversation = [{"role": "system", "content": SYSTEM_PROMPT}]

pygame.mixer.init()

def speak(text):
    try:
        response = requests.post(
            TTS_URL,
            json={"text": text},
            timeout=120
        )
        response.raise_for_status()

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as f:
            f.write(response.content)
            audio_path = f.name

        try:
            pygame.mixer.music.load(audio_path)
            pygame.mixer.music.play()

            while pygame.mixer.music.get_busy():
                pygame.time.wait(100)

        finally:
            pygame.mixer.music.stop()
            pygame.mixer.music.unload()

            if os.path.exists(audio_path):
                os.remove(audio_path)

    except Exception as e:
        print("[TTS ERROR]", e)


def ask_muse(question):
    conversation.append({"role": "user", "content": question})

    try:
        response = ollama.chat(
            model=MODEL,
            messages=conversation
        )

        answer = response["message"]["content"]
        conversation.append({"role": "assistant", "content": answer})
        return answer

    except Exception as e:
        conversation.pop()
        print("[OLLAMA ERROR]", e)
        return "I couldn't connect to my AI brain."


def main():
    print("\n========== MUSE AI ONLINE ==========")
    print("Type your question. Type 'exit' to quit.\n")

    while True:
        question = input("YOU: ").strip()

        if question.lower() in ["exit", "quit"]:
            print("MUSE shutting down.")
            break

        if not question:
            continue

        print("\n[MUSE] Thinking...\n")

        answer = ask_muse(question)
        print("MUSE:", answer, "\n")

        speak(answer)


if __name__ == "__main__":
    main()