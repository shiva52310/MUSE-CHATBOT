import ollama
import requests
import pygame
import tempfile
import os

# ==========================================
# CONFIG
# ==========================================

MODEL = "qwen2.5:3b"
TTS_URL = "http://127.0.0.1:8000/tts"

SYSTEM_PROMPT = """wh
You are MUSE, a smart, friendly AI assistant.
Give natural, conversational answers.
Keep answers reasonably concise unless asked for detail.
"""

conversation = [
    {"role": "system", "content": SYSTEM_PROMPT}
]

pygame.mixer.init()


# ==========================================
# TEXT TO SPEECH
# ==========================================

def speak(text):
    audio_path = None

    try:
        response = requests.post(
            TTS_URL,
            json={"text": text},
            timeout=120
        )
        response.raise_for_status()

        with tempfile.NamedTemporaryFile(
            suffix=".mp3",
            delete=False
        ) as f:
            f.write(response.content)
            audio_path = f.name

        pygame.mixer.music.load(audio_path)
        pygame.mixer.music.play()

        while pygame.mixer.music.get_busy():
            pygame.time.wait(100)

    except Exception as e:
        print("[TTS ERROR]", e)

    finally:
        try:
            pygame.mixer.music.stop()
            pygame.mixer.music.unload()
        except pygame.error:
            pass

        if audio_path and os.path.exists(audio_path):
            try:
                os.remove(audio_path)
            except OSError:
                pass


# ==========================================
# OLLAMA
# ==========================================

def ask_muse(question):
    conversation.append(
        {"role": "user", "content": question}
    )

    try:
        response = ollama.chat(
            model=MODEL,
            messages=conversation
        )

        answer = response["message"]["content"].strip()

        conversation.append(
            {"role": "assistant", "content": answer}
        )

        return answer

    except Exception as e:
        # Remove the unanswered user message if Ollama fails.
        conversation.pop()
        print("[OLLAMA ERROR]", e)
        return "I couldn't connect to my AI brain."


# ==========================================
# MAIN — WRITTEN INPUT
# ==========================================

def main():
    print("\n====================================")
    print("       MUSE AI TEXT ASSISTANT")
    print("====================================")
    print("Type your question and press Enter.")
    print("MUSE will reply with text and speak the answer.")
    print("Type 'exit', 'quit', or 'stop muse' to close.\n")

    while True:
        try:
            question = input("YOU: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nMUSE shutting down.")
            break

        if not question:
            continue

        if question.lower() in ["exit", "quit", "stop muse"]:
            print("MUSE shutting down.")
            break

        print("\n[MUSE] Thinking...\n")
        answer = ask_muse(question)

        print("MUSE:", answer, "\n")
        speak(answer)


# ==========================================
# START
# ==========================================

if __name__ == "__main__":
    main()
