import requests
import pygame
import tempfile
import os

from ai_engine import generate_response

# ==========================================
# CONFIG
# ==========================================

TTS_URL = "http://127.0.0.1:8000/tts"

conversation = []

# Initialize audio output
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
        ) as audio_file:
            audio_file.write(response.content)
            audio_path = audio_file.name

        pygame.mixer.music.load(audio_path)
        pygame.mixer.music.play()

        while pygame.mixer.music.get_busy():
            pygame.time.wait(100)

    except Exception as error:
        print("[TTS ERROR]", error)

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
# AI ENGINE + KNOWLEDGE BASE
# ==========================================

def ask_muse(question):
    try:
        answer = generate_response(
            user_message=question,
            conversation_history=conversation
        )

        if answer:
            conversation.append({"role": "user", "content": question})
            conversation.append({"role": "assistant", "content": answer})

            # Keep recent conversation context from growing indefinitely.
            if len(conversation) > 20:
                del conversation[:-20]

        return answer

    except Exception as error:
        print("[MUSE AI ERROR]", error)
        return "I couldn't connect to my AI brain. Please check that Ollama is running."


# ==========================================
# MAIN — WRITTEN INPUT
# ==========================================

def main():
    print("\n====================================")
    print("       MUSE AI TEXT ASSISTANT")
    print("====================================")
    print("AI model: qwen2.5:3b")
    print("Knowledge folder: backend/knowledge/")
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
