import io
import pyttsx3
import scipy.io.wavfile as wav
import sounddevice as sd
from openai import OpenAI

# Connect to local Ollama
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
MODEL_NAME = "gemma4:e2b"  # Ollama model name

# Initialize Windows Text-to-Speech
tts = pyttsx3.init()
tts.setProperty("rate", 175)

SAMPLE_RATE = 16000  # Gemma 4 prefers 16kHz audio
DURATION = 8         # Seconds to record per turn (keep under 30s)

def record_audio():
    input("\nPress [Enter] and speak...")
    print(f"🎙️ Listening for {DURATION} seconds...")
    audio = sd.rec(int(DURATION * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="int16")
    sd.wait()
    print("⏳ Thinking...")
    
    # Save recording to an in-memory WAV buffer
    buf = io.BytesIO()
    buf.name = "mic.wav"
    wav.write(buf, SAMPLE_RATE, audio)
    buf.seek(0)
    return buf

while True:
    try:
        audio_file = record_audio()

        # 1. Transcribe your speech using Gemma 4
        transcript = client.audio.transcriptions.create(
            model=MODEL_NAME,
            file=audio_file
        ).text
        print(f"You: {transcript}")

        if transcript.strip().lower() in ["exit", "quit", "stop"]:
            break

        # 2. Get Gemma 4's conversational reply
        chat_res = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": "Keep answers concise and conversational for voice chat."},
                {"role": "user", "content": transcript}
            ]
        )
        reply = chat_res.choices[0].message.content
        print(f"VoiceAsst_Gemma: {reply}")

        # 3. Speak the reply aloud
        tts.say(reply)
        tts.runAndWait()

    except KeyboardInterrupt:
        print("Keyboard Interrupted")
        break
