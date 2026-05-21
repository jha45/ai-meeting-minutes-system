import whisper
import os

AUDIO_DIR = "dataset/audio/data1 5"
OUTPUT_DIR = "dataset/transcripts"

os.makedirs(OUTPUT_DIR, exist_ok=True)

model = whisper.load_model("base")

for root, dirs, files in os.walk(AUDIO_DIR):
    for file in files:
        if file.endswith(".flac"):
            audio_path = os.path.join(root, file)
            print(f"Transcribing: {audio_path}")

            result = model.transcribe(audio_path)

            txt_name = file.replace(".flac", ".txt")
            out_path = os.path.join(OUTPUT_DIR, txt_name)

            with open(out_path, "w", encoding="utf-8") as f:
                f.write(result["text"])

