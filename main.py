from transformers import pipeline
import scipy.io.wavfile
from pydub import AudioSegment
import torch

# Check if GPU is available and set device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

# Initialize the MusicGen pipeline with GPU support
synthesiser = pipeline(
    "text-to-audio",
    "facebook/musicgen-stereo-small",
    device=0 if torch.cuda.is_available() else -1  # 0 for GPU, -1 for CPU
)

# Array of emotions with corresponding musical descriptions
emotion_music_prompts = {
    "happy": "A bright and cheerful track with upbeat rhythms, lively acoustic guitars, playful piano, and light percussion. The tempo is energetic with joyful melodies and warm harmonies, radiating happiness and positivity.",
    "sad": "A melancholic and emotional piece with slow, delicate piano notes, sorrowful strings, and ambient textures. The melody evokes loss and introspection with subtle orchestral swells.",
    "angry": "An intense and aggressive track with fast-paced drums, distorted electric guitars, and sharp synth stabs. The rhythm is chaotic and the mood is dark and forceful.",
    "calm": "A soothing and peaceful composition with gentle acoustic guitar, soft pads, and slow, flowing melodies. The tempo is relaxed, creating a serene and tranquil atmosphere.",
    "excited": "An exhilarating and dynamic track with fast tempos, pulsing basslines, bright synths, and driving percussion. The melody is uplifting and full of energy."
}

# Array of emotions to generate music for, ending with "happy"
emotions = ["sad", "angry", "calm", "excited", "happy"]

# Function to generate and save music for a given emotion
def generate_music(emotion, output_file):
    if emotion not in emotion_music_prompts:
        print(f"Emotion '{emotion}' not found in prompt dictionary. Skipping.")
        return False
    
    print(f"Generating music for emotion: {emotion}")
    prompt = emotion_music_prompts[emotion]
    
    # Generate audio
    music = synthesiser(
        prompt,
        forward_params={
            "do_sample": True,
            "max_new_tokens": 500,  # Increased for longer clips
            "temperature": 1.0,     # Controls creativity
            "top_k": 50,            # Limits sampling for speed
            "top_p": 0.95           # Adds variety
        }
    )
    
    # Save the generated audio
    scipy.io.wavfile.write(output_file, rate=music["sampling_rate"], data=music["audio"])
    print(f"Saved music to {output_file}")
    return True

# Generate music for each emotion and store filenames
audio_files = []
for i, emotion in enumerate(emotions):
    output_file = f"music_{emotion}_{i}.wav"
    if generate_music(emotion, output_file):
        audio_files.append(output_file)

# Concatenate audio files with crossfade using pydub
if audio_files:
    print("Concatenating audio files with crossfade...")
    happy = AudioSegment.from_wav(audio_files[-1])  # "happy" is the last file
    
    # Crossfade duration in milliseconds (adjust as needed)
    crossfade_duration = 2600  # 2.6 seconds
    i = 0
    
    # Append "happy" to each emotion with crossfade
    for audio_file in audio_files[:len(audio_files)]:
        next_segment = AudioSegment.from_wav(audio_file)
        combined = next_segment.append(happy, crossfade=crossfade_duration)
        output_file = f"{emotions[i]}_with_happy_ending.wav"
        combined.export(output_file, format="wav")
        print(f"Combined audio saved to {output_file}")
        i += 1
else:
    print("No audio files were generated to concatenate.")

print("Music generation and concatenation complete!")