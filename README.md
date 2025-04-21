# Emotion-to-Music Generator

![Music Generation](https://img.shields.io/badge/AI-Music%20Generation-blueviolet)
![Hugging Face](https://img.shields.io/badge/HuggingFace-Transformers-yellow)
![PyTorch](https://img.shields.io/badge/PyTorch-MusicGen-orange)
![Audio Processing](https://img.shields.io/badge/Audio-Processing-blue)

An AI-powered application that generates emotional music tracks using Facebook's MusicGen model with seamless transitions to happy endings. This project transforms emotional prompts into rich, contextually appropriate musical compositions.

## ✨ Features

- **Emotion-Based Generation**: Creates music based on specific emotional contexts (sad, angry, calm, excited, happy)
- **AI-Powered Composition**: Leverages Facebook's MusicGen model for high-quality music synthesis
- **Happy Endings**: Automatically blends each emotional track with a happy ending using smooth crossfades
- **GPU Acceleration**: Optimized to use CUDA for faster generation when available
- **Rich Audio Processing**: Handles audio manipulation and blending with professional-quality results

## 🎵 Generated Emotions

The system generates music for the following emotions:

- **Sad**: Melancholic pieces with delicate piano and sorrowful strings
- **Angry**: Intense tracks with aggressive rhythms and distorted elements
- **Calm**: Soothing compositions with gentle instruments and flowing melodies
- **Excited**: Exhilarating music with fast tempos and uplifting energy
- **Happy**: Bright and cheerful tracks with upbeat rhythms and warm harmonies

## 📋 Requirements

- Python 3.7+
- PyTorch
- Transformers
- SciPy
- PyDub
- CUDA (optional, for GPU acceleration)

## 🚀 Installation

1. Clone this repository:
   ```bash
   git clone https://github.com/yourusername/emotion-to-music.git
   cd emotion-to-music
   ```

2. Install the required dependencies:
   ```bash
   pip install torch transformers scipy pydub
   ```

3. Download the MusicGen model:
   ```python
   # This will happen automatically on first run
   # Or you can pre-download with:
   from transformers import pipeline
   synthesiser = pipeline("text-to-audio", "facebook/musicgen-stereo-small")
   ```

## 🎮 Usage

Run the script to generate emotional music with happy endings:

```bash
python emotion_music_generator.py
```

The script will:
1. Generate separate music tracks for each emotion
2. Create versions that transition from each emotion to a happy ending
3. Save all files as WAV in your working directory

## 💻 Code Example

```python
# Generate music for a specific emotion
def generate_music(emotion, output_file):
    prompt = emotion_music_prompts[emotion]
    music = synthesiser(
        prompt,
        forward_params={
            "do_sample": True,
            "max_new_tokens": 500,
            "temperature": 1.0,
            "top_k": 50,
            "top_p": 0.95
        }
    )
    scipy.io.wavfile.write(output_file, rate=music["sampling_rate"], data=music["audio"])
```

## 🔧 Customization

You can customize the generated music by:

- Adding new emotions and descriptive prompts to `emotion_music_prompts`
- Adjusting generation parameters like `temperature` for more/less creativity
- Modifying the `crossfade_duration` for smoother or more abrupt transitions
- Changing the sequence of emotions or the final emotion to blend with

## 🎨 Applications

- Background music for emotional scenes in videos or presentations
- Soundtrack generation for games with dynamic emotional states
- Therapeutic applications for mood enhancement
- Creative inspiration for musicians and composers

## 📝 License

MIT

## 🙏 Acknowledgements

- [Facebook's MusicGen](https://huggingface.co/facebook/musicgen-stereo-small) for the AI music generation model
- [Hugging Face Transformers](https://github.com/huggingface/transformers) for the pipeline implementation
- [PyDub](https://github.com/jiaaro/pydub) for audio manipulation capabilities
