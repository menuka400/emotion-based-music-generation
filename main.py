import io
import json
import logging
import os
import random
import re
import threading
import time
import uuid

import lameenc
import requests
from dotenv import load_dotenv
from flask import Flask, jsonify, request, send_from_directory
from groq import Groq
from pydub import AudioSegment

# ---------------------------------------------------------------- setup
load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("moodtune")

api_key = os.getenv("GROQ_API_KEY")
if not api_key:
    raise RuntimeError("GROQ_API_KEY not found. Add it to your .env file.")

client = Groq(api_key=api_key)

CHAT_MODEL = os.getenv("GROQ_CHAT_MODEL", "openai/gpt-oss-120b")  # replies + emotion detection
WHISPER_MODEL = "whisper-large-v3"
CLIP_SECONDS = 30        # default length of each song
DURATIONS = (15, 30, 60)  # lengths the user can pick in the UI
REMOTE_TIMEOUT = 300     # max seconds to wait for Colab per clip
FILE_TTL = 6 * 60 * 60   # generated songs are deleted from the server after this many seconds

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
os.makedirs(OUTPUT_DIR, exist_ok=True)

app = Flask(__name__)

# ---------------------------------------------------------------- emotions
EMOTION_PROMPTS = {
    "happy": "A bright and cheerful track with upbeat rhythms, lively acoustic guitars, playful piano, and light percussion. The tempo is energetic with joyful melodies and warm harmonies, radiating happiness and positivity.",
    "sad": "A melancholic and emotional piece with slow, delicate piano notes, sorrowful strings, and ambient textures. The melody evokes loss and introspection with subtle orchestral swells.",
    "angry": "An intense and aggressive track with fast-paced drums, distorted electric guitars, and sharp synth stabs. The rhythm is chaotic and the mood is dark and forceful.",
    "calm": "A soothing and peaceful composition with gentle acoustic guitar, soft pads, and slow, flowing melodies. The tempo is relaxed, creating a serene and tranquil atmosphere.",
    "excited": "An exhilarating and dynamic track with fast tempos, pulsing basslines, bright synths, and driving percussion. The melody is uplifting and full of energy.",
}

# Music styles = the five moods + "hopeful" (used by "Lift my mood" for sad)
MUSIC_PROMPTS = dict(EMOTION_PROMPTS)
MUSIC_PROMPTS["hopeful"] = "A gentle, warm and hopeful piece with soft piano, light strings, and a slowly brightening melody. The tempo is easy and comforting, like sunlight coming through the clouds."

# Random variation, so two songs of the same mood never sound alike
STYLE_BPM = {          # (min, max) tempo per style
    "happy": (105, 135),
    "sad": (55, 78),
    "angry": (135, 170),
    "calm": (58, 82),
    "excited": (125, 155),
    "hopeful": (68, 96),
}

MAJOR_KEYS = ["C Major", "G Major", "D Major", "A Major", "F Major", "Bb Major", "E Major"]
MINOR_KEYS = ["A Minor", "E Minor", "D Minor", "B Minor", "G Minor", "C Minor", "F# Minor"]

STYLE_KEYS = {
    "happy": MAJOR_KEYS,
    "sad": MINOR_KEYS,
    "angry": MINOR_KEYS,
    "calm": MAJOR_KEYS + ["A Minor", "D Minor", "E Minor"],
    "excited": MAJOR_KEYS,
    "hopeful": MAJOR_KEYS,
}

# Fallback flavours, used only if the chat model doesn't return a music description
STYLE_FLAVORS = {
    "happy": ["with ukulele and hand claps", "with funky bass and bright brass", "in an indie-pop style with glockenspiel", "as sunny acoustic folk with banjo", "with tropical marimba and steel drums"],
    "sad": ["with solo piano and soft rain ambience", "with cello and warm pads", "with fingerpicked acoustic guitar", "in a lo-fi style with vinyl crackle", "with violin and harp"],
    "angry": ["with heavy metal riffs and double-kick drums", "as dark industrial synths and pounding percussion", "in a punk-rock style with raw guitars", "with aggressive trap drums and distorted bass", "as cinematic war drums and low brass"],
    "calm": ["with soft piano and ocean ambience", "as ambient synth pads with a slow arpeggio", "with nylon guitar and light flute", "in a lo-fi chill style with mellow keys", "with harp and gentle strings"],
    "excited": ["as energetic EDM with a big drop", "with driving rock drums and electric guitar", "as upbeat synthwave with bright arpeggios", "in a festival house style with stabbing synths", "with fast funk guitar and slap bass"],
    "hopeful": ["with piano and a slowly rising string section", "with acoustic guitar and soft choir pads", "as warm cinematic strings and light percussion", "with glockenspiel and airy synths", "with gentle piano and cello"],
}

# "Lift my mood": detected mood -> music style that helps the person feel better
LIFT_MAP = {
    "happy": "happy",
    "excited": "excited",
    "calm": "calm",
    "sad": "hopeful",
    "angry": "calm",
}

SYSTEM_PROMPT = """You are a warm, friendly companion in an app that turns the user's mood into music.
Read the user's message carefully and decide which ONE emotion best describes how they feel right now.
Choose from exactly: happy, sad, angry, calm, excited.

Guidelines:
- sad: loss, loneliness, disappointment, grief, feeling down or hopeless, things going badly.
- angry: frustration, irritation, rage, feeling wronged or disrespected.
- excited: thrilled, pumped, can't wait, energetic anticipation.
- happy: joy, contentment, good news, feeling good, gratitude.
- calm: relaxed or peaceful, and also neutral messages such as greetings and small talk with no clear feeling.
Judge by meaning, not single words ("I'm dead tired of this" is not literal). Respect negations
("I'm not sad" is not sad).
"""

JSON_SHAPE = """Respond ONLY with JSON in exactly this shape:
{"emotion": "<happy|sad|angry|calm|excited>",
 "confidence": <integer 0-100: how sure you are about the main emotion>,
 "secondary_emotion": "<a second emotion from the same list if the message clearly mixes feelings, otherwise null>",
 "reason": "<one short sentence to the user explaining the mood you picked, e.g. You sound down about the exam result.>",
 "crisis": <true only if the user talks about suicide, self-harm or wanting to die, otherwise false>,
 "reply": "<1-3 short, warm sentences replying to the user and acknowledging how they feel>",
 "music_prompt": "<a vivid 1-2 sentence description of an INSTRUMENTAL piece for the target feeling: name a genre or style, 2-4 specific instruments, the tempo feel and the texture. Be creative and make it different every time, taking inspiration from details in the user's message. No lyrics or vocals.>"}"""


# ---------------------------------------------------------------- safety
# If someone talks about suicide or self-harm, we respond with care and do NOT make music.
CRISIS_REGEX = re.compile(
    r"\b(kill(ing)? myself|suicid\w*|end my life|end it all|take my (own )?life|"
    r"want to die|wanna die|don'?t want to (live|be alive|exist)|better off (dead|without me)|"
    r"hurt(ing)? myself|harm(ing)? myself|self[- ]?harm|cut(ting)? myself)\b",
    re.IGNORECASE,
)

CRISIS_REPLY = (
    "I'm really sorry you're feeling this much pain, and I'm glad you told me. "
    "You don't have to go through this alone. Please think about reaching out to someone you trust "
    "right now, or to a crisis line in your country. If you might act on these thoughts or you're in "
    "immediate danger, please call your local emergency number."
)
CRISIS_RESOURCES = [
    {"label": "Find a free helpline in your country", "url": "https://findahelpline.com"},
]

# ---------------------------------------------------------------- per-visitor sessions
# Each visitor gets a random "sid" cookie and their own chat history, so two people
# using the app never see each other's conversation. Idle sessions are removed.
SESSION_TTL = 3 * 60 * 60   # seconds of inactivity before a session is dropped
MAX_SESSIONS = 500
sessions = {}
sessions_lock = threading.Lock()


def get_session():
    """Returns (sid, session dict) for the current visitor, creating one if needed."""
    sid = request.cookies.get("sid", "")
    now = time.time()
    with sessions_lock:
        for key in [k for k, v in sessions.items() if now - v["last_seen"] > SESSION_TTL]:
            del sessions[key]
        if sid not in sessions:
            if len(sessions) >= MAX_SESSIONS:  # drop the least recently used one
                del sessions[min(sessions, key=lambda k: sessions[k]["last_seen"])]
            sid = uuid.uuid4().hex
            sessions[sid] = {"history": [], "recent": [], "last_seen": now}
        sessions[sid]["last_seen"] = now
        return sid, sessions[sid]


def with_session_cookie(response, sid: str):
    response.set_cookie("sid", sid, max_age=SESSION_TTL, httponly=True, samesite="Lax")
    return response


def build_system_prompt(mode: str, recent_music_prompts: list) -> str:
    if mode == "lift":
        target = (
            "The music should help the user feel better: for sad use a warm, gentle, hopeful, "
            "slowly brightening feel; for angry use a calm, soothing feel; otherwise match the emotion."
        )
    else:
        target = "The music should match the detected emotion."

    avoid = ""
    if recent_music_prompts:
        avoid = (
            "\n\nPieces already made recently. Even if the user feels the same way again, pick a clearly "
            "DIFFERENT genre and different main instruments this time:\n- "
            + "\n- ".join(recent_music_prompts[-5:])
        )
    return SYSTEM_PROMPT + "\n" + target + avoid + "\n\n" + JSON_SHAPE


def chat_and_detect_emotion(text: str, sess: dict, mode: str = "match") -> dict:
    """Returns a dict with reply, emotion, reason, music_prompt, crisis. Raises on failure so the UI can show the real error."""
    # Safety check first: no model call, no music for crisis messages.
    history = sess["history"]
    if CRISIS_REGEX.search(text):
        history.append({"role": "user", "content": text})
        history.append({"role": "assistant", "content": CRISIS_REPLY})
        return {"reply": CRISIS_REPLY, "emotion": "sad", "reason": "", "music_prompt": "", "crisis": True}

    messages = (
        [{"role": "system", "content": build_system_prompt(mode, sess["recent"])}]
        + history[-12:]
        + [{"role": "user", "content": text}]
    )

    kwargs = {}
    if CHAT_MODEL.startswith("openai/gpt-oss"):
        kwargs["extra_body"] = {"reasoning_effort": "low"}  # faster responses

    resp = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        response_format={"type": "json_object"},
        temperature=0.6,
        **kwargs,
    )
    data = json.loads(resp.choices[0].message.content)

    reply = str(data.get("reply", "")).strip() or "I'm listening."
    reason = str(data.get("reason", "")).strip()
    music_prompt = str(data.get("music_prompt", "")).strip()[:500]
    emotion = str(data.get("emotion", "calm")).strip().lower()
    if emotion not in EMOTION_PROMPTS:
        emotion = "calm"

    try:
        confidence = max(0, min(100, int(float(data.get("confidence", 70)))))
    except (TypeError, ValueError):
        confidence = 70
    secondary = str(data.get("secondary_emotion") or "").strip().lower()
    if secondary not in EMOTION_PROMPTS or secondary == emotion:
        secondary = ""

    if data.get("crisis") is True:  # the model noticed a crisis the keyword check missed
        history.append({"role": "user", "content": text})
        history.append({"role": "assistant", "content": CRISIS_REPLY})
        return {"reply": CRISIS_REPLY, "emotion": "sad", "reason": "", "music_prompt": "", "crisis": True}

    history.append({"role": "user", "content": text})
    history.append({"role": "assistant", "content": reply})
    if music_prompt:
        sess["recent"].append(music_prompt)
        del sess["recent"][:-8]  # keep the last 8 only
    return {
        "reply": reply, "emotion": emotion, "reason": reason, "music_prompt": music_prompt,
        "confidence": confidence, "secondary": secondary, "crisis": False,
    }


# ---------------------------------------------------------------- speech to text
def transcribe(filename: str, audio_bytes: bytes) -> str:
    result = client.audio.transcriptions.create(
        file=(filename, audio_bytes),
        model=WHISPER_MODEL,
        language="en",  # remove this line to auto-detect the language
    )
    return result.text.strip()


# ---------------------------------------------------------------- music generation (Colab)
class StudioError(Exception):
    """An error whose message is safe and friendly enough to show to the user."""


STUDIO_OFFLINE = "The music studio is offline right now. Please try again in a few minutes."

def get_colab_config():
    """Re-read .env every time, so you can paste a new Colab URL without restarting Flask."""
    load_dotenv(override=True)
    base = (os.getenv("COLAB_API_URL") or "").strip().rstrip("/")
    key = (os.getenv("COLAB_API_KEY") or "").strip()
    if not base or not key:
        logger.error("COLAB_API_URL / COLAB_API_KEY are missing in .env. "
                     "Run the Colab notebook and paste the two lines it prints.")
        raise StudioError(STUDIO_OFFLINE)
    return base, key


def unwrap(resp: requests.Response):
    """ACE-Step wraps every reply as {"data": ..., "code": 200, "error": null}."""
    if resp.status_code == 401:
        logger.error("Colab rejected the API key. Check COLAB_API_KEY in .env.")
        raise StudioError(STUDIO_OFFLINE)
    try:
        body = resp.json()
    except ValueError:
        logger.error("Unexpected reply from Colab (HTTP %s). Is the notebook still running, "
                     "and is COLAB_API_URL the latest one?", resp.status_code)
        raise StudioError(STUDIO_OFFLINE)
    if resp.status_code >= 400 or body.get("code", 200) != 200:
        logger.error("Colab error: %s", body.get("error") or body.get("detail") or resp.status_code)
        raise StudioError("The music studio ran into a problem. Please try again.")
    return body["data"]


def remote_generate(style: str, seconds: int = CLIP_SECONDS, prompt: str = "") -> AudioSegment:
    base, key = get_colab_config()
    headers = {
        "Authorization": f"Bearer {key}",
        "ngrok-skip-browser-warning": "true",  # skips ngrok's free-tier interstitial page
    }
    payload = {
        "prompt": (f"{prompt}, {style} mood" if prompt
                   else f"{MUSIC_PROMPTS[style]} {random.choice(STYLE_FLAVORS[style])}"),
        "lyrics": "[Instrumental]",          # no vocals
        "audio_duration": seconds,
        "bpm": random.randint(*STYLE_BPM[style]),
        "key_scale": random.choice(STYLE_KEYS[style]),
        "time_signature": random.choices(["4", "3", "6"], weights=[70, 15, 15])[0]
                          if style in ("sad", "calm", "hopeful") else "4",
        "audio_format": "wav",               # wav so pydub can crossfade without ffmpeg
        "inference_steps": 8,                # turbo model default
        "thinking": False,
        "use_cot_caption": False,
        "use_cot_language": False,
        "batch_size": 1,
        # a fresh random seed every time, so the same input never gives the same song
        "use_random_seed": False,
        "seed": random.randint(0, 2**31 - 1),
    }

    data = unwrap(requests.post(f"{base}/release_task", json=payload, headers=headers, timeout=30))
    task_id = data["task_id"]

    deadline = time.time() + REMOTE_TIMEOUT
    while time.time() < deadline:
        time.sleep(2)
        rows = unwrap(
            requests.post(
                f"{base}/query_result",
                json={"task_id_list": [task_id]},
                headers=headers,
                timeout=30,
            )
        )
        row = rows[0]
        if row["status"] == 2:
            logger.error("Colab failed to generate the clip. Check the server log in the notebook.")
            raise StudioError("The music studio couldn't finish this track. Please try again.")
        if row["status"] == 1:
            result = row["result"]
            if isinstance(result, str):
                result = json.loads(result)
            file_path = result[0]["file"]
            url = file_path if file_path.startswith("http") else base + file_path
            audio = requests.get(url, headers=headers, timeout=120)
            audio.raise_for_status()
            segment = AudioSegment.from_file(io.BytesIO(audio.content), format="wav")
            return segment.set_sample_width(2)  # 16-bit for the MP3 encoder

    logger.error("Timed out waiting for Colab to finish the clip.")
    raise StudioError("This track is taking too long to make. Please try again, or pick a shorter length.")


def export_mp3(segment: AudioSegment, path: str):
    """Encode with lameenc, so ffmpeg is not required."""
    encoder = lameenc.Encoder()
    encoder.set_bit_rate(192)
    encoder.set_in_sample_rate(segment.frame_rate)
    encoder.set_channels(segment.channels)
    encoder.set_quality(2)
    data = encoder.encode(segment.raw_data) + encoder.flush()
    with open(path, "wb") as f:
        f.write(data)


jobs = {}


def parse_duration(value) -> int:
    """Only allow the durations offered in the UI."""
    try:
        seconds = int(value)
    except (TypeError, ValueError):
        return CLIP_SECONDS
    return seconds if seconds in DURATIONS else CLIP_SECONDS


def prune_old_files():
    """Delete old songs and finished jobs so the server doesn't fill up."""
    cutoff = time.time() - FILE_TTL
    for name in os.listdir(OUTPUT_DIR):
        path = os.path.join(OUTPUT_DIR, name)
        try:
            if name.endswith(".mp3") and os.path.getmtime(path) < cutoff:
                os.remove(path)
        except OSError:
            pass
    for job_id in [j for j, v in list(jobs.items()) if v["created"] < cutoff]:
        jobs.pop(job_id, None)


def start_job(style: str, prompt: str, seconds: int) -> str:
    prune_old_files()
    job_id = uuid.uuid4().hex[:12]
    jobs[job_id] = {"status": "queued", "created": time.time()}
    threading.Thread(target=run_job, args=(job_id, style, prompt, seconds), daemon=True).start()
    return job_id


def run_job(job_id: str, style: str, prompt: str = "", seconds: int = CLIP_SECONDS):
    try:
        jobs[job_id]["status"] = "generating"
        segment = remote_generate(style, seconds, prompt)
        filename = f"{style}_{job_id}.mp3"
        export_mp3(segment, os.path.join(OUTPUT_DIR, filename))
        jobs[job_id].update(status="done", url=f"/audio/{filename}")
    except StudioError as e:
        jobs[job_id].update(status="error", error=str(e))
    except requests.RequestException as e:
        logger.error("Could not reach Colab: %s", e)
        jobs[job_id].update(status="error", error=STUDIO_OFFLINE)
    except Exception:
        logger.exception("Music generation failed")
        jobs[job_id].update(status="error", error="Something went wrong while composing. Please try again.")


# ---------------------------------------------------------------- routes
@app.get("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


@app.post("/api/transcribe")
def api_transcribe():
    audio = request.files.get("audio")
    if audio is None:
        return jsonify(error="No audio received."), 400

    data = audio.read()
    if not data:
        return jsonify(error="Empty recording."), 400

    try:
        text = transcribe(audio.filename or "recording.webm", data)
    except Exception as e:
        logger.exception("Transcription failed")
        return jsonify(error="I couldn't transcribe that recording. Please try again, or type your message."), 500

    if not text:
        return jsonify(error="I couldn't hear anything. Please try again."), 422

    return jsonify(text=text)


@app.post("/api/message")
def api_message():
    payload = request.get_json(silent=True) or {}
    text = (payload.get("text") or "").strip()
    if not text:
        return jsonify(error="Empty message."), 400

    # "match" = music that mirrors the mood, "lift" = music that helps improve it
    mode = payload.get("mode", "match")
    if mode not in ("match", "lift"):
        mode = "match"

    duration = parse_duration(payload.get("duration"))
    sid, sess = get_session()

    try:
        result = chat_and_detect_emotion(text, sess, mode)
    except Exception as e:
        logger.exception("Chat/emotion step failed")
        return jsonify(error="I couldn't read your mood just now. Please try again."), 502

    if result["crisis"]:
        # Care first: no mood card, no music.
        return with_session_cookie(
            jsonify(crisis=True, reply=result["reply"], resources=CRISIS_RESOURCES), sid)

    emotion = result["emotion"]
    music_style = LIFT_MAP[emotion] if mode == "lift" else emotion
    job_id = start_job(music_style, result["music_prompt"], duration)

    return with_session_cookie(jsonify(
        crisis=False,
        reply=result["reply"],
        emotion=emotion,
        confidence=result["confidence"],
        secondary=result["secondary"],
        reason=result["reason"],
        mode=mode,
        music_style=music_style,
        music_prompt=result["music_prompt"],
        duration=duration,
        job_id=job_id,
    ), sid)


@app.post("/api/regenerate")
def api_regenerate():
    """Make another version of a song: same style and description, new random tempo, key and seed."""
    payload = request.get_json(silent=True) or {}
    style = payload.get("music_style")
    if style not in MUSIC_PROMPTS:
        return jsonify(error="Unknown music style."), 400
    prompt = str(payload.get("music_prompt") or "").strip()[:500]
    duration = parse_duration(payload.get("duration"))
    job_id = start_job(style, prompt, duration)
    return jsonify(job_id=job_id, music_style=style, music_prompt=prompt, duration=duration)


@app.get("/api/job/<job_id>")
def api_job(job_id):
    job = jobs.get(job_id)
    if job is None:
        return jsonify(error="Unknown job."), 404
    return jsonify(
        status=job["status"],
        url=job.get("url"),
        error=job.get("error"),
    )


@app.get("/audio/<path:filename>")
def serve_audio(filename):
    return send_from_directory(OUTPUT_DIR, filename, mimetype="audio/mpeg")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False, threaded=True)