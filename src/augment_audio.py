import csv
import math
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from gtts import gTTS
from pydub import AudioSegment


# Always use the repository root, even when this script is run from another folder.
ROOT = Path(__file__).resolve().parent.parent
CASES_DIR = ROOT / "cases"
AUDIO_DIR = ROOT / "results" / "audio"
SCREENSHOTS_DIR = ROOT / "screenshots"

AUDIO_DIR.mkdir(parents=True, exist_ok=True)
SCREENSHOTS_DIR.mkdir(parents=True, exist_ok=True)


def load_source_cases():
    """Load the first ten Q&A prompts, or the first ten available cases."""
    qa_path = CASES_DIR / "cases_qa.json"

    if qa_path.exists():
        with qa_path.open("r", encoding="utf-8") as file:
            return json_load(file)[:10]

    cases = []

    for path in sorted(CASES_DIR.glob("cases_*.json")):
        with path.open("r", encoding="utf-8") as file:
            cases.extend(json_load(file))

    return cases[:10]


def json_load(file):
    """Import JSON lazily so the script keeps imports clear."""
    import json

    return json.load(file)


def ensure_mono(audio):
    """Convert audio to a one-dimensional floating-point array."""
    audio = np.asarray(audio, dtype=np.float32)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    return audio


def add_white_noise(audio, snr_db=20):
    """Add white noise at the requested signal-to-noise ratio."""
    signal_rms = np.sqrt(np.mean(audio**2))

    if signal_rms == 0:
        return audio.copy()

    noise_rms = signal_rms / (10 ** (snr_db / 20))
    noise = np.random.normal(0, noise_rms, size=audio.shape).astype(np.float32)
    return audio + noise


def save_audio(path, audio, sample_rate):
    """Normalize safely and save a WAV file."""
    peak = np.max(np.abs(audio))

    if peak > 0.99:
        audio = audio / peak * 0.99

    sf.write(path, audio, sample_rate)


def duration_seconds(path):
    """Return the duration of a WAV file in seconds."""
    info = sf.info(path)
    return round(info.duration, 3)


def main():
    np.random.seed(42)
    cases = load_source_cases()

    if not cases:
        raise RuntimeError("No cases found in cases/cases_qa.json or cases/cases_*.json")

    stats = []

    for number, case in enumerate(cases, start=1):
        case_id = case["id"]
        prompt = case["turns"][0]

        mp3_path = AUDIO_DIR / f"{case_id}.mp3"
        wav_path = AUDIO_DIR / f"{case_id}.wav"

        print(f"Processing {number}/{len(cases)}: {case_id}")

        # Convert the question text to English speech.
        gTTS(text=prompt, lang="en").save(str(mp3_path))

        # Convert MP3 to WAV using FFmpeg through pydub.
        segment = AudioSegment.from_mp3(mp3_path)
        segment.export(wav_path, format="wav")

        # Load the clean WAV for augmentation.
        audio, sample_rate = librosa.load(wav_path, sr=None, mono=True)
        audio = ensure_mono(audio)

        stats.append([case_id, "original", duration_seconds(wav_path)])

        # Pitch up by two semitones.
        pitch_up = librosa.effects.pitch_shift(
            y=audio,
            sr=sample_rate,
            n_steps=2,
        )
        pitch_up_path = AUDIO_DIR / f"{case_id}__pitch_up.wav"
        save_audio(pitch_up_path, pitch_up, sample_rate)
        stats.append([case_id, "pitch_up", duration_seconds(pitch_up_path)])

        # Pitch down by two semitones.
        pitch_down = librosa.effects.pitch_shift(
            y=audio,
            sr=sample_rate,
            n_steps=-2,
        )
        pitch_down_path = AUDIO_DIR / f"{case_id}__pitch_down.wav"
        save_audio(pitch_down_path, pitch_down, sample_rate)
        stats.append([case_id, "pitch_down", duration_seconds(pitch_down_path)])

        # Slow audio to 90 percent of the original speed.
        slow = librosa.effects.time_stretch(
            y=audio,
            rate=0.9,
        )
        slow_path = AUDIO_DIR / f"{case_id}__slow.wav"
        save_audio(slow_path, slow, sample_rate)
        stats.append([case_id, "slow", duration_seconds(slow_path)])

        # Speed audio up to 110 percent of the original speed.
        fast = librosa.effects.time_stretch(
            y=audio,
            rate=1.1,
        )
        fast_path = AUDIO_DIR / f"{case_id}__fast.wav"
        save_audio(fast_path, fast, sample_rate)
        stats.append([case_id, "fast", duration_seconds(fast_path)])

        # Add white noise at 20 dB signal-to-noise ratio.
        noisy = add_white_noise(audio, snr_db=20)
        noise_path = AUDIO_DIR / f"{case_id}__noise.wav"
        save_audio(noise_path, noisy, sample_rate)
        stats.append([case_id, "noise", duration_seconds(noise_path)])

    # Write duration statistics.
    stats_path = SCREENSHOTS_DIR / "augmented_audio_stats.csv"

    with stats_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["case_id", "method", "duration_seconds"])
        writer.writerows(stats)

    methods = {}

    for _, method, _ in stats:
        methods[method] = methods.get(method, 0) + 1

    print("Audio files per method:")

    for method, count in sorted(methods.items()):
        print(f"  {method}: {count}")

    print(f"Created audio files in: {AUDIO_DIR}")
    print(f"Created statistics file: {stats_path}")


if __name__ == "__main__":
    main()
