"""
Bilingual (English & Bengali) Audiology Speech & Noise Asset Generator
======================================================================
Generates studio-clarity, RMS-normalized (-20.0 dBFS) 48,000 Hz 16-bit mono
WAV files for Digits-in-Noise (DIN) and Speech-in-Noise (SIN) testing, plus
LTASS Speech-Shaped Noise and 4-Talker Babble masking noise.

Output directory: <PROJECT_ROOT>/EarCare App/assets/audio/
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Dict, List

from gtts import gTTS
import librosa
import numpy as np
import soundfile as sf
from scipy import signal

PROJECT_ROOT = Path(__file__).resolve().parent.parent
AUDIO_ROOT = PROJECT_ROOT / "EarCare App" / "assets" / "audio"

TARGET_SR = 48000
TARGET_RMS = 0.1  # Exact -20.0 dBFS reference RMS for SNR math

EN_TLD = "com"
BN_TLD = "com"

EN_DIGITS: Dict[str, str] = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}

BN_DIGITS: Dict[str, str] = {
    "0": "শূন্য",
    "1": "এক",
    "2": "দুই",
    "3": "তিন",
    "4": "চার",
    "5": "পাঁচ",
    "6": "ছয়",
    "7": "সাত",
    "8": "আট",
    "9": "নয়",
}

# 12 English 5-keyword clinical sentences (6 Left Ear + 6 Right Ear)
EN_SIN_SENTENCES: List[Dict[str, object]] = [
    {
        "id": "en_sin_01",
        "text": "The white cat sat on the warm mat.",
        "keywords": ["white", "cat", "sat", "warm", "mat"],
        "distractors": ["black", "dog", "cold", "hat"],
    },
    {
        "id": "en_sin_02",
        "text": "A fresh breeze blew across the green hill.",
        "keywords": ["fresh", "breeze", "blew", "green", "hill"],
        "distractors": ["strong", "wind", "blue", "lake"],
    },
    {
        "id": "en_sin_03",
        "text": "Take the sharp knife and cut the bread.",
        "keywords": ["take", "sharp", "knife", "cut", "bread"],
        "distractors": ["bring", "fork", "slice", "cake"],
    },
    {
        "id": "en_sin_04",
        "text": "Bright stars shine over the calm sea.",
        "keywords": ["bright", "stars", "shine", "calm", "sea"],
        "distractors": ["dark", "moon", "glow", "deep"],
    },
    {
        "id": "en_sin_05",
        "text": "The young boy threw a round red ball.",
        "keywords": ["young", "boy", "threw", "round", "ball"],
        "distractors": ["old", "girl", "caught", "box"],
    },
    {
        "id": "en_sin_06",
        "text": "Heavy rain fell on the quiet street.",
        "keywords": ["heavy", "rain", "fell", "quiet", "street"],
        "distractors": ["light", "snow", "busy", "road"],
    },
    {
        "id": "en_sin_07",
        "text": "She packed four books inside a brown bag.",
        "keywords": ["packed", "four", "books", "brown", "bag"],
        "distractors": ["five", "pens", "black", "box"],
    },
    {
        "id": "en_sin_08",
        "text": "Sweet juice dripped from the ripe yellow pear.",
        "keywords": ["sweet", "juice", "dripped", "ripe", "pear"],
        "distractors": ["sour", "water", "green", "apple"],
    },
    {
        "id": "en_sin_09",
        "text": "Two birds built a neat nest near home.",
        "keywords": ["two", "birds", "built", "nest", "home"],
        "distractors": ["three", "ducks", "tree", "park"],
    },
    {
        "id": "en_sin_10",
        "text": "Clean water flows down the steep stone path.",
        "keywords": ["clean", "water", "flows", "stone", "path"],
        "distractors": ["clear", "river", "runs", "rock"],
    },
    {
        "id": "en_sin_11",
        "text": "Hold the glass cup steady with both hands.",
        "keywords": ["hold", "glass", "cup", "steady", "hands"],
        "distractors": ["drop", "plastic", "plate", "arms"],
    },
    {
        "id": "en_sin_12",
        "text": "Gold light faded behind the tall pine trees.",
        "keywords": ["gold", "light", "faded", "tall", "trees"],
        "distractors": ["silver", "shadow", "short", "leaves"],
    },
]

# 12 Bengali 5-keyword clinical sentences (6 Left Ear + 6 Right Ear)
BN_SIN_SENTENCES: List[Dict[str, object]] = [
    {
        "id": "bn_sin_01",
        "text": "সকালের ঠান্ডা বাতাসে লাল ফুল ফুটলো।",
        "keywords": ["সকালের", "ঠান্ডা", "বাতাসে", "লাল", "ফুল"],
        "distractors": ["বিকালের", "গরম", "নীল", "পাতা"],
    },
    {
        "id": "bn_sin_02",
        "text": "ছেলেটি নীল খাতায় সুন্দর ছবি আঁকলো।",
        "keywords": ["ছেলেটি", "নীল", "খাতায়", "সুন্দর", "ছবি"],
        "distractors": ["মেয়েটি", "লাল", "বইয়ে", "ছোট"],
    },
    {
        "id": "bn_sin_03",
        "text": "নদীর স্বচ্ছ জলে ছোট নৌকা ভাসছে।",
        "keywords": ["নদীর", "স্বচ্ছ", "জলে", "ছোট", "নৌকা"],
        "distractors": ["সাগরের", "গভীর", "বড়", "জাহাজ"],
    },
    {
        "id": "bn_sin_04",
        "text": "মা রান্নাঘরে গরম ভাত ও মাছ রাখলেন।",
        "keywords": ["মা", "রান্নাঘরে", "গরম", "ভাত", "মাছ"],
        "distractors": ["বাবা", "টেবিলে", "ঠান্ডা", "রুটি"],
    },
    {
        "id": "bn_sin_05",
        "text": "সবুজ গাছের ডালে দুটি সাদা পাখি বসেছে।",
        "keywords": ["সবুজ", "গাছের", "ডালে", "সাদা", "পাখি"],
        "distractors": ["হলুদ", "পাতার", "কালো", "প্রজাপতি"],
    },
    {
        "id": "bn_sin_06",
        "text": "বিকেলে খোলা মাঠে নতুন বন্ধু খেলা করছে।",
        "keywords": ["বিকেলে", "খোলা", "মাঠে", "নতুন", "বন্ধু"],
        "distractors": ["সকালে", "বড়", "রাস্তায়", "পুরনো"],
    },
    {
        "id": "bn_sin_07",
        "text": "রাতের আকাশে উজ্জ্বল চাঁদ ও তারা দেখা যায়।",
        "keywords": ["রাতের", "আকাশে", "উজ্জ্বল", "চাঁদ", "তারা"],
        "distractors": ["দিনের", "মেঘে", "সূর্য", "আলো"],
    },
    {
        "id": "bn_sin_08",
        "text": "বৃষ্টি থামার পর পরিষ্কার রোদ উঠলো।",
        "keywords": ["বৃষ্টি", "থামার", "পর", "পরিষ্কার", "রোদ"],
        "distractors": ["ঝড়", "শুরুর", "আগে", "মেঘ"],
    },
    {
        "id": "bn_sin_09",
        "text": "শিক্ষক ক্লাসে নতুন গল্পের বই পড়ালেন।",
        "keywords": ["শিক্ষক", "ক্লাসে", "নতুন", "গল্পের", "বই"],
        "distractors": ["ছাত্র", "বাড়িতে", "পুরনো", "খাতা"],
    },
    {
        "id": "bn_sin_10",
        "text": "বাজার থেকে পাকা আম ও মিষ্টি কলা আনো।",
        "keywords": ["বাজার", "পাকা", "আম", "মিষ্টি", "কলা"],
        "distractors": ["দোকান", "কাঁচা", "জাম", "টক"],
    },
    {
        "id": "bn_sin_11",
        "text": "পাহাড়ের ওপর দিয়ে মেঘ ধীরে ভেসে যাচ্ছে।",
        "keywords": ["পাহাড়ের", "ওপর", "মেঘ", "ধীরে", "ভেসে"],
        "distractors": ["মাটির", "নিচে", "বাতাস", "দ্রুত"],
    },
    {
        "id": "bn_sin_12",
        "text": "বাগানের পাশে পুরনো কাঠের দরজা খোলা ছিল।",
        "keywords": ["বাগানের", "পুরনো", "কাঠের", "দরজা", "খোলা"],
        "distractors": ["ঘরের", "নতুন", "লোহার", "জানালা"],
    },
]


def _apply_fade(samples: np.ndarray, fade_ms: float = 15.0, sr: int = TARGET_SR) -> np.ndarray:
    n_fade = min(int(sr * fade_ms / 1000.0), len(samples) // 4)
    if n_fade <= 0:
        return samples
    out = samples.copy()
    ramp = 0.5 * (1.0 - np.cos(np.pi * np.arange(n_fade) / n_fade))
    out[:n_fade] *= ramp
    out[-n_fade:] *= ramp[::-1]
    return out


def _normalize_active_rms(samples: np.ndarray, target_rms: float = TARGET_RMS) -> np.ndarray:
    trimmed, _ = librosa.effects.trim(samples, top_db=32)
    if len(trimmed) < 100:
        trimmed = samples
    rms = float(np.sqrt(np.mean(trimmed ** 2)))
    if rms > 1e-8:
        trimmed = trimmed * (target_rms / rms)
    # Soft clip safety guard to ensure 16-bit integer encoding never wraps
    peak = float(np.max(np.abs(trimmed)))
    if peak > 0.95:
        trimmed = trimmed * (0.95 / peak)
    trimmed = _apply_fade(trimmed, fade_ms=15.0)
    pad = np.zeros(int(TARGET_SR * 0.04), dtype=np.float32)
    return np.concatenate([pad, trimmed.astype(np.float32), pad])


def _synthesize_gtts_wav(
    text: str, lang: str, out_wav: Path, tld: str = "com", n_steps: float = 0.0
) -> None:
    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        mp3_path = tmp.name
    try:
        tts = gTTS(text=text, lang=lang, tld=tld, slow=False)
        tts.save(mp3_path)
        y, _ = librosa.load(mp3_path, sr=TARGET_SR, mono=True)
        if abs(n_steps) > 0.05:
            y = librosa.effects.pitch_shift(y, sr=TARGET_SR, n_steps=n_steps)
        y_norm = _normalize_active_rms(y, target_rms=TARGET_RMS)
        sf.write(str(out_wav), y_norm, TARGET_SR, subtype="PCM_16")
    finally:
        if os.path.exists(mp3_path):
            os.remove(mp3_path)


def _generate_ltass_noise(out_wav: Path, duration_sec: float = 6.0) -> None:
    """
    Generates Long-Term Average Speech Spectrum (LTASS) stationary speech-shaped noise:
    band-passed 100 Hz - 8000 Hz with -6 dB/octave roll-off above 500 Hz,
    seamless cross-faded loop, RMS-normalized to exact -20.0 dBFS.
    """
    rng = np.random.default_rng(42)
    n_samples = int(TARGET_SR * duration_sec)
    white = rng.standard_normal(n_samples).astype(np.float64)

    # High-pass at 100 Hz
    sos_hp = signal.butter(2, 100.0, btype="highpass", fs=TARGET_SR, output="sos")
    # 1st-order low-pass at 500 Hz yields realistic -6 dB/oct LTASS slope
    sos_lp1 = signal.butter(1, 500.0, btype="lowpass", fs=TARGET_SR, output="sos")
    # Upper bandwidth limit at 8000 Hz
    sos_lp2 = signal.butter(4, 8000.0, btype="lowpass", fs=TARGET_SR, output="sos")

    shaped = signal.sosfilt(sos_hp, white)
    shaped = signal.sosfilt(sos_lp1, shaped)
    shaped = signal.sosfilt(sos_lp2, shaped)

    # Seamless cross-fade loop (200 ms overlap)
    ov = int(TARGET_SR * 0.2)
    fade_in = np.sqrt(np.linspace(0.0, 1.0, ov))
    fade_out = np.sqrt(np.linspace(1.0, 0.0, ov))
    shaped[:ov] = shaped[:ov] * fade_in + shaped[-ov:] * fade_out
    shaped = shaped[:-ov]

    rms = float(np.sqrt(np.mean(shaped ** 2)))
    shaped = shaped * (TARGET_RMS / max(rms, 1e-8))
    shaped = np.clip(shaped, -0.95, 0.95).astype(np.float32)
    sf.write(str(out_wav), shaped, TARGET_SR, subtype="PCM_16")


def _generate_babble_noise(out_wav: Path, duration_sec: float = 6.0) -> None:
    """
    Synthesizes 4-Talker Babble noise by combining 4 independent English & Bengali
    spoken tracks with staggered phase offsets and distinct pitch shifts,
    band-limited 200-7000 Hz, RMS = -20.0 dBFS.
    """
    talkers = [
        ("en", "com", -2.5, "The quiet harbor lights reflected across the calm evening water while gentle waves touched the pier."),
        ("en", "co.uk", +1.5, "Morning commuters walked briskly past the brick station holding warm coffee cups against the breeze."),
        ("bn", "com", 0.0, "সকালের রোদে পাখিরা বাগানের ডালে বসে মিষ্টি সুরে গান গাইছে এবং বাতাসে ফুলের গন্ধ ছড়াচ্ছে।"),
        ("bn", "com", -3.0, "নদীর পাড়ে ছোট নৌকাগুলো ধীরে ধীরে ভেসে চলেছে আর আকাশে সাদা মেঘ উড়ে যাচ্ছে।"),
    ]
    n_samples = int(TARGET_SR * duration_sec)
    mix = np.zeros(n_samples, dtype=np.float64)

    for idx, (lang, tld, pitch_shift, text) in enumerate(talkers):
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            mp3_path = tmp.name
        try:
            gTTS(text=text, lang=lang, tld=tld, slow=False).save(mp3_path)
            y, _ = librosa.load(mp3_path, sr=TARGET_SR, mono=True)
            if abs(pitch_shift) > 0.05:
                y = librosa.effects.pitch_shift(y, sr=TARGET_SR, n_steps=pitch_shift)
            y = _normalize_active_rms(y, target_rms=TARGET_RMS)
            # Tile and circularly shift so all 4 talkers speak continuously at staggered phases
            tiled = np.tile(y, int(np.ceil(n_samples / len(y))) + 1)[:n_samples]
            shift = int((idx / len(talkers)) * n_samples)
            mix += np.roll(tiled, shift)
        finally:
            if os.path.exists(mp3_path):
                os.remove(mp3_path)

    sos_bp = signal.butter(3, [200.0, 7000.0], btype="bandpass", fs=TARGET_SR, output="sos")
    mix = signal.sosfilt(sos_bp, mix)

    # Seamless cross-fade loop
    ov = int(TARGET_SR * 0.2)
    fade_in = np.sqrt(np.linspace(0.0, 1.0, ov))
    fade_out = np.sqrt(np.linspace(1.0, 0.0, ov))
    mix[:ov] = mix[:ov] * fade_in + mix[-ov:] * fade_out
    mix = mix[:-ov]

    rms = float(np.sqrt(np.mean(mix ** 2)))
    mix = mix * (TARGET_RMS / max(rms, 1e-8))
    mix = np.clip(mix, -0.95, 0.95).astype(np.float32)
    sf.write(str(out_wav), mix, TARGET_SR, subtype="PCM_16")


def generate_all_assets() -> None:
    en_dir = AUDIO_ROOT / "en"
    bn_dir = AUDIO_ROOT / "bn"
    noise_dir = AUDIO_ROOT / "noise"
    for d in (en_dir, bn_dir, noise_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("1/4 Generating English Digits (0-9)...")
    for digit, word in EN_DIGITS.items():
        _synthesize_gtts_wav(word, "en", en_dir / f"en_digit_{digit}.wav", tld=EN_TLD)

    print("2/4 Generating Bengali Digits (0-9)...")
    for digit, word in BN_DIGITS.items():
        _synthesize_gtts_wav(word, "bn", bn_dir / f"bn_digit_{digit}.wav", tld=BN_TLD)

    print("3/4 Generating Bilingual 5-Keyword SIN Sentences (12 EN + 12 BN)...")
    for item in EN_SIN_SENTENCES:
        sid = str(item["id"])
        _synthesize_gtts_wav(str(item["text"]), "en", en_dir / f"{sid}.wav", tld=EN_TLD)

    for item in BN_SIN_SENTENCES:
        sid = str(item["id"])
        _synthesize_gtts_wav(str(item["text"]), "bn", bn_dir / f"{sid}.wav", tld=BN_TLD)

    print("4/4 Generating Calibrated LTASS Speech-Shaped Noise & 4-Talker Babble...")
    _generate_ltass_noise(noise_dir / "ltass_noise.wav", duration_sec=6.0)
    _generate_babble_noise(noise_dir / "babble_4talker.wav", duration_sec=6.0)

    manifest = {
        "sample_rate_hz": TARGET_SR,
        "reference_rms": TARGET_RMS,
        "reference_dbfs": -20.0,
        "languages": {
            "en": {
                "label": "English",
                "digits": {
                    d: {"spoken": w, "asset": f"assets/audio/en/en_digit_{d}.wav"}
                    for d, w in EN_DIGITS.items()
                },
                "sin_sentences": [
                    {**item, "asset": f"assets/audio/en/{item['id']}.wav"}
                    for item in EN_SIN_SENTENCES
                ],
            },
            "bn": {
                "label": "বাংলা (Bengali)",
                "digits": {
                    d: {"spoken": w, "asset": f"assets/audio/bn/bn_digit_{d}.wav"}
                    for d, w in BN_DIGITS.items()
                },
                "sin_sentences": [
                    {**item, "asset": f"assets/audio/bn/{item['id']}.wav"}
                    for item in BN_SIN_SENTENCES
                ],
            },
        },
        "noise": {
            "ltass": "assets/audio/noise/ltass_noise.wav",
            "babble_4talker": "assets/audio/noise/babble_4talker.wav",
        },
    }
    manifest_path = AUDIO_ROOT / "speech_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"Done! All audio assets & manifest written to {AUDIO_ROOT}")


if __name__ == "__main__":
    generate_all_assets()
