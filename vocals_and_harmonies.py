"""
Stage 5: PART VOCALS, HARM1 & HARM2 Autocharting Engine for 7-Bit Rocker (v5.1)
-------------------------------------------------------------------------------
Features:
1. 4-Stage Instrumental / Vocal-Activity Gate (plus --instrumental CLI bypass)
   with Guitar/Synth Bleed Cross-Correlation rejection ("Fresh Snow" guard).
2. Bandpass + pYIN Pitch Extraction (MIDI 36-83) with Delta-F0 Subharmonic
   Correction (SHC), Melisma ('+') segmentation, and Word-Level Talkies ('#'/'^').
3. Dual-Path Lyric & Syllable Alignment:
   - Sidecar .lrc / .txt lyrics or offline faster-whisper / whisper (VAD-gated)
   - Acoustic Vowel-Nucleus Syllabifier fallback (100% offline zero-hallucination)
4. Native Suno Multi-Stem ('vocals_lead.wav' + 'vocals_backing.wav') and
   Single-Stem Demucs ('vocals.wav') routing into PART VOCALS, HARM1, and HARM2.
"""

import os
import re
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

import numpy as np
try:
    import torch
    import torchaudio
    HAS_TORCHAUDIO = True
except Exception:
    HAS_TORCHAUDIO = False
import librosa
from scipy.signal import butter, sosfiltfilt, medfilt
from pytakt import Pitch, NoteEvent, MetaEvent, EventList, M_TRACKNAME, M_LYRIC

try:
    import pyphen
    HAS_PYPHEN = True
except ImportError:
    HAS_PYPHEN = False

# ==========================================
# ROCK BAND 3 / YARG / CLONE HERO CONSTANTS
# ==========================================
SR = 22050
HOP_LENGTH = 256
FRAME_SEC = HOP_LENGTH / float(SR)

TICKS_PER_BEAT = 480
TICKS_PER_MEASURE = 1920
GRID_64TH = 30          # 480 * 4 / 64 = 30 ticks
GRID_128TH = 15         # 480 * 4 / 128 = 15 ticks (used when BPM < 90)

PITCH_MIN = 36          # C1: Lowest valid RB3/YARG vocal pitch
PITCH_MAX = 83          # B4: Avoid 84 (C5) for legacy RB Blitz/Magma compatibility
PITCH_TALKIE_DEFAULT = 60  # C3 nominal pitch for unpitched '#' / '^' tubes
PITCH_PHRASE = 105      # A6: Vocal Phrase Marker
PITCH_OVERDRIVE = 116   # G#7: Overdrive Marker (must match MIDI 105 tick-for-tick)

MIN_PHRASE_TICKS = 480          # Minimum 1 quarter note per Magma spec
PHRASE_PAD_TICKS = 30           # 1/64th note padding before first & after last note
MIN_PHRASE_GAP_TICKS = 30       # Minimum 1/64th note gap between adjacent phrases
MIN_OVERDRIVE_GAP_SEC = 0.605   # >600 ms inter-phrase rest required for OD deployment
FIRST_VOCAL_MIN_SEC = 2.50      # Enforce 2.50s RB3/Magma gamertag rule before first vocal note

# Standard RBN Contraction & Syllabification Overrides
RBN_CONTRACTIONS: Dict[str, List[str]] = {
    "it'd": ["It-", "'d"],
    "it'll": ["It-", "'ll"],
    "must've": ["Must-", "'ve"],
    "should've": ["Should-", "'ve"],
    "would've": ["Would-", "'ve"],
    "could've": ["Could-", "'ve"],
    "shouldn't": ["Should-", "n't"],
    "wouldn't": ["Would-", "n't"],
    "couldn't": ["Could-", "n't"],
    "mustn't": ["Must-", "n't"],
    "doesn't": ["Does-", "n't"],
    "didn't": ["Did-", "n't"],
    "isn't": ["Is-", "n't"],
    "aren't": ["Are-", "n't"],
    "wasn't": ["Was-", "n't"],
    "weren't": ["Were-", "n't"],
    "haven't": ["Have-", "n't"],
    "hasn't": ["Has-", "n't"],
    "hadn't": ["Had-", "n't"],
    "agape": ["A-", "ga-", "pe"],
    "stolen": ["sto-", "len"],
    "away": ["a-", "way"],
    "alive": ["a-", "live"],
    "around": ["a-", "round"],
    "again": ["a-", "gain"],
    "alone": ["a-", "lone"],
    "apart": ["a-", "part"],
    "awake": ["a-", "wake"],
    "aware": ["a-", "ware"],
    "open": ["o-", "pen"],
    "cloudy": ["cloud-", "y"],
    "liquor": ["liq-", "uor"],
    "alright": ["al-", "right"],
    "tonight": ["to-", "night"],
}

# Whisper ASR Hallucination Blacklist on residual stem bleed
WHISPER_HALLUCINATION_PATTERNS = (
    "thank you for watching",
    "thanks for watching",
    "subtitles by",
    "amara.org",
    "please subscribe",
    "like and subscribe",
    "copyright",
    "all rights reserved",
    "transcribed by",
    "music playing",
    "instrumental",
)


@dataclass
class TimedWord:
    text: str
    start_sec: float
    end_sec: float
    phrase_id: int = 0
    syllable_spans: Optional[List[Tuple[str, float, float]]] = None


@dataclass
class VocalNoteTube:
    lyric: str
    midi_pitch: int
    start_sec: float
    end_sec: float
    start_tick: int = 0
    end_tick: int = 0
    unpitched: bool = False
    phrase_id: int = 0


@dataclass
class VocalPhraseSpan:
    phrase_id: int
    start_tick: int
    end_tick: int
    start_sec: float
    end_sec: float
    is_overdrive: bool = False


@dataclass
class ParsedLyricBundle:
    lead_words: List[TimedWord]
    backing_words: List[TimedWord]
    section_markers: List[Tuple[float, str]]  # (time_sec, '[prc_chorus_1]')
    is_explicit_instrumental: bool = False
    source_tier: str = ""


# ==========================================
# 1. INSTRUMENTAL / VOCAL-ACTIVITY GATE
# ==========================================
def _bandpass_filter(y: np.ndarray, sr: int, low_hz: float, high_hz: float) -> np.ndarray:
    nyq = 0.5 * sr
    low = max(20.0 / nyq, min(0.95, low_hz / nyq))
    high = max(low + 0.02, min(0.98, high_hz / nyq))
    sos = butter(4, [low, high], btype="bandpass", output="sos")
    return sosfiltfilt(sos, y)


def evaluate_vocal_activity_gate(
    vocal_wav_path: str,
    stem_dir: str,
    force_instrumental: bool = False,
    is_backing_stem: bool = False,
) -> dict:
    """
    4-Stage Instrumental / Vocal-Activity Gate ("Fresh Snow" & "Great Fairy" Guard).
    Verifies whether a vocal stem contains genuine human singing vs. Demucs bleed or silence.
    """
    if force_instrumental:
        return {
            "active": False,
            "reason": "Forced instrumental via CLI (--instrumental / --no-vocals)",
            "rms": 0.0,
            "active_win_ratio": 0.0,
            "formant_ratio": 0.0,
            "voiced_nuclei": 0,
            "bleed_corr": 0.0,
        }

    if not os.path.exists(vocal_wav_path):
        return {
            "active": False,
            "reason": f"Missing vocal stem ({os.path.basename(vocal_wav_path)})",
            "rms": 0.0,
            "active_win_ratio": 0.0,
            "formant_ratio": 0.0,
            "voiced_nuclei": 0,
            "bleed_corr": 0.0,
        }

    y_vox, sr = librosa.load(vocal_wav_path, sr=SR, mono=True)
    if len(y_vox) < sr * 3:
        return {
            "active": False,
            "reason": "Track shorter than 3.0 seconds",
            "rms": 0.0,
            "active_win_ratio": 0.0,
            "formant_ratio": 0.0,
            "voiced_nuclei": 0,
            "bleed_corr": 0.0,
        }

    vox_rms = float(np.sqrt(np.mean(y_vox ** 2)))
    min_global_rms = 0.0022 if is_backing_stem else 0.0030
    if vox_rms < min_global_rms:
        return {
            "active": False,
            "reason": f"Global RMS ({vox_rms:.5f}) below vocal silence floor ({min_global_rms})",
            "rms": vox_rms,
            "active_win_ratio": 0.0,
            "formant_ratio": 0.0,
            "voiced_nuclei": 0,
            "bleed_corr": 0.0,
        }

    # Stage A: 0.5s Window Activity & Vocal Fundamental + Formant Energy Concentration (130 - 3800 Hz)
    win_samples = int(0.5 * sr)
    n_wins = max(1, len(y_vox) // win_samples)
    y_trim = y_vox[: n_wins * win_samples].reshape(n_wins, win_samples)
    win_rms = np.sqrt(np.mean(y_trim ** 2, axis=1))

    y_formant = _bandpass_filter(y_vox, sr, 130.0, 3800.0)
    f_trim = y_formant[: n_wins * win_samples].reshape(n_wins, win_samples)
    formant_win_rms = np.sqrt(np.mean(f_trim ** 2, axis=1))

    # Load companion stems to check relative audibility & instrumental bleed correlation
    Companion_rms_list = []
    companion_env = np.zeros(n_wins, dtype=np.float64)
    for c_name in ("guitar.wav", "other.wav", "piano.wav"):
        c_path = os.path.join(stem_dir, c_name)
        if os.path.exists(c_path):
            try:
                y_c, _ = librosa.load(c_path, sr=SR, mono=True)
                m_len = min(len(y_c), n_wins * win_samples)
                if m_len >= win_samples:
                    c_wins = m_len // win_samples
                    c_env = np.sqrt(
                        np.mean(y_c[: c_wins * win_samples].reshape(c_wins, win_samples) ** 2, axis=1)
                    )
                    companion_env[:c_wins] = np.maximum(companion_env[:c_wins], c_env)
                    Companion_rms_list.append(float(np.sqrt(np.mean(y_c ** 2))))
            except Exception:
                pass

    max_inst_rms = max(Companion_rms_list) if Companion_rms_list else 0.01
    abs_gate = 0.0032 if is_backing_stem else 0.0040
    rel_gate = 0.08 * companion_env if np.any(companion_env > 0) else 0.0
    audible_mask = (win_rms >= abs_gate) & (win_rms >= rel_gate)

    active_win_ratio = float(np.mean(audible_mask))
    active_seconds = float(np.sum(audible_mask) * 0.5)

    if np.any(audible_mask):
        formant_ratio = float(
            np.sum(formant_win_rms[audible_mask] ** 2) / (np.sum(win_rms[audible_mask] ** 2) + 1e-9)
        )
    else:
        formant_ratio = 0.0

    # Stage B: Guitar / Synth Bleed Cross-Correlation Check ("Fresh Snow" Guard)
    bleed_corr = 0.0
    if np.any(companion_env > 1e-5) and np.std(win_rms) > 1e-6 and np.std(companion_env) > 1e-6:
        bleed_corr = float(np.corrcoef(win_rms, companion_env)[0, 1])

    if vox_rms < 0.32 * max_inst_rms and bleed_corr >= 0.62:
        return {
            "active": False,
            "reason": (
                f"Instrumental bleed rejected (vox_rms={vox_rms:.4f} vs inst_rms={max_inst_rms:.4f}, "
                f"env_corr={bleed_corr:.2f})"
            ),
            "rms": vox_rms,
            "active_win_ratio": active_win_ratio,
            "formant_ratio": formant_ratio,
            "voiced_nuclei": 0,
            "bleed_corr": bleed_corr,
        }

    min_seconds_req = 4.0 if is_backing_stem else 7.5
    min_ratio_req = 0.035 if is_backing_stem else 0.065
    if active_seconds < min_seconds_req and active_win_ratio < min_ratio_req:
        return {
            "active": False,
            "reason": (
                f"Insufficient vocal activity ({active_seconds:.1f}s / {active_win_ratio*100:.1f}% windows)"
            ),
            "rms": vox_rms,
            "active_win_ratio": active_win_ratio,
            "formant_ratio": formant_ratio,
            "voiced_nuclei": 0,
            "bleed_corr": bleed_corr,
        }

    if formant_ratio < 0.42:
        return {
            "active": False,
            "reason": f"Low vocal formant concentration ({formant_ratio:.2f} < 0.42)",
            "rms": vox_rms,
            "active_win_ratio": active_win_ratio,
            "formant_ratio": formant_ratio,
            "voiced_nuclei": 0,
            "bleed_corr": bleed_corr,
        }

    # Stage C: Fast Harmonic / Voiced Syllable Nucleus Count
    # Verify actual sustained vocal nuclei exist in the fundamental + formant range
    rms_frames = librosa.feature.rms(y=y_formant, frame_length=1024, hop_length=HOP_LENGTH)[0]
    flatness = librosa.feature.spectral_flatness(y=y_vox, n_fft=1024, hop_length=HOP_LENGTH)[0]

    # Count distinct syllable-like voiced energy peaks (> 140 ms duration, low flatness)
    p75_rms = float(np.percentile(rms_frames[rms_frames > 0.001], 65)) if np.any(rms_frames > 0.001) else 0.004
    voiced_frame_mask = (rms_frames >= max(0.003, 0.45 * p75_rms)) & (flatness < 0.28)

    # Connected runs of >= 6 frames (~70 ms)
    padded = np.concatenate([[False], voiced_frame_mask, [False]])
    starts = np.where(padded[1:] & ~padded[:-1])[0]
    ends = np.where(~padded[1:] & padded[:-1])[0]
    durations = ends - starts
    voiced_nuclei = int(np.sum(durations >= 6))

    min_nuclei = 6 if is_backing_stem else 14
    if voiced_nuclei < min_nuclei:
        return {
            "active": False,
            "reason": f"Too few sustained vocal syllable nuclei ({voiced_nuclei} < {min_nuclei})",
            "rms": vox_rms,
            "active_win_ratio": active_win_ratio,
            "formant_ratio": formant_ratio,
            "voiced_nuclei": voiced_nuclei,
            "bleed_corr": bleed_corr,
        }

    return {
        "active": True,
        "reason": (
            f"Vocal stem verified ({active_seconds:.1f}s active, formant={formant_ratio:.2f}, "
            f"nuclei={voiced_nuclei})"
        ),
        "rms": vox_rms,
        "active_win_ratio": active_win_ratio,
        "formant_ratio": formant_ratio,
        "voiced_nuclei": voiced_nuclei,
        "bleed_corr": bleed_corr,
        "y_vox": y_vox,
        "y_formant": y_formant,
    }


# ==========================================
# 2. LYRIC SYLLABIFICATION & RBN FORMATTER
# ==========================================
class LyricFormatter:
    """Applies Rock Band 3 / YARG / Clone Hero hyphenation, contraction, and talkie rules."""

    def __init__(self, lang: str = "en_US"):
        self.dic = pyphen.Pyphen(lang=lang) if HAS_PYPHEN else None

    def clean_and_syllabify_word(self, raw_word: str, is_phrase_start: bool = False) -> List[str]:
        # Strip commas, periods, quotes, colons, semicolons; keep ? and ! per RBN spec
        cleaned = re.sub(r'[,"\.\;\:\(\)\[\]]', "", raw_word.strip())
        cleaned = cleaned.strip("'")
        if not cleaned:
            return []

        # Convert literal in-game hyphens '-' to '=' on the preceding syllable
        if "-" in cleaned:
            subparts = [p for p in cleaned.split("-") if p]
            syllables: List[str] = []
            for idx, part in enumerate(subparts):
                part_syls = self._split_single_token(part)
                if not part_syls:
                    continue
                if idx < len(subparts) - 1:
                    part_syls[-1] = part_syls[-1].rstrip("-") + "="
                syllables.extend(part_syls)
        else:
            syllables = self._split_single_token(cleaned)

        if is_phrase_start and syllables:
            syllables[0] = syllables[0][0].upper() + syllables[0][1:]
        return syllables

    def _split_single_token(self, token: str) -> List[str]:
        # Separate trailing ! or ? so hyphenation doesn't break
        punct_match = re.match(r"^([A-Za-z0-9']+?)([\!\?]+)?$", token)
        if punct_match:
            core = punct_match.group(1)
            punct = punct_match.group(2) or ""
        else:
            core = token
            punct = ""

        lower_core = core.lower()
        if lower_core in RBN_CONTRACTIONS:
            syls = list(RBN_CONTRACTIONS[lower_core])
            if core[0].isupper():
                syls[0] = syls[0][0].upper() + syls[0][1:]
            else:
                syls[0] = syls[0].lower()
            syls[-1] = syls[-1] + punct
            return syls

        if self.dic is not None:
            hyphenated = self.dic.inserted(core)
            parts = [p for p in hyphenated.split("-") if p]
        else:
            parts = self._regex_vowel_syllabify(core)

        if len(parts) <= 1:
            return [core + punct]

        out = [f"{p}-" for p in parts[:-1]] + [parts[-1] + punct]
        return out

    @staticmethod
    def _regex_vowel_syllabify(word: str) -> List[str]:
        """Fallback orthographic vowel-cluster syllabifier when pyphen is absent."""
        if len(word) <= 4:
            return [word]
        # Ignore silent trailing 'e' when counting vowel nuclei
        work = word[:-1] if (word.lower().endswith("e") and len(word) > 4) else word
        vowel_spans = list(re.finditer(r"[aeiouyAEIOUY]+", work))
        if len(vowel_spans) <= 1:
            return [word]
        parts = []
        last_idx = 0
        for i in range(len(vowel_spans) - 1):
            v_end = vowel_spans[i].end()
            next_v_start = vowel_spans[i + 1].start()
            split_pt = v_end + max(0, (next_v_start - v_end) // 2)
            if split_pt > last_idx:
                parts.append(word[last_idx:split_pt])
                last_idx = split_pt
        parts.append(word[last_idx:])
        return [p for p in parts if p]


# ==========================================
# 3. PITCH EXTRACTION & SUBHARMONIC CORRECTION
# ==========================================
class MelodicPitchExtractor:
    """Extracts F0 via pYIN, applies Delta-F0 Subharmonic Correction (SHC), and resolves notes."""

    def __init__(self, sr: int = SR, hop_length: int = HOP_LENGTH):
        self.sr = sr
        self.hop_length = hop_length
        self.frame_sec = hop_length / float(sr)

    def extract_clean_f0(
        self,
        y_vocal: np.ndarray,
        phrase_spans: Optional[List[Tuple[float, float]]] = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (f0_clean_hz, voiced_probs, spectral_flatness)."""
        y_filt = _bandpass_filter(y_vocal, self.sr, 75.0, 4200.0)
        flatness = librosa.feature.spectral_flatness(
            y=y_vocal, n_fft=1024, hop_length=self.hop_length
        )[0]
        n_frames = len(flatness)

        if phrase_spans:
            f0 = np.full(n_frames, np.nan, dtype=np.float64)
            voiced_probs = np.zeros(n_frames, dtype=np.float64)
            slices_audio = []
            slice_meta = []
            pad_samples = 2 * self.hop_length
            for ps, pe in phrase_spans:
                f_s = max(0, int(round(ps / self.frame_sec)) - 2)
                f_e = min(n_frames, int(round(pe / self.frame_sec)) + 2)
                if f_e <= f_s:
                    continue
                s0 = f_s * self.hop_length
                s1 = min(len(y_filt), f_e * self.hop_length)
                if s1 - s0 < 1024:
                    continue
                slices_audio.append(y_filt[s0:s1])
                slices_audio.append(np.zeros(pad_samples, dtype=y_filt.dtype))
                slice_meta.append((f_s, f_e, s1 - s0))
            if slices_audio:
                y_packed = np.concatenate(slices_audio)
                sr_pyin = max(11025, self.sr // 2)
                hop_pyin = max(128, self.hop_length // 2)
                f0_p, _, vp_p = librosa.pyin(
                    y_packed[::2],
                    fmin=float(librosa.midi_to_hz(PITCH_MIN)),
                    fmax=float(librosa.midi_to_hz(PITCH_MAX)),
                    sr=sr_pyin,
                    frame_length=1024,
                    hop_length=hop_pyin,
                    resolution=0.25,
                    fill_na=np.nan,
                )
                sample_cursor = 0
                for f_s, f_e, n_samp in slice_meta:
                    p_start = sample_cursor // self.hop_length
                    n_f = min(f_e - f_s, max(0, len(f0_p) - p_start))
                    if n_f > 0:
                        f0[f_s : f_s + n_f] = f0_p[p_start : p_start + n_f]
                        voiced_probs[f_s : f_s + n_f] = vp_p[p_start : p_start + n_f]
                    sample_cursor += n_samp + pad_samples
        else:
            sr_pyin = max(11025, self.sr // 2)
            hop_pyin = max(128, self.hop_length // 2)
            f0, _, voiced_probs = librosa.pyin(
                y_filt[::2],
                fmin=float(librosa.midi_to_hz(PITCH_MIN)),
                fmax=float(librosa.midi_to_hz(PITCH_MAX)),
                sr=sr_pyin,
                frame_length=1024,
                hop_length=hop_pyin,
                resolution=0.25,
                fill_na=np.nan,
            )

        f0_clean = self.subharmonic_correction(f0)
        min_len = min(len(f0_clean), len(voiced_probs), len(flatness))
        return f0_clean[:min_len], voiced_probs[:min_len], flatness[:min_len]

    @staticmethod
    def subharmonic_correction(
        f0: np.ndarray, max_semitone_jump_per_frame: float = 4.5
    ) -> np.ndarray:
        """
        Suppresses single-frame octave/subharmonic glitches using first-order log-F0 deltas
        followed by a 5-frame median smoothing pass on voiced islands.
        """
        valid = ~np.isnan(f0) & (f0 > 0)
        if not np.any(valid):
            return f0
        midi_curve = np.where(valid, librosa.hz_to_midi(np.maximum(f0, 1e-5)), np.nan)
        corrected = midi_curve.copy()
        last_val = np.nan
        streak_rejected = 0

        for i in range(len(corrected)):
            if np.isnan(corrected[i]):
                streak_rejected = 0
                continue
            if not np.isnan(last_val):
                delta = corrected[i] - last_val
                # Reject sudden 1-3 frame octave/fifth drops caused by creaky voice or consonants
                if abs(delta) >= max_semitone_jump_per_frame and streak_rejected < 3:
                    corrected[i] = last_val
                    streak_rejected += 1
                else:
                    last_val = corrected[i]
                    streak_rejected = 0
            else:
                last_val = corrected[i]

        # Apply 5-frame median filter inside contiguous voiced spans
        padded = np.concatenate([[False], ~np.isnan(corrected), [False]])
        starts = np.where(padded[1:] & ~padded[:-1])[0]
        ends = np.where(~padded[1:] & padded[:-1])[0]
        for s, e in zip(starts, ends):
            if e - s >= 5:
                corrected[s:e] = medfilt(corrected[s:e], kernel_size=5)

        # Bridge short consonant gaps (<= 14 frames / ~160ms) between voiced vowel islands
        for idx in range(len(starts) - 1):
            gap_s = ends[idx]
            gap_e = starts[idx + 1]
            if 0 < (gap_e - gap_s) <= 14:
                v0 = corrected[gap_s - 1]
                v1 = corrected[gap_e]
                if not np.isnan(v0) and not np.isnan(v1) and abs(v1 - v0) <= 12.0:
                    corrected[gap_s:gap_e] = np.linspace(v0, v1, gap_e - gap_s + 2)[1:-1]

        return np.where(~np.isnan(corrected), librosa.midi_to_hz(corrected), np.nan)

    def resolve_word_to_tubes(
        self,
        word_text: str,
        syllables: List[str],
        word_start_sec: float,
        word_end_sec: float,
        f0_hz: np.ndarray,
        voiced_probs: np.ndarray,
        flatness: np.ndarray,
        rms_env: np.ndarray,
        phrase_id: int,
        voicing_threshold: float = 0.25,
        min_melisma_dur_sec: float = 0.17,
        syllable_spans: Optional[List[Tuple[str, float, float]]] = None,
    ) -> List[VocalNoteTube]:
        """
        Maps a word and its syllables into RBN-compliant VocalNoteTubes:
        - Evaluates unpitched talkie ('#' vs '^') across the word's vowel nucleus so pitched and
          unpitched syllables never mix inside one word.
        - Splits word duration across syllables proportionally to acoustic vowel-nucleus energy.
        - Detects multi-note melismas ('+') when a syllable steps >= 2 semitones.
        """
        if not syllables:
            return []

        w_f0 = max(0, int(round(word_start_sec / self.frame_sec)))
        w_f1 = min(len(f0_hz), max(w_f0 + 1, int(round(word_end_sec / self.frame_sec))))

        word_prob = voiced_probs[w_f0:w_f1]
        word_flat = flatness[w_f0:w_f1]
        word_f0 = f0_hz[w_f0:w_f1]
        valid_f0_mask = ~np.isnan(word_f0) & (word_f0 > 0)

        # If a short word lands on a momentary consonant dip inside a voiced phrase,
        # check the immediate phrase neighborhood (±16 frames / ±185 ms)
        if np.sum(valid_f0_mask) < 2:
            n_f0 = max(0, w_f0 - 16)
            n_f1 = min(len(f0_hz), w_f1 + 16)
            neigh_f0 = f0_hz[n_f0:n_f1]
            neigh_prob = voiced_probs[n_f0:n_f1]
            neigh_valid = ~np.isnan(neigh_f0) & (neigh_f0 > 0)
            if np.sum(neigh_valid) >= 3 and float(np.percentile(neigh_prob, 75)) >= voicing_threshold:
                word_f0 = neigh_f0
                word_prob = neigh_prob
                valid_f0_mask = neigh_valid

        # 1. Word-Level Unpitched Talkie Gate (evaluated on the vowel nucleus)
        p75_prob = float(np.percentile(word_prob, 75)) if len(word_prob) > 0 else 0.0
        nucleus_flat = (
            float(np.median(word_flat[valid_f0_mask]))
            if (len(word_flat) == len(valid_f0_mask) and np.any(valid_f0_mask))
            else (float(np.median(word_flat)) if len(word_flat) > 0 else 1.0)
        )
        word_is_unpitched = (
            (p75_prob < voicing_threshold and np.sum(valid_f0_mask) < 2)
            or np.sum(valid_f0_mask) == 0
            or nucleus_flat > 0.35
        )

        # Choose '^' (generous talkie) for short soft-onset words ('w', 'y', 'h') or exclamations
        clean_alpha = re.sub(r"[^a-zA-Z]", "", word_text).lower()
        use_caret = len(syllables) <= 2 and (
            clean_alpha.startswith(("w", "y", "h")) or word_text.endswith("!")
        )
        talkie_suffix = "^" if use_caret else "#"

        # 2. Sub-divide word interval into syllable windows using CTC spans or internal vowel-onset peaks & consonant RMS dips
        n_syls = len(syllables)
        if syllable_spans is not None and len(syllable_spans) == n_syls:
            syl_spans = [(float(s0), max(float(s0) + 0.035, float(s1))) for _, s0, s1 in syllable_spans]
        elif n_syls == 1:
            syl_spans = [(word_start_sec, word_end_sec)]
        else:
            weights = np.array(
                [max(1.0, float(len(re.sub(r"[^a-zA-Z]", "", s)))) for s in syllables],
                dtype=np.float64,
            )
            weights /= np.sum(weights)
            cum_w = np.concatenate([[0.0], np.cumsum(weights)])
            total_w_dur = max(0.06 * n_syls, word_end_sec - word_start_sec)

            w_rms = (
                rms_env[w_f0:w_f1]
                if (rms_env is not None and len(rms_env) >= w_f1 and w_f1 > w_f0)
                else np.array([], dtype=np.float64)
            )
            L_w = len(w_rms)
            bound_secs = [word_start_sec + float(cum_w[idx]) * total_w_dur for idx in range(n_syls + 1)]

            if L_w >= max(6, 3 * n_syls) and float(np.max(w_rms)) > 0.0:
                max_w_rms = float(np.max(w_rms)) + 1e-8
                valley_depth = 1.0 - (w_rms / max_w_rms)
                pos_flux = np.zeros(L_w, dtype=np.float64)
                for r_idx in range(L_w - 1):
                    lookahead_hi = min(L_w, r_idx + 4)
                    pos_flux[r_idx] = max(0.0, float(np.max(w_rms[r_idx + 1 : lookahead_hi]) - w_rms[r_idx])) / max_w_rms
                b_affinity = 0.55 * valley_depth + 0.45 * pos_flux

                min_step_f = max(2, int(round(0.045 / self.frame_sec)))
                prev_r = 0
                avg_syl_f = float(L_w) / float(n_syls)
                search_rad = max(2, int(round(0.40 * avg_syl_f)))

                for idx in range(1, n_syls):
                    exp_r = float(cum_w[idx]) * float(L_w)
                    rem_syls = n_syls - idx
                    lo_r = max(prev_r + min_step_f, int(round(exp_r)) - search_rad)
                    hi_r = min(L_w - rem_syls * min_step_f, int(round(exp_r)) + search_rad)
                    if hi_r >= lo_r and lo_r > 0 and hi_r < L_w:
                        cand_r = np.arange(lo_r, hi_r + 1, dtype=np.float64)
                        dist_pen = 0.25 * ((cand_r - exp_r) / max(2.5, avg_syl_f)) ** 2
                        scores = b_affinity[lo_r : hi_r + 1] - dist_pen
                        best_r = lo_r + int(np.argmax(scores))
                        bound_secs[idx] = word_start_sec + float(best_r) * self.frame_sec
                        prev_r = best_r
                    else:
                        prev_r = max(prev_r + 1, min(L_w - 1, int(round(exp_r))))

            syl_spans = []
            for idx in range(n_syls):
                s_t0 = bound_secs[idx]
                s_t1 = bound_secs[idx + 1]
                # Clamp syllable tail if RMS drops below 25% of syllable peak
                sf0 = max(0, int(round(s_t0 / self.frame_sec)))
                sf1 = min(len(rms_env) if rms_env is not None else 0, max(sf0 + 1, int(round(s_t1 / self.frame_sec))))
                if rms_env is not None and (sf1 - sf0) >= 4:
                    s_rms = rms_env[sf0:sf1]
                    s_peak = float(np.max(s_rms))
                    if s_peak > 0.0:
                        pk_i = int(np.argmax(s_rms))
                        for tail_i in range(pk_i + 1, len(s_rms)):
                            if float(np.max(s_rms[tail_i:])) < 0.25 * s_peak:
                                clamped_t1 = float(sf0 + tail_i) * self.frame_sec
                                s_t1 = max(s_t0 + 0.045, min(s_t1, clamped_t1))
                                break
                # Leave a 12ms micro-separation between syllables of a word
                if idx < n_syls - 1 and (s_t1 - s_t0) > 0.05:
                    s_t1 -= 0.012
                syl_spans.append((s_t0, max(s_t0 + 0.035, s_t1)))

        tubes: List[VocalNoteTube] = []
        for syl_text, (s_start, s_end) in zip(syllables, syl_spans):
            if word_is_unpitched:
                # Place '#' or '^' AFTER any trailing hyphen per RBN/Magma rule (e.g. 'cow-#')
                tagged_lyric = f"{syl_text}{talkie_suffix}"
                tubes.append(
                    VocalNoteTube(
                        lyric=tagged_lyric,
                        midi_pitch=PITCH_TALKIE_DEFAULT,
                        start_sec=s_start,
                        end_sec=s_end,
                        unpitched=True,
                        phrase_id=phrase_id,
                    )
                )
                continue

            sf0 = max(0, int(round(s_start / self.frame_sec)))
            sf1 = min(len(f0_hz), max(sf0 + 1, int(round(s_end / self.frame_sec))))
            seg_f0 = f0_hz[sf0:sf1]
            seg_valid = ~np.isnan(seg_f0) & (seg_f0 > 0)

            if np.sum(seg_valid) == 0:
                # Borrow word's median voiced pitch so we never mix pitched & unpitched in one word
                fallback_midi = int(
                    np.clip(
                        np.round(np.median(librosa.hz_to_midi(word_f0[valid_f0_mask]))),
                        PITCH_MIN,
                        PITCH_MAX,
                    )
                )
                tubes.append(
                    VocalNoteTube(
                        lyric=syl_text,
                        midi_pitch=fallback_midi,
                        start_sec=s_start,
                        end_sec=s_end,
                        unpitched=False,
                        phrase_id=phrase_id,
                    )
                )
                continue

            midi_frames = np.clip(
                np.round(librosa.hz_to_midi(seg_f0[seg_valid])).astype(int),
                PITCH_MIN,
                PITCH_MAX,
            )
            n_voiced_raw = len(midi_frames)
            if len(midi_frames) >= 7:
                midi_frames = midi_frames[3:]

            syl_dur = s_end - s_start
            # Check for genuine 2-note melisma ('+') on sustained syllables (>= 340 ms, >= 12 voiced frames, pitch-stable halves)
            if syl_dur >= max(0.34, min_melisma_dur_sec * 2.0) and n_voiced_raw >= 12 and len(midi_frames) >= 8:
                mid_idx = len(midi_frames) // 2
                half1 = midi_frames[:mid_idx]
                half2 = midi_frames[mid_idx:]
                p1 = int(np.median(half1))
                p2 = int(np.median(half2))
                std1 = float(np.std(half1))
                std2 = float(np.std(half2))
                if abs(p1 - p2) >= 2 and std1 <= 1.5 and std2 <= 1.5:
                    mid_sec = s_start + 0.5 * syl_dur
                    slide_gap = 0.016  # 16ms gap -> snapped to 15/30 tick slide connector
                    tubes.append(
                        VocalNoteTube(
                            lyric=syl_text,
                            midi_pitch=p1,
                            start_sec=s_start,
                            end_sec=max(s_start + 0.04, mid_sec - slide_gap),
                            unpitched=False,
                            phrase_id=phrase_id,
                        )
                    )
                    tubes.append(
                        VocalNoteTube(
                            lyric="+",
                            midi_pitch=p2,
                            start_sec=mid_sec,
                            end_sec=s_end,
                            unpitched=False,
                            phrase_id=phrase_id,
                        )
                    )
                    continue

            median_pitch = int(np.median(midi_frames))
            tubes.append(
                VocalNoteTube(
                    lyric=syl_text,
                    midi_pitch=median_pitch,
                    start_sec=s_start,
                    end_sec=s_end,
                    unpitched=False,
                    phrase_id=phrase_id,
                )
            )

        return tubes


# ==========================================
# 4. PHRASE SEGMENTATION & LYRIC EXTRACTION
# ==========================================
def detect_active_vocal_phrases(
    y_formant: np.ndarray,
    sr: int = SR,
    hop_length: int = HOP_LENGTH,
    min_rest_sec: float = 0.38,
    max_phrase_sec: float = 4.80,
) -> List[Tuple[float, float]]:
    """
    Slices the vocal stem into breath-sized active singing phrases ([(start_sec, end_sec), ...]).
    Prevents Whisper or pitch trackers from running over silent/instrumental bars.
    """
    rms = librosa.feature.rms(y=y_formant, frame_length=1024, hop_length=hop_length)[0]
    frame_sec = hop_length / float(sr)
    nz = rms[rms > 0.0015]
    if len(nz) == 0:
        return []

    thresh = max(0.0028, float(np.percentile(nz, 30)) * 0.55)
    active = rms >= thresh

    # Bridge micro-gaps shorter than min_rest_sec (consonant closures)
    min_rest_frames = max(2, int(round(min_rest_sec / frame_sec)))
    padded = np.concatenate([[True], ~active, [True]])
    gap_starts = np.where(padded[1:] & ~padded[:-1])[0]
    gap_ends = np.where(~padded[1:] & padded[:-1])[0]
    for gs, ge in zip(gap_starts, gap_ends):
        if gs > 0 and ge < len(active) and (ge - gs) < min_rest_frames:
            active[gs:ge] = True

    # Extract contiguous phrase spans
    p_act = np.concatenate([[False], active, [False]])
    p_starts = np.where(p_act[1:] & ~p_act[:-1])[0]
    p_ends = np.where(~p_act[1:] & p_act[:-1])[0]

    phrases: List[Tuple[float, float]] = []
    max_frames = int(round(max_phrase_sec / frame_sec))

    for s_idx, e_idx in zip(p_starts, p_ends):
        dur_sec = (e_idx - s_idx) * frame_sec
        if dur_sec < 0.16:
            continue
        t0 = max(FIRST_VOCAL_MIN_SEC, s_idx * frame_sec)
        t1 = e_idx * frame_sec
        if t1 <= t0 + 0.12:
            continue

        # Split overly long continuous singing spans (> max_phrase_sec) at local energy minima
        cur_s = int(round(t0 / frame_sec))
        while (e_idx - cur_s) > max_frames:
            search_lo = cur_s + int(0.55 * max_frames)
            search_hi = min(e_idx - 4, cur_s + max_frames)
            if search_hi <= search_lo:
                break
            split_rel = int(np.argmin(rms[search_lo:search_hi]))
            split_idx = search_lo + split_rel
            phrases.append((cur_s * frame_sec, split_idx * frame_sec))
            cur_s = split_idx + 2
        if (e_idx - cur_s) * frame_sec >= 0.15:
            phrases.append((cur_s * frame_sec, e_idx * frame_sec))

    return phrases


def discover_lyrics_file_or_tags(
    stem_dir: str,
    song_title: str = "",
    song_id: str = "",
    lyrics_path: Optional[str] = None,
    audio_path: Optional[str] = None,
    album_dir: Optional[str] = None,
) -> Tuple[Optional[str], str]:
    """
    4-Tier Lyric Ingestion Discovery:
      - Explicit CLI override (--lyrics <path>)
      - Tier 1: Synced .lrc sidecar (<song>.lrc, lyrics.lrc)
      - Tier 2: Plain .txt sidecar (<song>.txt, lyrics.txt)
      - Tier 3: Embedded ID3 / Vorbis / MP4 tags (USLT / SYLT / LYRICS) extracted from audio_path
    Returns (resolved_lyrics_file_path, tier_label) or (None, "").
    """
    if lyrics_path and os.path.isfile(lyrics_path):
        ext = os.path.splitext(lyrics_path)[1].lower()
        tier = "Tier 1 (Explicit .lrc)" if ext == ".lrc" else "Tier 2 (Explicit .txt)"
        return lyrics_path, tier

    search_dirs: List[str] = []
    for d in (
        stem_dir,
        os.path.dirname(os.path.abspath(audio_path)) if audio_path else "",
        album_dir or "",
    ):
        if d and os.path.isdir(d) and d not in search_dirs:
            search_dirs.append(d)

    # Also check Benchmark Songs/<song_id> Stems, Benchmark Songs/, Test Songs/<song_id> Stems, and Test Songs/
    root_dir = os.path.dirname(os.path.abspath(__file__))
    test_songs_dir = os.path.join(root_dir, "Test Songs")
    benchmark_songs_dir = os.path.join(root_dir, "Benchmark Songs")
    stem_base_id = song_id or os.path.basename(os.path.normpath(stem_dir))
    for extra_d in (
        os.path.join(benchmark_songs_dir, f"{stem_base_id} Stems"),
        os.path.join(benchmark_songs_dir, stem_base_id),
        benchmark_songs_dir,
        os.path.join(test_songs_dir, f"{stem_base_id} Stems"),
        os.path.join(test_songs_dir, stem_base_id),
        test_songs_dir,
    ):
        if os.path.isdir(extra_d) and extra_d not in search_dirs:
            search_dirs.append(extra_d)

    audio_base = os.path.splitext(os.path.basename(audio_path))[0] if audio_path else ""
    clean_song_title = re.sub(r"^B\d{1,2}-\s*", "", song_title or "").strip()
    name_stems = []
    for n in (song_id, stem_base_id, audio_base, clean_song_title, song_title, "lyrics"):
        if n and n not in name_stems:
            name_stems.append(n)

    shared_root_dirs = {
        os.path.normcase(os.path.abspath(test_songs_dir)),
        os.path.normcase(os.path.abspath(benchmark_songs_dir)),
    }

    # Tier 1: Synced .lrc File
    for s_dir in search_dirs:
        for base in name_stems:
            if base == "lyrics" and os.path.normcase(os.path.abspath(s_dir)) in shared_root_dirs:
                continue
            cand = os.path.join(s_dir, f"{base}.lrc")
            if os.path.isfile(cand):
                return cand, f"Tier 1 (.lrc: {os.path.basename(cand)})"

    # Tier 2: Plain .txt File
    for s_dir in search_dirs:
        for base in name_stems:
            if base == "lyrics" and os.path.normcase(os.path.abspath(s_dir)) in shared_root_dirs:
                continue
            cand = os.path.join(s_dir, f"{base}.txt")
            if os.path.isfile(cand):
                return cand, f"Tier 2 (.txt: {os.path.basename(cand)})"

    # Tier 3: Embedded ID3 / Vorbis / MP4 Tags (USLT / SYLT / LYRICS)
    if audio_path and os.path.isfile(audio_path):
        embedded_txt = _extract_embedded_lyrics_text(audio_path)
        if embedded_txt and embedded_txt.strip():
            os.makedirs(stem_dir, exist_ok=True)
            is_lrc = bool(re.search(r"\[\d+:\d+(?:\.\d+)?\]", embedded_txt))
            out_ext = ".lrc" if is_lrc else ".txt"
            cached_path = os.path.join(stem_dir, f"_embedded_lyrics{out_ext}")
            with open(cached_path, "w", encoding="utf-8") as f:
                f.write(embedded_txt)
            return cached_path, f"Tier 3 (Embedded ID3/Vorbis {out_ext})"

    return None, ""


def _extract_embedded_lyrics_text(audio_path: str) -> str:
    """Extracts embedded USLT / SYLT / LYRICS text from an audio file via ffprobe or mutagen."""
    import json
    import shutil
    import subprocess

    ffprobe_exe = shutil.which("ffprobe")
    if not ffprobe_exe:
        for cand in (
            r"C:\Users\aebur\miniconda3\envs\autocharter\Library\bin\ffprobe.exe",
            r"C:\Users\aebur\miniconda3\Library\bin\ffprobe.exe",
            r"C:\ffmpeg\bin\ffprobe.exe",
        ):
            if os.path.exists(cand):
                ffprobe_exe = cand
                break

    if ffprobe_exe:
        try:
            res = subprocess.run(
                [ffprobe_exe, "-v", "quiet", "-print_format", "json", "-show_format", audio_path],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if res.returncode == 0 and res.stdout:
                data = json.loads(res.stdout)
                tags = data.get("format", {}).get("tags", {}) or {}
                for k, v in tags.items():
                    kl = str(k).lower()
                    if v and ("lyric" in kl or "uslt" in kl or "sylt" in kl or kl == "©lyr"):
                        return str(v).strip()
        except Exception:
            pass

    try:
        import mutagen  # type: ignore

        mf = mutagen.File(audio_path)
        if mf and getattr(mf, "tags", None):
            for k in mf.tags.keys():
                kl = str(k).lower()
                if "lyric" in kl or "uslt" in kl or "sylt" in kl or "©lyr" in kl:
                    val = mf.tags[k]
                    if hasattr(val, "text"):
                        txt = val.text
                        if isinstance(txt, list):
                            return "\n".join(str(x) for x in txt).strip()
                        return str(txt).strip()
                    if isinstance(val, list) and val:
                        return str(val[0]).strip()
                    return str(val).strip()
    except Exception:
        pass

    return ""


def check_explicit_instrumental_lyrics(lyrics_path: Optional[str]) -> Optional[str]:
    """
    Implicit Instrumental Detection:
    If a discovered lyric file is empty (0 non-comment lines) or contains a single
    `[Instrumental]` tag, returns the skip reason before any audio DSP runs.
    """
    if not lyrics_path or not os.path.exists(lyrics_path):
        return None
    try:
        with open(lyrics_path, "r", encoding="utf-8", errors="ignore") as f:
            raw_lines = [ln.strip() for ln in f.readlines()]
    except Exception:
        return None

    non_empty = [ln for ln in raw_lines if ln and not ln.startswith("#")]
    if not non_empty:
        return f"Empty lyrics file ({os.path.basename(lyrics_path)}) marks track as instrumental"
    if len(non_empty) == 1 and re.fullmatch(r"\[?\s*instrumental\s*\]?", non_empty[0], re.I):
        return f"Explicit [Instrumental] tag in {os.path.basename(lyrics_path)}"
    return None


_MMS_FA_CACHE: Dict[str, object] = {}
CTC_SAMPLE_RATE = 16000
CTC_HOP_SAMPLES = 320
CTC_FRAME_SEC = CTC_HOP_SAMPLES / float(CTC_SAMPLE_RATE)  # 0.020s (20 ms per CTC frame)


def _get_mms_fa_bundle() -> Tuple[Optional[object], Optional[Dict[str, int]]]:
    """Lazy-loads and caches torchaudio.pipelines.MMS_FA model and character dictionary."""
    if "loaded" in _MMS_FA_CACHE:
        return _MMS_FA_CACHE.get("model"), _MMS_FA_CACHE.get("dict")  # type: ignore
    try:
        import torch  # noqa: F401
        import torchaudio

        bundle = torchaudio.pipelines.MMS_FA
        model = bundle.get_model(with_star=False)
        model.eval()
        char_dict = dict(bundle.get_dict(star=None))
        _MMS_FA_CACHE["model"] = model
        _MMS_FA_CACHE["dict"] = char_dict
        _MMS_FA_CACHE["loaded"] = True
        return model, char_dict
    except Exception:
        _MMS_FA_CACHE["model"] = None
        _MMS_FA_CACHE["dict"] = None
        _MMS_FA_CACHE["loaded"] = True
        return None, None


def _get_or_compute_ctc_emissions(
    y_audio: np.ndarray,
    sr: int = SR,
    stem_dir: Optional[str] = None,
    min_duration_sec: float = 15.0,
) -> Tuple[Optional[np.ndarray], Optional[Dict[str, int]]]:
    """
    Computes (or loads from `<stem_dir>/_mms_fa_emissions.npy`) the 20ms CTC character
    log-probability emissions using `torchaudio.pipelines.MMS_FA` on 16 kHz vocal audio.
    """
    if y_audio is None or len(y_audio) < int(sr * min_duration_sec):
        return None, None

    model, char_dict = _get_mms_fa_bundle()
    if model is None or char_dict is None:
        return None, None

    try:
        import torch

        y_16k = (
            librosa.resample(y_audio, orig_sr=sr, target_sr=CTC_SAMPLE_RATE)
            if sr != CTC_SAMPLE_RATE
            else y_audio
        )
        expected_frames = len(y_16k) // CTC_HOP_SAMPLES
        cache_file = (
            os.path.join(stem_dir, "_mms_fa_emissions.npy")
            if (stem_dir and os.path.isdir(stem_dir))
            else None
        )
        if cache_file and os.path.isfile(cache_file):
            try:
                cached_em = np.load(cache_file)
                if abs(int(cached_em.shape[0]) - expected_frames) <= 12:
                    return cached_em.astype(np.float32), char_dict
            except Exception:
                pass

        # Run MMS_FA in 30-second chunks to keep memory footprint low and CPU throughput fast
        chunk_samples = 30 * CTC_SAMPLE_RATE
        em_chunks: List[np.ndarray] = []
        with torch.inference_mode():
            for s0 in range(0, len(y_16k), chunk_samples):
                seg = y_16k[s0 : s0 + chunk_samples]
                if len(seg) < CTC_HOP_SAMPLES * 2:
                    break
                wav_t = torch.from_numpy(np.ascontiguousarray(seg, dtype=np.float32)).unsqueeze(0)
                em_t, _ = model(wav_t)  # type: ignore
                em_chunks.append(em_t[0].cpu().numpy().astype(np.float32))

        if not em_chunks:
            return None, None

        full_em = np.concatenate(em_chunks, axis=0)
        if cache_file:
            try:
                np.save(cache_file, full_em.astype(np.float16))
            except Exception:
                pass
        return full_em, char_dict
    except Exception:
        return None, None


def _read_lead_in_pad_sec(
    stem_dir: Optional[str] = None,
    lyrics_path: Optional[str] = None,
) -> float:
    """Reads `<stem_dir>/.lead_in_pad_sec` (defaulting to 0.0 if absent)."""
    cand_dirs = []
    if stem_dir and os.path.isdir(stem_dir):
        cand_dirs.append(stem_dir)
    if lyrics_path and os.path.exists(lyrics_path):
        l_dir = os.path.dirname(os.path.abspath(lyrics_path))
        if l_dir not in cand_dirs:
            cand_dirs.append(l_dir)
    for d in cand_dirs:
        p = os.path.join(d, ".lead_in_pad_sec")
        if os.path.isfile(p):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    return max(0.0, float(f.read().strip()))
            except Exception:
                pass
    return 0.0


def _align_line_words_with_ctc(
    line_text: str,
    win_start_sec: float,
    win_end_sec: float,
    phrase_id: int,
    ctc_emissions: np.ndarray,
    char_dict: Dict[str, int],
    rms_env: Optional[np.ndarray],
    frame_sec: float,
    formatter: LyricFormatter,
) -> Optional[List[TimedWord]]:
    """
    Aligns the words and internal syllables of `line_text` inside `[win_start_sec, win_end_sec]`
    using `torchaudio.functional.forced_align` + `merge_tokens` on the MMS_FA CTC emissions,
    clamping each syllable's tail where `rms_env` drops below `0.22 * syllable_peak_rms`.
    """
    words = [w for w in line_text.split() if w.strip()]
    if not words or ctc_emissions is None or len(ctc_emissions) == 0:
        return None

    # Trim trailing silence inside [win_start_sec, win_end_sec] before running forced_align
    eff_end_sec = win_end_sec
    if rms_env is not None and len(rms_env) > 0:
        r_f0 = max(0, int(round(win_start_sec / frame_sec)))
        r_f1 = min(len(rms_env), max(r_f0 + 2, int(round(win_end_sec / frame_sec))))
        if (r_f1 - r_f0) >= 8:
            sub_r = rms_env[r_f0:r_f1]
            p85_r = float(np.percentile(sub_r, 85)) if len(sub_r) > 0 else 0.0
            act_thr = max(0.0025, 0.14 * p85_r)
            act_rel = np.where(sub_r >= act_thr)[0]
            if act_rel.size > 0:
                last_act_sec = float(r_f0 + int(act_rel[-1]) + 1) * frame_sec + 0.18
                eff_end_sec = max(win_start_sec + 0.35, min(win_end_sec, last_act_sec))

    c_f0 = max(0, min(len(ctc_emissions) - 1, int(round(win_start_sec / CTC_FRAME_SEC))))
    c_f1 = min(len(ctc_emissions), max(c_f0 + 2, int(round(eff_end_sec / CTC_FRAME_SEC))))
    em_slice = ctc_emissions[c_f0:c_f1]

    digit_map = {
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

    # Build per-word syllable list and character token sequence
    word_syl_entries: List[Tuple[str, List[Tuple[str, List[int]]]]] = []
    flat_ids: List[int] = []
    for w_idx, w in enumerate(words):
        syls = formatter.clean_and_syllabify_word(w, is_phrase_start=(w_idx == 0))
        if not syls:
            continue
        s_list: List[Tuple[str, List[int]]] = []
        for s_txt in syls:
            norm_s = s_txt.lower()
            for dg, d_word in digit_map.items():
                norm_s = norm_s.replace(dg, d_word)
            c_ids = [char_dict[c] for c in norm_s if c in char_dict and c not in ("-", "*")]
            if not c_ids and "a" in char_dict:
                c_ids = [char_dict["a"]]
            if c_ids:
                s_list.append((s_txt, c_ids))
                flat_ids.extend(c_ids)
        if s_list:
            word_syl_entries.append((w, s_list))

    if not flat_ids or em_slice.shape[0] <= len(flat_ids) * 2:
        return None

    try:
        import torch
        import torchaudio

        em_tensor = torch.from_numpy(np.ascontiguousarray(em_slice, dtype=np.float32)).unsqueeze(0)
        targets_tensor = torch.tensor([flat_ids], dtype=torch.int32)
        alignments, scores = torchaudio.functional.forced_align(em_tensor, targets_tensor, blank=0)
        token_spans = torchaudio.functional.merge_tokens(alignments[0], scores[0])
        if len(token_spans) != len(flat_ids):
            return None
        mean_score = float(np.mean([float(sp.score) for sp in token_spans]))
        if mean_score < -6.5:
            return None
    except Exception:
        return None

    base_sec = float(c_f0) * CTC_FRAME_SEC
    # Extract flat syllable spans: [w_idx, syl_text, s_start_sec, s_ctc_end_sec]
    flat_syls: List[List[object]] = []
    cur_tok = 0
    for w_idx, (_, s_list) in enumerate(word_syl_entries):
        for s_txt, c_ids in s_list:
            n_c = len(c_ids)
            s_start = max(win_start_sec, base_sec + float(token_spans[cur_tok].start) * CTC_FRAME_SEC)
            s_ctc_end = min(
                win_end_sec,
                base_sec + float(token_spans[cur_tok + n_c - 1].end) * CTC_FRAME_SEC,
            )
            flat_syls.append([w_idx, s_txt, s_start, max(s_start + 0.04, s_ctc_end)])
            cur_tok += n_c

    if not flat_syls:
        return None

    # Enforce monotonic starts and clamp each syllable's vowel tail where rms_env drops below 0.22 * peak_rms
    M = len(flat_syls)
    for m in range(M):
        s_start = float(flat_syls[m][2])  # type: ignore
        s_ctc_end = float(flat_syls[m][3])  # type: ignore
        if m > 0:
            prev_end = float(flat_syls[m - 1][3])  # type: ignore
            if s_start < prev_end + 0.012:
                prev_start = float(flat_syls[m - 1][2])  # type: ignore
                s_start = max(s_start, prev_start + 0.050)
                flat_syls[m - 1][3] = max(prev_start + 0.038, s_start - 0.012)
                flat_syls[m][2] = s_start

        if m + 1 < M:
            next_start = float(flat_syls[m + 1][2])  # type: ignore
            s_limit = max(s_start + 0.050, next_start - 0.015)
        else:
            s_limit = min(eff_end_sec, max(s_start + 0.080, s_ctc_end + 4.50))

        s_end = max(min(s_limit, s_ctc_end), s_limit)
        if rms_env is not None and len(rms_env) > 0:
            rf0 = max(0, int(round(s_start / frame_sec)))
            rf1 = min(len(rms_env), max(rf0 + 1, int(round(s_limit / frame_sec))))
            if (rf1 - rf0) >= 4:
                s_rms = rms_env[rf0:rf1]
                s_peak = float(np.max(s_rms))
                if s_peak > 0.0:
                    pk_rel = int(np.argmax(s_rms))
                    ctc_rel = max(0, int(round((s_ctc_end - s_start) / frame_sec)))
                    start_chk = max(pk_rel + 1, min(len(s_rms) - 1, ctc_rel))
                    decay_thr = 0.22 * s_peak
                    for rel_i in range(start_chk, len(s_rms)):
                        look_hi = min(len(s_rms), rel_i + 4)
                        if float(np.max(s_rms[rel_i:look_hi])) < decay_thr:
                            clamped_e = float(rf0 + rel_i) * frame_sec
                            s_end = max(s_start + 0.050, min(s_limit, max(s_ctc_end, clamped_e)))
                            break

        flat_syls[m][3] = max(s_start + 0.045, min(s_limit, s_end))

    # Group aligned syllables back into TimedWords
    syls_by_w: Dict[int, List[Tuple[str, float, float]]] = {}
    for w_idx_obj, s_txt_obj, s_s_obj, s_e_obj in flat_syls:
        syls_by_w.setdefault(int(w_idx_obj), []).append(  # type: ignore
            (str(s_txt_obj), float(s_s_obj), float(s_e_obj))  # type: ignore
        )

    aligned_words: List[TimedWord] = []
    for w_idx, (w_text, _) in enumerate(word_syl_entries):
        w_syls = syls_by_w.get(w_idx, [])
        if not w_syls:
            continue
        aligned_words.append(
            TimedWord(
                text=w_text,
                start_sec=w_syls[0][1],
                end_sec=w_syls[-1][2],
                phrase_id=phrase_id,
                syllable_spans=w_syls,
            )
        )

    return aligned_words if aligned_words else None


def parse_and_align_lyrics_file(
    lyrics_path: str,
    y_formant: np.ndarray,
    phrase_spans: List[Tuple[float, float]],
    formatter: LyricFormatter,
    sr: int = SR,
    hop_length: int = HOP_LENGTH,
    y_vox: Optional[np.ndarray] = None,
    stem_dir: Optional[str] = None,
) -> Optional[ParsedLyricBundle]:
    """
    Loads a synced .lrc or plain .txt lyric file and aligns every word and syllable using
    `torchaudio.pipelines.MMS_FA` CTC forced alignment (with automatic fallback to the
    Acoustic Sub-Island & Vowel-Peak Dynamic Aligner).
    Also extracts [Section] headers and (parenthetical backing vocals) for HARM2!
    """
    if not lyrics_path or not os.path.exists(lyrics_path):
        return None

    with open(lyrics_path, "r", encoding="utf-8", errors="ignore") as f:
        raw_lines = [ln.strip() for ln in f.readlines()]

    non_empty = [ln for ln in raw_lines if ln and not ln.startswith("#")]
    if not non_empty:
        return ParsedLyricBundle([], [], [], is_explicit_instrumental=True)

    # Check if file explicitly marks the track as [Instrumental]
    if len(non_empty) == 1 and re.fullmatch(r"\[?\s*instrumental\s*\]?", non_empty[0], re.I):
        return ParsedLyricBundle([], [], [], is_explicit_instrumental=True)

    lrc_multi_regex = re.compile(r"^((?:\[\d+:\d+(?:\.\d+)?\])+)(.*)$")
    lrc_tag_regex = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\]")
    offset_regex = re.compile(r"^\[offset:\s*([+-]?\d+)\s*\]$", re.I)
    section_regex = re.compile(
        r"^\[(verse|chorus|bridge|intro|outro|pre-chorus|hook|solo|guitar solo|instrumental)[^\]]*\]$",
        re.I,
    )
    paren_regex = re.compile(r"\(([^)]+)\)")

    lrc_lines: List[Tuple[float, Optional[float], str, str]] = []   # (start_sec, explicit_end_sec, lead_text, backing_text)
    plain_lines: List[Tuple[str, str, Optional[str]]] = []  # (lead_text, backing_text, pending_section)
    section_markers: List[Tuple[float, str]] = []
    pending_sec_tag: Optional[str] = None
    lead_in_pad_sec = _read_lead_in_pad_sec(stem_dir=stem_dir, lyrics_path=lyrics_path)
    lrc_offset_sec = 0.0

    for ln in non_empty:
        off_m = offset_regex.match(ln)
        if off_m:
            lrc_offset_sec = float(int(off_m.group(1))) / 1000.0
            continue

        # 1. Check for [Verse 1], [Chorus], etc.
        sec_m = section_regex.match(ln)
        if sec_m:
            raw_sec = re.sub(r"[^a-z0-9_]+", "_", ln.strip("[]").lower()).strip("_")
            pending_sec_tag = f"[prc_{raw_sec}]"
            continue

        # 2. Check for single or multi-timestamped LRC line: [mm:ss.xx] or [mm:ss.xx][mm:ss.xx]
        lrc_m = lrc_multi_regex.match(ln)
        if lrc_m:
            ts_pairs = lrc_tag_regex.findall(lrc_m.group(1))
            body = lrc_m.group(2).strip()
            t_secs = [
                max(0.0, int(mm_s) * 60.0 + float(ss_s) - lrc_offset_sec) + lead_in_pad_sec
                for mm_s, ss_s in ts_pairs
            ]
            if not body:
                if len(t_secs) == 1 and lrc_lines and lrc_lines[-1][1] is None and t_secs[0] > lrc_lines[-1][0]:
                    prev_s, _, prev_lead, prev_back = lrc_lines[-1]
                    lrc_lines[-1] = (prev_s, t_secs[0], prev_lead, prev_back)
                continue
            if section_regex.match(body):
                raw_sec = re.sub(r"[^a-z0-9_]+", "_", body.strip("[]").lower()).strip("_")
                for t_sec in t_secs:
                    section_markers.append((t_sec, f"[prc_{raw_sec}]"))
                continue

            back_matches = paren_regex.findall(body)
            back_txt = " ".join(back_matches).strip()
            lead_txt = paren_regex.sub("", body).strip()
            if pending_sec_tag and t_secs:
                section_markers.append((min(t_secs), pending_sec_tag))
                pending_sec_tag = None
            if lead_txt or back_txt:
                for t_sec in t_secs:
                    lrc_lines.append((t_sec, None, lead_txt, back_txt))
            continue

        # 3. Plain text lyric line (no timestamp)
        if ln.startswith("[") and ln.endswith("]"):
            continue
        back_matches = paren_regex.findall(ln)
        back_txt = " ".join(back_matches).strip()
        lead_txt = paren_regex.sub("", ln).strip()
        if lead_txt or back_txt:
            plain_lines.append((lead_txt, back_txt, pending_sec_tag))
            pending_sec_tag = None

    if lrc_lines:
        lrc_lines.sort(key=lambda x: x[0])
    if section_markers:
        section_markers.sort(key=lambda x: x[0])

    # Pre-compute formant onset strength, RMS envelopes, and 16 kHz MMS_FA CTC emissions
    onset_env = librosa.onset.onset_strength(y=y_formant, sr=sr, hop_length=hop_length)
    rms_full = librosa.feature.rms(y=y_formant, frame_length=1024, hop_length=hop_length)[0]
    frame_sec = hop_length / float(sr)
    ctc_emissions, char_dict = _get_or_compute_ctc_emissions(
        y_vox if y_vox is not None else y_formant, sr=sr, stem_dir=stem_dir
    )

    lead_words: List[TimedWord] = []
    backing_words: List[TimedWord] = []

    # PATH A: Timestamped .LRC Alignment
    if lrc_lines:
        cur_pid = 0
        for idx_ln, (t_start_raw, explicit_end, lead_txt, back_txt) in enumerate(lrc_lines):
            t_start = max(FIRST_VOCAL_MIN_SEC, t_start_raw)
            if explicit_end is not None and explicit_end > t_start:
                next_t = explicit_end
            elif idx_ln + 1 < len(lrc_lines):
                next_raw_t = max(t_start + 0.35, lrc_lines[idx_ln + 1][0])
                next_t = next_raw_t
                if len(rms_full) > 0:
                    v_lo = max(0, int(round(max(t_start + 0.35, next_raw_t - 0.20) / frame_sec)))
                    v_hi = min(len(rms_full), max(v_lo + 1, int(round((next_raw_t + 1.10) / frame_sec))))
                    f_raw = min(len(rms_full) - 1, max(0, int(round(next_raw_t / frame_sec))))
                    if v_hi > v_lo:
                        v_idx = v_lo + int(np.argmin(rms_full[v_lo:v_hi]))
                        if float(rms_full[v_idx]) < 0.65 * float(rms_full[f_raw]):
                            next_t = max(next_raw_t, float(v_idx) * frame_sec)
            else:
                total_vox_sec = float(len(rms_full)) * frame_sec if len(rms_full) > 0 else (t_start + 12.0)
                next_t = max(t_start + 4.0, min(total_vox_sec, t_start + 16.0))

            line_words = [w for w in (lead_txt or back_txt).split() if w.strip()]
            n_syls = sum(
                max(1, len(formatter.clean_and_syllabify_word(w, is_phrase_start=False)))
                for w in line_words
            )
            is_last_lrc_line = idx_ln + 1 >= len(lrc_lines)
            if ctc_emissions is not None:
                base_cap = 14.5 if is_last_lrc_line else 9.8
                syl_mult = 1.20 if is_last_lrc_line else 0.70
                dyn_cap = max(base_cap, syl_mult * float(max(1, n_syls)))
            else:
                base_cap = 11.5 if is_last_lrc_line else 5.2
                syl_mult = 0.85 if is_last_lrc_line else 0.42
                dyn_cap = max(base_cap, syl_mult * float(max(1, n_syls)))
            max_line_end = min(t_start + dyn_cap, max(t_start + 0.35, next_t - 0.08))

            # Split long, syllable-dense LRC lines (>= 14 syllables and >= 4.5s) at deepest mid-line RMS valley
            l_words = [w for w in lead_txt.split() if w.strip()]
            if n_syls >= 14 and (max_line_end - t_start) >= 4.5 and len(l_words) >= 4:
                f_lo = max(0, int(round((t_start + 0.30 * (max_line_end - t_start)) / frame_sec)))
                f_hi = min(len(rms_full), max(f_lo + 2, int(round((t_start + 0.70 * (max_line_end - t_start)) / frame_sec))))
                if f_hi > f_lo:
                    valley_f = f_lo + int(np.argmin(rms_full[f_lo:f_hi]))
                    split_sec = float(valley_f * frame_sec)
                else:
                    split_sec = 0.5 * (t_start + max_line_end)

                w_syls = [
                    max(1, len(formatter.clean_and_syllabify_word(w, is_phrase_start=False)))
                    for w in l_words
                ]
                cum_s = np.cumsum(w_syls)
                half_target = 0.5 * float(cum_s[-1])
                split_w_idx = max(1, min(len(l_words) - 1, int(np.searchsorted(cum_s, half_target)) + 1))
                lead_part1 = " ".join(l_words[:split_w_idx])
                lead_part2 = " ".join(l_words[split_w_idx:])

                lead_words.extend(
                    _align_line_words_to_acoustic_window(
                        lead_part1,
                        t_start,
                        max(t_start + 0.25, split_sec - 0.04),
                        cur_pid,
                        onset_env,
                        frame_sec,
                        formatter,
                        rms_env=rms_full,
                        ctc_emissions=ctc_emissions,
                        char_dict=char_dict,
                    )
                )
                lead_words.extend(
                    _align_line_words_to_acoustic_window(
                        lead_part2,
                        min(max_line_end - 0.20, split_sec + 0.04),
                        max_line_end,
                        cur_pid + 1,
                        onset_env,
                        frame_sec,
                        formatter,
                        rms_env=rms_full,
                        ctc_emissions=ctc_emissions,
                        char_dict=char_dict,
                    )
                )
                if back_txt:
                    backing_words.extend(
                        _align_line_words_to_acoustic_window(
                            back_txt,
                            t_start,
                            max_line_end,
                            cur_pid,
                            onset_env,
                            frame_sec,
                            formatter,
                            rms_env=rms_full,
                            ctc_emissions=ctc_emissions,
                            char_dict=char_dict,
                        )
                    )
                cur_pid += 2
                continue

            if lead_txt:
                lead_words.extend(
                    _align_line_words_to_acoustic_window(
                        lead_txt,
                        t_start,
                        max_line_end,
                        cur_pid,
                        onset_env,
                        frame_sec,
                        formatter,
                        rms_env=rms_full,
                        ctc_emissions=ctc_emissions,
                        char_dict=char_dict,
                    )
                )
            if back_txt:
                backing_words.extend(
                    _align_line_words_to_acoustic_window(
                        back_txt,
                        t_start,
                        max_line_end,
                        cur_pid,
                        onset_env,
                        frame_sec,
                        formatter,
                        rms_env=rms_full,
                        ctc_emissions=ctc_emissions,
                        char_dict=char_dict,
                    )
                )
            cur_pid += 1
        return ParsedLyricBundle(
            lead_words, backing_words, section_markers, False, source_tier="Tier 1 (.lrc)"
        )

    # PATH B: Plain .TXT Forced Alignment onto Acoustic Vocal Phrase Islands
    if plain_lines and phrase_spans:
        finer_spans = detect_active_vocal_phrases(
            y_formant, sr=sr, hop_length=hop_length, min_rest_sec=0.22, max_phrase_sec=3.60
        )
        use_spans = finer_spans if finer_spans else phrase_spans
        mapped_spans = _map_plain_lines_to_phrase_spans(plain_lines, use_spans, formatter)
        for pid, ((lead_txt, back_txt, sec_tag), (p_start, p_end)) in enumerate(mapped_spans):
            if sec_tag:
                section_markers.append((p_start, sec_tag))
            if lead_txt:
                lead_words.extend(
                    _align_line_words_to_acoustic_window(
                        lead_txt,
                        p_start,
                        p_end,
                        pid,
                        onset_env,
                        frame_sec,
                        formatter,
                        rms_env=rms_full,
                        ctc_emissions=ctc_emissions,
                        char_dict=char_dict,
                    )
                )
            if back_txt:
                backing_words.extend(
                    _align_line_words_to_acoustic_window(
                        back_txt,
                        p_start,
                        p_end,
                        pid,
                        onset_env,
                        frame_sec,
                        formatter,
                        rms_env=rms_full,
                        ctc_emissions=ctc_emissions,
                        char_dict=char_dict,
                    )
                )
        return ParsedLyricBundle(
            lead_words, backing_words, section_markers, False, source_tier="Tier 2 (.txt)"
        )

    return None


def _detect_sub_island_vowel_peaks(
    isl_onset: np.ndarray,
    isl_rms: np.ndarray,
    wait_frames: int = 6,
) -> Tuple[List[int], List[float]]:
    """
    Detects prominent vowel-nucleus attack peaks inside a voiced sub-island
    with a minimum separation of `wait_frames` (~70 ms at 11.6 ms/frame).
    Returns (peak_rel_frames, normalized_prominences).
    """
    L = min(len(isl_onset), len(isl_rms))
    if L <= 0:
        return [0], [1.0]
    if L < 3:
        return [0], [1.0]

    max_on = float(np.max(isl_onset[:L])) if float(np.max(isl_onset[:L])) > 0 else 1.0
    norm_on = isl_onset[:L] / max_on

    rms_slice = isl_rms[:L]
    rms_flux = np.maximum(0.0, np.diff(rms_slice, prepend=rms_slice[0]))
    max_fl = float(np.max(rms_flux)) if float(np.max(rms_flux)) > 0 else 1.0
    norm_fl = rms_flux / max_fl

    max_rm = float(np.max(rms_slice)) if float(np.max(rms_slice)) > 0 else 1.0
    norm_rm = rms_slice / max_rm

    attack_curve = 0.50 * norm_on + 0.35 * norm_fl + 0.15 * norm_rm
    c_max = float(np.max(attack_curve))
    if c_max <= 0.0:
        return [0], [1.0]
    attack_curve = attack_curve / c_max

    # Candidate local maxima (including near-start attack frame)
    raw_peaks: List[Tuple[int, float]] = []
    first_win = min(L, max(2, wait_frames // 2 + 1))
    first_pk = int(np.argmax(attack_curve[:first_win]))
    raw_peaks.append((first_pk, max(0.35, float(attack_curve[first_pk]))))

    for i in range(1, L - 1):
        val = float(attack_curve[i])
        if val >= 0.14 and val >= float(attack_curve[i - 1]) and val >= float(attack_curve[i + 1]):
            if val > float(attack_curve[i - 1]) or val > float(attack_curve[i + 1]):
                raw_peaks.append((i, val))

    # Greedy non-maximum suppression with wait_frames spacing, keeping strongest peaks
    raw_peaks.sort(key=lambda x: x[1], reverse=True)
    selected: List[Tuple[int, float]] = []
    for pk_f, pk_val in raw_peaks:
        if all(abs(pk_f - s_f) >= wait_frames for s_f, _ in selected):
            selected.append((pk_f, pk_val))

    if not selected:
        return [0], [1.0]

    selected.sort(key=lambda x: x[0])
    # Ensure the first peak anchors near the start of the sub-island
    if selected[0][0] >= wait_frames:
        selected.insert(0, (0, max(0.30, float(attack_curve[0]))))

    return [p[0] for p in selected], [p[1] for p in selected]


def _align_line_words_to_acoustic_window(
    line_text: str,
    win_start_sec: float,
    win_end_sec: float,
    phrase_id: int,
    onset_env: np.ndarray,
    frame_sec: float,
    formatter: LyricFormatter,
    rms_env: Optional[np.ndarray] = None,
    f0_hz: Optional[np.ndarray] = None,
    ctc_emissions: Optional[np.ndarray] = None,
    char_dict: Optional[Dict[str, int]] = None,
) -> List[TimedWord]:
    """
    Hybrid MMS_FA CTC Forced Aligner + Acoustic Sub-Island & Vowel-Peak Dynamic Aligner:
    0. When `ctc_emissions` and `char_dict` are available, aligns every word and internal
       syllable to its exact phoneme/character spans via `torchaudio.functional.forced_align`
       and clamps trailing decay where `rms_env < 0.22 * syllable_peak_rms`.
    1. Otherwise, segments [win_start_sec, win_end_sec] into active voiced sub-islands where
       rms_env stays above max(0.0025, 0.22 * p85_line_rms), splitting at any
       mid-line pause/valley lasting >= 7 frames (~80 ms) so words never bridge
       across a mid-sentence vocal pause.
    2. Allocates the line's words across the detected sub-islands proportionally
       to each sub-island's acoustic duration, energy, and vowel-onset peak count.
    3. Within each sub-island, aligns the assigned words onto prominent vowel-onset
       peaks (wait=6 frames / ~70 ms) via Monotonic Dynamic Programming and clamps
       each word's end_sec to the frame where rms_env drops below 0.25 * peak_rms.
    """
    if ctc_emissions is not None and char_dict is not None:
        ctc_words = _align_line_words_with_ctc(
            line_text=line_text,
            win_start_sec=win_start_sec,
            win_end_sec=win_end_sec,
            phrase_id=phrase_id,
            ctc_emissions=ctc_emissions,
            char_dict=char_dict,
            rms_env=rms_env,
            frame_sec=frame_sec,
            formatter=formatter,
        )
        if ctc_words:
            return ctc_words
    words = [w for w in line_text.split() if w.strip()]
    if not words:
        return []

    max_len = min(len(onset_env), len(rms_env)) if rms_env is not None else len(onset_env)
    if max_len <= 0:
        return []

    f0 = max(0, min(max_len - 1, int(round(win_start_sec / frame_sec))))
    f1 = min(max_len, max(f0 + 2, int(round(win_end_sec / frame_sec))))
    sub_env = onset_env[f0:f1]
    sub_rms = rms_env[f0:f1] if rms_env is not None else sub_env

    syl_counts = [
        max(1, len(formatter.clean_and_syllabify_word(w, is_phrase_start=False)))
        for w in words
    ]

    # --- 1. Mid-Line Pause / Sub-Island Segmentation ---
    pos_rms = sub_rms[sub_rms > 0]
    p85_line_rms = float(np.percentile(pos_rms, 85)) if len(pos_rms) > 0 else 0.0
    if rms_env is not None:
        isl_thr = max(0.0025, 0.22 * p85_line_rms)
    else:
        isl_thr = 0.15 * float(np.max(sub_env)) if len(sub_env) > 0 and float(np.max(sub_env)) > 0 else 0.0

    active_mask = (sub_rms >= isl_thr).astype(bool) if len(sub_rms) > 0 else np.zeros(0, dtype=bool)
    if f0_hz is not None and len(f0_hz) >= f1 and len(active_mask) > 0:
        sub_f0 = f0_hz[f0:f1]
        unvoiced = np.isnan(sub_f0) | (sub_f0 <= 0.0)
        # Mark unvoiced frames with low energy as inactive
        active_mask = active_mask & (~(unvoiced & (sub_rms < 0.35 * p85_line_rms)))

    # Bridge consonant micro-dips shorter than 7 frames (~80 ms); split on pauses >= 7 frames
    min_pause_frames = 7
    n_sub = len(active_mask)
    if n_sub > 0 and np.any(active_mask):
        idx_true = np.where(active_mask)[0]
        first_act, last_act = int(idx_true[0]), int(idx_true[-1])
        run_start = None
        for r_i in range(first_act, last_act + 1):
            if not active_mask[r_i]:
                if run_start is None:
                    run_start = r_i
            else:
                if run_start is not None:
                    if (r_i - run_start) < min_pause_frames:
                        active_mask[run_start:r_i] = True
                    run_start = None

        sub_islands: List[Tuple[int, int]] = []
        in_isl = False
        isl_s = 0
        for r_i in range(n_sub):
            if active_mask[r_i] and not in_isl:
                in_isl = True
                isl_s = r_i
            elif not active_mask[r_i] and in_isl:
                in_isl = False
                if (r_i - isl_s) >= 2:
                    sub_islands.append((f0 + isl_s, min(f1, f0 + r_i)))
        if in_isl and (n_sub - isl_s) >= 1:
            sub_islands.append((f0 + isl_s, min(f1, f0 + n_sub)))
    else:
        sub_islands = []

    if not sub_islands:
        sub_islands = [(f0, f1)]

    # If more sub-islands than words, drop tiny low-energy noise blips or merge closest islands
    while len(sub_islands) > len(words):
        if len(sub_islands) >= 2:
            # Find adjacent pair with smallest pause gap
            best_pair = min(
                range(len(sub_islands) - 1),
                key=lambda i: sub_islands[i + 1][0] - sub_islands[i][1],
            )
            merged = (sub_islands[best_pair][0], sub_islands[best_pair + 1][1])
            sub_islands = sub_islands[:best_pair] + [merged] + sub_islands[best_pair + 2 :]
        else:
            break

    # --- 2. Allocate Words Across Sub-Islands ---
    n_isl = len(sub_islands)
    n_words = len(words)
    if n_isl == 1:
        island_word_slices = [(0, n_words)]
    else:
        isl_scores = []
        for is_f0, is_f1 in sub_islands:
            loc_on = onset_env[is_f0:is_f1]
            loc_rm = rms_env[is_f0:is_f1] if rms_env is not None else loc_on
            pks, _ = _detect_sub_island_vowel_peaks(loc_on, loc_rm, wait_frames=6)
            dur_f = float(max(1, is_f1 - is_f0))
            eng_v = float(np.sum(loc_rm)) / (p85_line_rms + 1e-6)
            pk_cnt = float(max(1, len(pks)))
            isl_scores.append((dur_f, eng_v, pk_cnt))

        tot_dur = sum(s[0] for s in isl_scores) + 1e-8
        tot_eng = sum(s[1] for s in isl_scores) + 1e-8
        tot_pks = sum(s[2] for s in isl_scores) + 1e-8
        isl_weights = np.array(
            [0.40 * (s[0] / tot_dur) + 0.35 * (s[1] / tot_eng) + 0.25 * (s[2] / tot_pks) for s in isl_scores],
            dtype=np.float64,
        )
        isl_weights /= np.sum(isl_weights)
        cum_isl = np.cumsum(isl_weights)

        w_weights_all = np.array(syl_counts, dtype=np.float64)
        w_weights_all /= np.sum(w_weights_all)
        cum_w_all = np.cumsum(w_weights_all)

        # Pick strictly increasing word split boundaries b_1 < b_2 < ... < b_{n_isl-1} in 1..n_words-1
        split_indices = [0]
        prev_b = 0
        for m in range(n_isl - 1):
            rem_islands = (n_isl - 1) - m
            lo_b = prev_b + 1
            hi_b = n_words - rem_islands
            target_cum = float(cum_isl[m])
            best_b = min(
                range(lo_b, hi_b + 1),
                key=lambda b: abs(float(cum_w_all[b - 1]) - target_cum),
            )
            split_indices.append(best_b)
            prev_b = best_b
        split_indices.append(n_words)
        island_word_slices = [(split_indices[m], split_indices[m + 1]) for m in range(n_isl)]

    # --- 3. Monotonic DP Word-to-Vowel-Peak Alignment Within Each Sub-Island ---
    aligned: List[TimedWord] = []
    for (is_f0, is_f1), (w_idx0, w_idx1) in zip(sub_islands, island_word_slices):
        isl_words = words[w_idx0:w_idx1]
        isl_syls = syl_counts[w_idx0:w_idx1]
        K = len(isl_words)
        if K == 0:
            continue

        isl_start_sec = max(win_start_sec, float(is_f0) * frame_sec)
        isl_end_sec = min(win_end_sec, float(is_f1 + 1) * frame_sec)
        if isl_end_sec <= isl_start_sec + 0.05 * K:
            isl_end_sec = min(win_end_sec, isl_start_sec + max(0.08 * K, float(max(2, is_f1 - is_f0)) * frame_sec))

        loc_on = onset_env[is_f0:is_f1]
        loc_rm = rms_env[is_f0:is_f1] if rms_env is not None else loc_on
        L_isl = len(loc_rm)

        w_w = np.array(isl_syls, dtype=np.float64)
        w_w /= np.sum(w_w)
        cum_w = np.concatenate([[0.0], np.cumsum(w_w)])

        pk_frames, pk_proms = _detect_sub_island_vowel_peaks(loc_on, loc_rm, wait_frames=6)

        if K == 1:
            first_offset_f = pk_frames[0] if (pk_frames and pk_frames[0] <= 3) else 0
            w_starts = [isl_start_sec + float(first_offset_f) * frame_sec]
        elif L_isl < 4:
            isl_dur = max(0.06 * K, isl_end_sec - isl_start_sec)
            w_starts = [isl_start_sec + float(cum_w[k]) * isl_dur for k in range(K)]
        else:
            # Combine detected vowel-onset peaks with a fine fallback grid so DP always has >= K states
            cand_map: Dict[int, float] = {}
            for pf, pp in zip(pk_frames, pk_proms):
                if 0 <= pf < L_isl:
                    cand_map[int(pf)] = float(pp)
            step_grid = 1 if L_isl < 3 * K else 2
            for gf in range(0, L_isl, step_grid):
                if gf not in cand_map:
                    cand_map[gf] = 0.0

            cand_frames = sorted(cand_map.keys())
            cand_proms = [cand_map[cf] for cf in cand_frames]
            C = len(cand_frames)

            if C < K:
                isl_dur = max(0.06 * K, isl_end_sec - isl_start_sec)
                w_starts = [isl_start_sec + float(cum_w[k]) * isl_dur for k in range(K)]
            else:
                span_f = float(max(1, L_isl - 1))
                exp_f = [float(cum_w[k]) * span_f for k in range(K)]
                min_df = max(1, min(int(round(0.055 / frame_sec)), max(1, (L_isl - 1) // max(1, K))))

                INF = 1e12
                dp = np.full((K, C), INF, dtype=np.float64)
                back = np.zeros((K, C), dtype=np.int32)

                # Base case k = 0: anchor near the start of the sub-island
                for c_i in range(C - (K - 1)):
                    cf = float(cand_frames[c_i])
                    dp[0, c_i] = 1.8 * (cf / max(4.0, span_f)) ** 2 - 0.45 * cand_proms[c_i]

                # Transitions k = 1 .. K - 1
                for k in range(1, K):
                    exp_step = max(2.5, (float(cum_w[k]) - float(cum_w[k - 1])) * span_f)
                    rem_k = (K - 1) - k
                    for c_i in range(k, C - rem_k):
                        cf = float(cand_frames[c_i])
                        unary = 0.65 * ((cf - exp_f[k]) / max(5.0, span_f)) ** 2 - 0.50 * cand_proms[c_i]
                        best_prev_cost = INF
                        best_prev_idx = k - 1
                        for p_i in range(k - 1, c_i):
                            df = cand_frames[c_i] - cand_frames[p_i]
                            if df < min_df and c_i - p_i > 1:
                                continue
                            step_pen = 0.75 * ((float(df) - exp_step) / max(5.0, span_f)) ** 2
                            if df < min_df:
                                step_pen += 2.0
                            cand_cost = dp[k - 1, p_i] + step_pen
                            if cand_cost < best_prev_cost:
                                best_prev_cost = cand_cost
                                best_prev_idx = p_i
                        dp[k, c_i] = best_prev_cost + unary
                        back[k, c_i] = best_prev_idx

                best_last_c = int(np.argmin(dp[K - 1, :]))
                chosen_c = [0] * K
                chosen_c[K - 1] = best_last_c
                for k in range(K - 1, 0, -1):
                    chosen_c[k - 1] = int(back[k, chosen_c[k]])

                w_starts = [isl_start_sec + float(cand_frames[c_idx]) * frame_sec for c_idx in chosen_c]

        # Enforce strictly increasing word starts and clamp each word's end_sec via RMS decay
        for k, w_txt in enumerate(isl_words):
            raw_s = w_starts[k]
            if aligned and raw_s < aligned[-1].end_sec + 0.012:
                raw_s = max(raw_s, aligned[-1].start_sec + 0.055)
                aligned[-1].end_sec = max(aligned[-1].start_sec + 0.045, raw_s - 0.012)

            if k + 1 < K:
                w_limit = max(raw_s + 0.055, w_starts[k + 1] - 0.015)
            else:
                w_limit = max(raw_s + 0.065, isl_end_sec)

            raw_e = w_limit
            # Clamp word tail where rms_env drops below 0.25 * syllable_peak_rms
            if rms_env is not None:
                wf0 = max(0, int(round(raw_s / frame_sec)))
                wf1 = min(len(rms_env), max(wf0 + 1, int(round(w_limit / frame_sec))))
                if (wf1 - wf0) >= 4:
                    w_rms_slice = rms_env[wf0:wf1]
                    w_peak = float(np.max(w_rms_slice))
                    if w_peak > 0.0:
                        pk_rel = int(np.argmax(w_rms_slice))
                        decay_thr = 0.25 * w_peak
                        for rel_i in range(pk_rel + 1, len(w_rms_slice)):
                            # Confirm energy stays below 0.25 * w_peak for at least 3 frames (or to end of word)
                            look_end = min(len(w_rms_slice), rel_i + 3)
                            if float(np.max(w_rms_slice[rel_i:look_end])) < decay_thr:
                                clamped_e = float(wf0 + rel_i) * frame_sec
                                raw_e = max(raw_s + 0.06, min(w_limit, clamped_e))
                                break

            aligned.append(TimedWord(text=w_txt, start_sec=raw_s, end_sec=raw_e, phrase_id=phrase_id))

    return aligned


def _map_plain_lines_to_phrase_spans(
    plain_lines: List[Tuple[str, str, Optional[str]]],
    phrase_spans: List[Tuple[float, float]],
    formatter: LyricFormatter,
) -> List[Tuple[Tuple[str, str, Optional[str]], Tuple[float, float]]]:
    """
    Maps N plain-text lyric lines onto M detected acoustic vocal phrase islands
    proportionally to line syllable counts.
    """
    working_spans = list(phrase_spans)
    n_lines = len(plain_lines)
    if not working_spans or n_lines == 0:
        return []

    line_syls = [
        max(
            1,
            sum(
                max(1, len(formatter.clean_and_syllabify_word(w, is_phrase_start=False)))
                for w in (lt or bt).split()
            ),
        )
        for (lt, bt, _) in plain_lines
    ]

    # If there are more acoustic islands than lyric lines, merge the closest adjacent islands
    while len(working_spans) > n_lines and len(working_spans) >= 2:
        gaps = [
            working_spans[i + 1][0] - working_spans[i][1]
            for i in range(len(working_spans) - 1)
        ]
        min_i = int(np.argmin(gaps))
        merged = (working_spans[min_i][0], working_spans[min_i + 1][1])
        working_spans = working_spans[:min_i] + [merged] + working_spans[min_i + 2 :]

    # If there are more lyric lines than acoustic islands, distribute lines across islands by duration
    # and split each multi-line island proportionally by the syllable counts of its assigned lines
    if len(working_spans) < n_lines:
        span_durs = np.array([max(0.10, sp[1] - sp[0]) for sp in working_spans], dtype=np.float64)
        total_span_dur = float(np.sum(span_durs))
        counts = np.ones(len(working_spans), dtype=int)
        rem = n_lines - len(working_spans)
        if rem > 0 and total_span_dur > 0:
            raw_extra = (span_durs / total_span_dur) * float(rem)
            extra_int = np.floor(raw_extra).astype(int)
            counts += extra_int
            still_rem = rem - int(np.sum(extra_int))
            if still_rem > 0:
                frac_order = np.argsort(-(raw_extra - extra_int))
                for idx_f in frac_order[:still_rem]:
                    counts[int(idx_f)] += 1

        expanded_spans: List[Tuple[float, float]] = []
        line_cursor = 0
        for sp_idx, (s0, s1) in enumerate(working_spans):
            k = int(counts[sp_idx])
            if k <= 1:
                expanded_spans.append((s0, s1))
                line_cursor += 1
                continue
            sub_weights = np.array(
                line_syls[line_cursor : min(n_lines, line_cursor + k)], dtype=np.float64
            )
            if len(sub_weights) < k:
                sub_weights = np.ones(k, dtype=np.float64)
            sub_weights /= max(1e-6, float(np.sum(sub_weights)))
            cum_w = np.concatenate([[0.0], np.cumsum(sub_weights)])
            dur_sp = max(0.08 * k, s1 - s0)
            for j in range(k):
                sub_s = s0 + float(cum_w[j]) * dur_sp + (0.015 if j > 0 else 0.0)
                sub_e = s0 + float(cum_w[j + 1]) * dur_sp - (0.015 if j < k - 1 else 0.0)
                expanded_spans.append((sub_s, max(sub_s + 0.06, sub_e)))
            line_cursor += k
        working_spans = expanded_spans[:n_lines]

    return list(zip(plain_lines, working_spans))


def _transcribe_words_with_whisper(
    vocal_wav_path: str,
    phrase_spans: List[Tuple[float, float]],
) -> Optional[List[TimedWord]]:
    """
    Runs offline faster_whisper or openai-whisper if installed, strictly gated to
    verified `phrase_spans` and filtered through WHISPER_HALLUCINATION_PATTERNS.
    """
    if not phrase_spans:
        return None

    raw_words: List[ Tuple[str, float, float] ] = []
    try:
        from faster_whisper import WhisperModel
        model = WhisperModel("base.en", device="auto", compute_type="int8")
        segments, _ = model.transcribe(
            vocal_wav_path,
            word_timestamps=True,
            condition_on_previous_text=False,
            no_speech_threshold=0.60,
            vad_filter=True,
        )
        for seg in segments:
            seg_text_low = (seg.text or "").strip().lower()
            if any(pat in seg_text_low for pat in WHISPER_HALLUCINATION_PATTERNS):
                continue
            if seg.words:
                for w in seg.words:
                    wt = w.word.strip()
                    if wt:
                        raw_words.append((wt, float(w.start), float(w.end)))
    except ImportError:
        try:
            import whisper
            model = whisper.load_model("base.en")
            res = model.transcribe(
                vocal_wav_path,
                word_timestamps=True,
                condition_on_previous_text=False,
                no_speech_threshold=0.60,
            )
            for seg in res.get("segments", []):
                seg_text_low = (seg.get("text") or "").strip().lower()
                if any(pat in seg_text_low for pat in WHISPER_HALLUCINATION_PATTERNS):
                    continue
                for w in seg.get("words", []):
                    wt = w.get("word", "").strip()
                    if wt:
                        raw_words.append((wt, float(w["start"]), float(w["end"])))
        except Exception:
            return None
    except Exception:
        return None

    if not raw_words:
        return None

    # Keep only words that overlap a verified acoustic vocal phrase
    gated_words: List[TimedWord] = []
    for wt, ws, we in raw_words:
        w_mid = 0.5 * (ws + we)
        matched_pid = None
        for pid, (ps, pe) in enumerate(phrase_spans):
            if (ps - 0.18) <= w_mid <= (pe + 0.18):
                matched_pid = pid
                ws_clamped = max(ps, ws)
                we_clamped = min(pe, max(ws_clamped + 0.08, we))
                gated_words.append(TimedWord(wt, ws_clamped, we_clamped, phrase_id=pid))
                break
    return gated_words if gated_words else None


def _extract_acoustic_vowel_words(
    y_formant: np.ndarray,
    phrase_spans: List[Tuple[float, float]],
    sr: int = SR,
    hop_length: int = HOP_LENGTH,
) -> List[TimedWord]:
    """
    100% Offline Acoustic Vowel-Nucleus Syllabifier fallback when no .lrc or Whisper
    model is present. Segments each active vocal phrase into syllable/word nuclei using
    bandpass onset envelopes and assigns clean RBN-playable solfege/vocable syllables.
    """
    onset_env = librosa.onset.onset_strength(y=y_formant, sr=sr, hop_length=hop_length)
    rms = librosa.feature.rms(y=y_formant, frame_length=1024, hop_length=hop_length)[0]
    frame_sec = hop_length / float(sr)

    vocable_cycle = ["La", "la", "da", "da", "oh", "yeah", "na", "na"]
    timed_words: List[TimedWord] = []

    for pid, (p_start, p_end) in enumerate(phrase_spans):
        f0 = max(0, int(round(p_start / frame_sec)))
        f1 = min(len(onset_env), max(f0 + 2, int(round(p_end / frame_sec))))
        sub_env = onset_env[f0:f1]
        sub_rms = rms[f0:f1]

        peaks = librosa.util.peak_pick(
            sub_env,
            pre_max=3,
            post_max=3,
            pre_avg=4,
            post_avg=4,
            delta=float(np.std(sub_env) * 0.50 + 0.08),
            wait=12,  # >= 140 ms minimum inter-syllable spacing
        )
        onset_frames = sorted(set([0] + [int(p) for p in peaks if p >= 10]))

        for idx, rel_f in enumerate(onset_frames):
            abs_f_start = f0 + rel_f
            next_abs_f = (f0 + onset_frames[idx + 1]) if (idx + 1 < len(onset_frames)) else f1

            # Trim trailing silence inside the syllable slot
            slot_rms = rms[abs_f_start:next_abs_f]
            if len(slot_rms) == 0:
                continue
            slot_peak = float(np.max(slot_rms))
            if slot_peak < 0.0025:
                continue

            active_rel = np.where(slot_rms >= 0.25 * slot_peak)[0]
            end_f = (
                abs_f_start + int(active_rel[-1]) + 1
                if len(active_rel) > 0
                else next_abs_f
            )
            ws = abs_f_start * frame_sec
            we = min(next_abs_f * frame_sec - 0.012, max(ws + 0.08, end_f * frame_sec))

            tok = vocable_cycle[(pid + idx) % len(vocable_cycle)]
            if idx == 0:
                tok = tok.capitalize()
            timed_words.append(TimedWord(text=tok, start_sec=ws, end_sec=we, phrase_id=pid))

    return timed_words


# ==========================================
# 5. QUANTIZATION, PHRASE ENVELOPES & HARM SYNC
# ==========================================
def sec_to_quantized_tick(
    sec: float,
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
    global_bpm: float,
) -> int:
    """Converts seconds to dynamic tempo-map ticks and snaps to 1/64th (or 1/128th < 90 BPM)."""
    raw_tick = float(np.interp(sec, beat_times, beat_ticks))
    grid_step = GRID_128TH if global_bpm < 90.0 else GRID_64TH
    return max(0, int(round(raw_tick / grid_step) * grid_step))


def quantize_and_clean_tubes(
    tubes: List[VocalNoteTube],
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
    global_bpm: float,
) -> List[VocalNoteTube]:
    """Quantizes VocalNoteTubes to the 1/64th grid and enforces non-overlapping tubes + slide gaps."""
    if not tubes:
        return []

    grid_step = GRID_128TH if global_bpm < 90.0 else GRID_64TH
    raw_min_tick = float(np.interp(FIRST_VOCAL_MIN_SEC, beat_times, beat_ticks))
    min_vocal_tick = max(0, int(np.ceil(raw_min_tick / float(grid_step)) * grid_step))
    end_tick_limit = int(beat_ticks[-1]) - MIN_PHRASE_TICKS - PHRASE_PAD_TICKS * 2
    sorted_tubes = sorted(tubes, key=lambda n: n.start_sec)
    quantized: List[VocalNoteTube] = []

    for n in sorted_tubes:
        t0 = max(min_vocal_tick, sec_to_quantized_tick(n.start_sec, beat_times, beat_ticks, global_bpm))
        t1 = sec_to_quantized_tick(n.end_sec, beat_times, beat_ticks, global_bpm)
        t1 = max(t0 + grid_step, t1)

        if quantized:
            prev = quantized[-1]
            # Enforce at least 1 grid step gap between vocal tubes, and >= 120 ticks (+ pad across phrases)
            # whenever transitioning between a pitched note and an unpitched talky (# / ^)
            if n.phrase_id != prev.phrase_id and (prev.unpitched != n.unpitched):
                min_gap = 120 + 2 * PHRASE_PAD_TICKS
            elif prev.unpitched != n.unpitched:
                min_gap = 120
            else:
                min_gap = grid_step
            if t0 < prev.end_tick + min_gap:
                new_prev_end = max(prev.start_tick + grid_step, t0 - min_gap)
                prev.end_tick = new_prev_end
                if t0 < prev.end_tick + min_gap:
                    t0 = prev.end_tick + min_gap
                    t1 = max(t0 + grid_step, t1)

        if end_tick_limit > 0 and t0 >= end_tick_limit - grid_step:
            continue
        if end_tick_limit > 0:
            t1 = min(t1, end_tick_limit)
            if t1 <= t0:
                continue

        n.start_tick = int(t0)
        n.end_tick = int(t1)
        quantized.append(n)

    return quantized


def build_phrase_markers_and_overdrive(
    tubes: List[VocalNoteTube],
    extra_harmony_tubes: Optional[List[VocalNoteTube]] = None,
    max_end_tick: Optional[int] = None,
) -> List[VocalPhraseSpan]:
    """
    Constructs MIDI 105 Phrase Markers and MIDI 116 Overdrive markers.
    If `extra_harmony_tubes` (e.g. HARM2) are supplied, expands phrase envelopes to
    cover all backing vocal notes per RB3 / YARG HARM1 ensemble scoring rules.
    """
    all_tubes = list(tubes) + (list(extra_harmony_tubes) if extra_harmony_tubes else [])
    if not all_tubes:
        return []

    by_phrase: Dict[int, List[VocalNoteTube]] = {}
    for n in all_tubes:
        by_phrase.setdefault(n.phrase_id, []).append(n)

    pids = sorted(by_phrase.keys())
    spans: List[VocalPhraseSpan] = []

    for pid in pids:
        p_notes = sorted(by_phrase[pid], key=lambda x: x.start_tick)
        p_start = max(0, min(x.start_tick for x in p_notes) - PHRASE_PAD_TICKS)
        p_end = max(x.end_tick for x in p_notes) + PHRASE_PAD_TICKS
        if max_end_tick is not None and p_end > max_end_tick:
            p_end = max(max_end_tick, max(x.end_tick for x in p_notes))
        if p_end - p_start < MIN_PHRASE_TICKS:
            if max_end_tick is not None and p_start + MIN_PHRASE_TICKS > max_end_tick:
                p_start = max(0, p_end - MIN_PHRASE_TICKS)
            p_end = max(p_end, p_start + MIN_PHRASE_TICKS)

        spans.append(
            VocalPhraseSpan(
                phrase_id=pid,
                start_tick=p_start,
                end_tick=p_end,
                start_sec=min(x.start_sec for x in p_notes),
                end_sec=max(x.end_sec for x in p_notes),
                is_overdrive=False,
            )
        )

    spans.sort(key=lambda s: (s.start_tick, s.end_tick))

    # Merge any overlapping or too-close phrase markers (< MIN_PHRASE_GAP_TICKS apart),
    # while capping merged HARM1/HARM2 ensemble phrases at <= 5760 ticks (3 measures) when a clean note gap exists
    MAX_ENSEMBLE_PHRASE_TICKS = 5760
    merged: List[VocalPhraseSpan] = []
    for sp in spans:
        if merged and sp.start_tick < merged[-1].end_tick + MIN_PHRASE_GAP_TICKS:
            proposed_len = max(merged[-1].end_tick, sp.end_tick) - merged[-1].start_tick
            prev_note_end = merged[-1].end_tick - PHRASE_PAD_TICKS
            cur_note_start = sp.start_tick + PHRASE_PAD_TICKS
            if (
                proposed_len > MAX_ENSEMBLE_PHRASE_TICKS
                and cur_note_start > prev_note_end
                and (prev_note_end - merged[-1].start_tick) >= MIN_PHRASE_TICKS
                and (sp.end_tick - cur_note_start) >= MIN_PHRASE_TICKS
            ):
                merged[-1].end_tick = prev_note_end
                sp.start_tick = cur_note_start
                merged.append(sp)
            else:
                merged[-1].end_tick = max(merged[-1].end_tick, sp.end_tick)
                merged[-1].end_sec = max(merged[-1].end_sec, sp.end_sec)
        else:
            merged.append(sp)

    # Enforce RB3 Pitched-to-Talkie 120-Tick MIDI 105 Phrase Buffer and Static HUD '%' Range Divider (>= 26 semitones)
    for idx in range(len(merged) - 1):
        curr_sp = merged[idx]
        next_sp = merged[idx + 1]
        curr_notes = [
            n for n in all_tubes if curr_sp.start_tick <= n.start_tick and n.end_tick <= curr_sp.end_tick
        ]
        next_notes = [
            n for n in all_tubes if next_sp.start_tick <= n.start_tick and n.end_tick <= next_sp.end_tick
        ]

        if curr_notes and next_notes:
            last_curr = max(curr_notes, key=lambda n: (n.end_tick, n.start_tick))
            first_next = min(next_notes, key=lambda n: (n.start_tick, n.end_tick))
            curr_ends_pitched = (not last_curr.unpitched) and (
                not str(last_curr.lyric).rstrip("%$").endswith(("#", "^"))
            )
            next_starts_talkie = bool(first_next.unpitched) or (
                str(first_next.lyric).rstrip("%$").endswith(("#", "^"))
            )

            if curr_ends_pitched and next_starts_talkie:
                min_next_start = min(n.start_tick for n in next_notes)
                # Trim unnecessary leading pad on next_sp if needed to open the 120-tick gap
                if next_sp.start_tick - curr_sp.end_tick < 120 and next_sp.start_tick < min_next_start:
                    after_limit = (
                        merged[idx + 2].start_tick
                        if (idx + 2) < len(merged)
                        else (max_end_tick if max_end_tick is not None else min_next_start + MIN_PHRASE_TICKS)
                    )
                    if next_sp.end_tick - min_next_start < MIN_PHRASE_TICKS:
                        next_sp.end_tick = min(after_limit, max(next_sp.end_tick, min_next_start + MIN_PHRASE_TICKS))
                    if next_sp.end_tick - min_next_start >= MIN_PHRASE_TICKS:
                        next_sp.start_tick = min_next_start

                # Clamp any note tail in curr_notes if needed to leave >= 120 ticks before next_sp.start_tick
                target_max_end = next_sp.start_tick - 120
                for cn in curr_notes:
                    if cn.end_tick > target_max_end and cn.start_tick + GRID_128TH <= target_max_end:
                        cn.end_tick = max(cn.start_tick + GRID_128TH, target_max_end)

                max_curr_end = max(n.end_tick for n in curr_notes)
                desired_end = max(max_curr_end, min(curr_sp.end_tick, next_sp.start_tick - 120))
                if desired_end - curr_sp.start_tick < MIN_PHRASE_TICKS:
                    prev_limit = 0 if idx == 0 else merged[idx - 1].end_tick
                    curr_sp.start_tick = max(
                        prev_limit,
                        min(curr_sp.start_tick, desired_end - MIN_PHRASE_TICKS),
                    )
                curr_sp.end_tick = max(desired_end, curr_sp.start_tick + MIN_PHRASE_TICKS)

        # Static HUD Range Divider ('%' on >= 26-semitone median pitch jump between phrases)
        curr_lead = [
            n for n in tubes if curr_sp.start_tick <= n.start_tick and n.end_tick <= curr_sp.end_tick
        ]
        next_lead = [
            n for n in tubes if next_sp.start_tick <= n.start_tick and n.end_tick <= next_sp.end_tick
        ]
        p_curr = [
            n.midi_pitch
            for n in curr_lead
            if not n.unpitched and not str(n.lyric).rstrip("%$").endswith(("#", "^"))
        ]
        p_next = [
            n.midi_pitch
            for n in next_lead
            if not n.unpitched and not str(n.lyric).rstrip("%$").endswith(("#", "^"))
        ]
        if p_curr and p_next:
            med_curr = float(np.median(p_curr))
            med_next = float(np.median(p_next))
            if abs(med_next - med_curr) >= 26.0:
                last_lead_note = max(curr_lead, key=lambda n: (n.start_tick, n.end_tick))
                if not str(last_lead_note.lyric).endswith(("%", "$", "+")):
                    last_lead_note.lyric = f"{last_lead_note.lyric}%"

    # Select Overdrive phrases (every 3rd or 4th phrase, max 7 per song, requiring >605ms rest gap)
    od_count = 0
    last_od_idx = -4
    for idx in range(len(merged) - 1):
        if od_count >= 7:
            break
        if idx - last_od_idx >= 3:
            rest_gap_sec = merged[idx + 1].start_sec - merged[idx].end_sec
            if rest_gap_sec >= MIN_OVERDRIVE_GAP_SEC:
                merged[idx].is_overdrive = True
                od_count += 1
                last_od_idx = idx

    return merged


def snap_harmony_to_lead_tubes(
    lead_tubes: List[VocalNoteTube],
    harm_tubes: List[VocalNoteTube],
    snap_window_ticks: int = 60,
) -> List[VocalNoteTube]:
    """
    Implements Rock Band / YARG 'Block Harmony' timing alignment:
    - When a HARM2 note onset is within ±60 ticks (~45ms) of a HARM1/Lead note onset,
      snaps HARM2's start/end ticks and lyric token to match HARM1 for visual legibility.
    - When HARM2 sings an independent overlapping counter-lyric, appends '$' to suppress
      Static Vocals HUD text collision.
    """
    if not harm_tubes or not lead_tubes:
        return harm_tubes

    snapped: List[VocalNoteTube] = []
    for h in sorted(harm_tubes, key=lambda x: x.start_tick):
        best_lead = min(lead_tubes, key=lambda l: abs(l.start_tick - h.start_tick))
        tick_diff = abs(best_lead.start_tick - h.start_tick)

        if tick_diff <= snap_window_ticks:
            h.start_tick = best_lead.start_tick
            if abs(best_lead.end_tick - h.end_tick) <= snap_window_ticks or h.end_tick < h.start_tick + GRID_64TH:
                h.end_tick = max(best_lead.end_tick, h.start_tick + GRID_64TH)
            h.phrase_id = best_lead.phrase_id
            # Mirror lead syllable text on synchronized block harmonies
            if not h.unpitched and best_lead.lyric != "+":
                h.lyric = best_lead.lyric
            # Avoid unison pitch collision on block harmony
            if not h.unpitched and not best_lead.unpitched and h.midi_pitch == best_lead.midi_pitch:
                h.midi_pitch = min(PITCH_MAX, h.midi_pitch + 3)
        else:
            h.end_tick = max(h.start_tick + GRID_64TH, h.end_tick)
            # Assign to nearest phrase_id and append '$' if overlapping with different lyric
            h.phrase_id = best_lead.phrase_id
            overlaps_lead = any(
                (l.start_tick < h.end_tick and h.start_tick < l.end_tick) for l in lead_tubes
            )
            if overlaps_lead and not h.lyric.endswith("$") and h.lyric != "+":
                h.lyric = f"{h.lyric}$"

        if snapped:
            prev = snapped[-1]
            if h.start_tick <= prev.start_tick:
                continue
            if h.start_tick < prev.end_tick + GRID_64TH:
                prev.end_tick = max(prev.start_tick + GRID_128TH, h.start_tick - GRID_128TH)
                if h.start_tick <= prev.end_tick:
                    continue

        snapped.append(h)

    return snapped


def detect_parallel_duet_harmonies(
    y_vox: np.ndarray,
    lead_tubes: List[VocalNoteTube],
    sr: int = SR,
    hop_length: int = HOP_LENGTH,
) -> List[VocalNoteTube]:
    """
    General Parallel-Interval Vocal Duet Detector for HARM2 (v5.2):
      - Computes a 12-bins-per-octave CQT magnitude matrix on `y_vox` from `PITCH_MIN (36)`
        to `PITCH_MAX (83)`.
      - For each pitched `tube` in `lead_tubes` with duration `>= 0.16s`:
          1. Slices the CQT frames `[f_start : f_end]` corresponding to the vowel nucleus of `tube`.
          2. Evaluates `b_lead = tube.midi_pitch - PITCH_MIN` and `e_lead = float(np.median(cqt_slice[b_lead]))`.
          3. Searches diatonic parallel harmony intervals that cannot be single-voice octave/twelfth
             overtones: `candidate_offsets = (+3, +4, +5, +8, +9, -3, -4, -5, -8, -9)` semitones.
          4. Requires the strongest candidate offset `d_sem` (`b_harm = b_lead + d_sem` within `0..47`)
             to be a local spectral peak (`cqt[b_harm] > cqt[b_harm - 1]` and `cqt[b_harm] > cqt[b_harm + 1]`)
             with median energy `>= 0.34 * e_lead` across the syllable nucleus.
          5. Emits a synchronized block-harmony `VocalNoteTube` on `HARM2`.
    """
    if y_vox is None or len(y_vox) < hop_length * 4 or not lead_tubes:
        return []

    n_bins = PITCH_MAX - PITCH_MIN + 1
    fmin_hz = float(librosa.midi_to_hz(PITCH_MIN))
    cqt_mag = np.abs(
        librosa.cqt(
            y=y_vox,
            sr=sr,
            hop_length=hop_length,
            fmin=fmin_hz,
            n_bins=n_bins,
            bins_per_octave=12,
        )
    )
    if cqt_mag.size == 0 or cqt_mag.shape[1] < 2:
        return []

    candidate_offsets = (3, 4, 5, 8, 9, -3, -4, -5, -8, -9)
    n_frames = cqt_mag.shape[1]
    duet_tubes: List[VocalNoteTube] = []

    for tube in lead_tubes:
        if tube.unpitched:
            continue
        dur_sec = float(tube.end_sec) - float(tube.start_sec)
        if dur_sec < 0.16:
            continue

        f_start = max(0, min(n_frames - 1, int(round(float(tube.start_sec) * sr / float(hop_length)))))
        f_end = max(f_start + 1, min(n_frames, int(round(float(tube.end_sec) * sr / float(hop_length)))))
        if (f_end - f_start) >= 6:
            f_start += 1
            f_end -= 1

        cqt_slice = cqt_mag[:, f_start:f_end]
        med_spec = np.median(cqt_slice, axis=1)
        b_lead = int(np.clip(int(tube.midi_pitch) - PITCH_MIN, 0, n_bins - 1))
        e_lead = float(med_spec[b_lead])
        if e_lead <= 1e-6:
            b_lo = max(0, b_lead - 1)
            b_hi = min(n_bins, b_lead + 2)
            e_lead = float(np.max(med_spec[b_lo:b_hi]))
        if e_lead <= 1e-5:
            continue

        best_d_sem: Optional[int] = None
        best_e_harm = 0.0
        for d_sem in candidate_offsets:
            b_harm = b_lead + d_sem
            if 1 <= b_harm < (n_bins - 1):
                e_cand = float(med_spec[b_harm])
                if e_cand > float(med_spec[b_harm - 1]) and e_cand > float(med_spec[b_harm + 1]):
                    if e_cand > best_e_harm:
                        best_e_harm = e_cand
                        best_d_sem = d_sem

        if best_d_sem is not None and best_e_harm >= 0.34 * e_lead:
            harm_pitch = int(np.clip(int(tube.midi_pitch) + best_d_sem, PITCH_MIN, PITCH_MAX))
            duet_tubes.append(
                VocalNoteTube(
                    start_sec=float(tube.start_sec),
                    end_sec=float(tube.end_sec),
                    midi_pitch=harm_pitch,
                    lyric=str(tube.lyric),
                    phrase_id=int(tube.phrase_id),
                    unpitched=False,
                    start_tick=int(tube.start_tick),
                    end_tick=int(tube.end_tick),
                )
            )

    return duet_tubes


# ==========================================
# 6. PYTAKT MIDI TRACK BUILDER
# ==========================================
def build_pytakt_vocal_track(
    track_name: str,
    track_num: int,
    channel: int,
    tubes: List[VocalNoteTube],
    phrase_spans: List[VocalPhraseSpan],
    include_overdrive: bool = True,
) -> EventList:
    """
    Serializes a vocal or harmony track (PART VOCALS, HARM1, HARM2) into a Pytakt EventList
    with exact tick alignment between M_LYRIC MetaEvents and NoteEvents.
    """
    ev_list = EventList()
    ev_list.append(MetaEvent(0, M_TRACKNAME, track_name, tk=track_num, dt=0))

    # 1. Add MIDI 105 Phrase Markers and MIDI 116 Overdrive Markers
    for sp in phrase_spans:
        p_len = max(MIN_PHRASE_TICKS, sp.end_tick - sp.start_tick)
        ev_list.append(
            NoteEvent(
                t=int(sp.start_tick),
                n=Pitch(PITCH_PHRASE),
                L=int(p_len),
                v=100,
                nv=0,
                tk=track_num,
                ch=channel,
            )
        )
        if include_overdrive and sp.is_overdrive:
            ev_list.append(
                NoteEvent(
                    t=int(sp.start_tick),
                    n=Pitch(PITCH_OVERDRIVE),
                    L=int(p_len),
                    v=100,
                    nv=0,
                    tk=track_num,
                    ch=channel,
                )
            )

    # 2. Add M_LYRIC MetaEvents and NoteEvents (36-83) at identical start_tick
    for n in tubes:
        note_len = max(GRID_128TH, n.end_tick - n.start_tick)
        ev_list.append(
            MetaEvent(int(n.start_tick), M_LYRIC, str(n.lyric), tk=track_num)
        )
        ev_list.append(
            NoteEvent(
                t=int(n.start_tick),
                n=Pitch(int(n.midi_pitch)),
                L=int(note_len),
                v=100,
                nv=0,
                tk=track_num,
                ch=channel,
            )
        )

    return ev_list


def _words_to_quantized_tubes(
    timed_words: List[TimedWord],
    formatter: LyricFormatter,
    extractor: MelodicPitchExtractor,
    f0_hz: np.ndarray,
    voiced_probs: np.ndarray,
    flatness: np.ndarray,
    rms_env: np.ndarray,
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
    global_bpm: float,
    pitch_shift_semitones: int = 0,
) -> List[VocalNoteTube]:
    """Resolves a list of TimedWords into quantized VocalNoteTubes."""
    raw_tubes: List[VocalNoteTube] = []
    seen_phrases = set()

    for tw in timed_words:
        is_first_in_phrase = tw.phrase_id not in seen_phrases
        seen_phrases.add(tw.phrase_id)
        syls = formatter.clean_and_syllabify_word(tw.text, is_phrase_start=is_first_in_phrase)
        if not syls:
            continue

        word_tubes = extractor.resolve_word_to_tubes(
            word_text=tw.text,
            syllables=syls,
            word_start_sec=tw.start_sec,
            word_end_sec=tw.end_sec,
            f0_hz=f0_hz,
            voiced_probs=voiced_probs,
            flatness=flatness,
            rms_env=rms_env,
            phrase_id=tw.phrase_id,
            syllable_spans=tw.syllable_spans,
        )
        if pitch_shift_semitones != 0:
            for wt in word_tubes:
                if not wt.unpitched:
                    wt.midi_pitch = int(
                        np.clip(wt.midi_pitch + pitch_shift_semitones, PITCH_MIN, PITCH_MAX)
                    )
        raw_tubes.extend(word_tubes)

    # Enforce RB3 / RBN 2.0 Phrase-Level Pitch vs. Talkie Cohesion:
    # A single MIDI 105 phrase must never mix pitched notes and '#' / '^' talkies.
    if raw_tubes:
        by_pid: Dict[int, List[VocalNoteTube]] = {}
        for t in raw_tubes:
            by_pid.setdefault(t.phrase_id, []).append(t)
        all_pitched = [t for t in raw_tubes if not t.unpitched]
        global_med_pitch = (
            int(np.round(np.median([t.midi_pitch for t in all_pitched])))
            if all_pitched
            else 55
        )
        song_pitched_ratio = float(len(all_pitched)) / float(max(1, len(raw_tubes)))

        min_talkie_gap_sec = (120.0 / float(TICKS_PER_BEAT)) * (60.0 / max(global_bpm, 40.0))

        for pid, p_tubes in by_pid.items():
            pitched_in_phrase = [t for t in p_tubes if not t.unpitched]
            if pitched_in_phrase:
                # Phrase is sung: preserve genuine shouted/unpitched words ('#' / '^') when separated by >= 120 ticks
                # from adjacent pitched notes; interpolate momentary consonant dips (< 120 ticks from a pitched note)
                for t in p_tubes:
                    if t.unpitched:
                        min_dist_sec = min(
                            min(abs(t.start_sec - p.end_sec), abs(p.start_sec - t.end_sec))
                            for p in pitched_in_phrase
                        )
                        if min_dist_sec < min_talkie_gap_sec:
                            nearest_p = min(
                                pitched_in_phrase, key=lambda x: abs(x.start_sec - t.start_sec)
                            )
                            t.midi_pitch = int(nearest_p.midi_pitch)
                            t.unpitched = False
                            t.lyric = t.lyric.rstrip("#^")
            elif song_pitched_ratio >= 0.45 and all_pitched:
                # Check if this whole phrase is soft/breathy singing (low spectral flatness) rather than spoken/shouted
                f_s = max(0, int(round(min(t.start_sec for t in p_tubes) / extractor.frame_sec)))
                f_e = min(
                    len(flatness),
                    max(f_s + 1, int(round(max(t.end_sec for t in p_tubes) / extractor.frame_sec))),
                )
                med_flat = float(np.median(flatness[f_s:f_e])) if f_e > f_s else 1.0
                if med_flat < 0.28:
                    nearest_global = min(
                        all_pitched, key=lambda x: abs(x.start_sec - p_tubes[0].start_sec)
                    )
                    ref_pitch = int(nearest_global.midi_pitch) if nearest_global else global_med_pitch
                    for t in p_tubes:
                        t.midi_pitch = ref_pitch
                        t.unpitched = False
                        t.lyric = t.lyric.rstrip("#^")

    return quantize_and_clean_tubes(raw_tubes, beat_times, beat_ticks, global_bpm)


def transcribe_stem_to_tubes(
    wav_path: str,
    y_vox: np.ndarray,
    y_formant: np.ndarray,
    stem_dir: str,
    song_title: str,
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
    global_bpm: float,
    use_whisper: bool = False,
    resolved_lyrics_path: Optional[str] = None,
) -> Tuple[List[VocalNoteTube], List[VocalNoteTube], List[Tuple[float, str]], bool]:
    """
    Full stem-to-quantized-VocalNoteTubes pipeline for Lead or Backing vocal audio.
    Returns (lead_tubes, parenthetical_backing_tubes, section_markers, is_explicit_instrumental).
    """
    phrase_spans = detect_active_vocal_phrases(
        y_formant,
        sr=SR,
        hop_length=HOP_LENGTH,
        min_rest_sec=(0.30 if resolved_lyrics_path else 0.38),
    )
    if not phrase_spans:
        return [], [], [], False

    formatter = LyricFormatter()

    # Check 4-Tier Lyric Cascade before running F0 extraction if explicit [Instrumental]
    bundle: Optional[ParsedLyricBundle] = None
    if resolved_lyrics_path:
        bundle = parse_and_align_lyrics_file(
            resolved_lyrics_path,
            y_formant,
            phrase_spans,
            formatter,
            sr=SR,
            hop_length=HOP_LENGTH,
            y_vox=y_vox,
            stem_dir=stem_dir,
        )
        if bundle is not None and bundle.is_explicit_instrumental:
            return [], [], [], True

    f0_spans = list(phrase_spans)
    if bundle is not None and (bundle.lead_words or bundle.backing_words):
        raw_spans = list(phrase_spans) + [
            (w.start_sec, w.end_sec) for w in (bundle.lead_words + bundle.backing_words)
        ]
        raw_spans.sort(key=lambda x: x[0])
        merged_f0_spans: List[Tuple[float, float]] = []
        for s0, s1 in raw_spans:
            if merged_f0_spans and s0 <= merged_f0_spans[-1][1] + 0.15:
                merged_f0_spans[-1] = (merged_f0_spans[-1][0], max(merged_f0_spans[-1][1], s1))
            else:
                merged_f0_spans.append((s0, s1))
        f0_spans = merged_f0_spans

    extractor = MelodicPitchExtractor(sr=SR, hop_length=HOP_LENGTH)
    f0_hz, voiced_probs, flatness = extractor.extract_clean_f0(y_vox, phrase_spans=f0_spans)
    rms_env = librosa.feature.rms(y=y_formant, frame_length=1024, hop_length=HOP_LENGTH)[0]

    timed_words: Optional[List[TimedWord]] = None
    backing_words: List[TimedWord] = []
    section_markers: List[Tuple[float, str]] = []

    if bundle is not None and (bundle.lead_words or bundle.backing_words):
        timed_words = bundle.lead_words
        backing_words = bundle.backing_words
        section_markers = bundle.section_markers

    if timed_words is None and use_whisper:
        timed_words = _transcribe_words_with_whisper(wav_path, phrase_spans)
    if timed_words is None:
        timed_words = _extract_acoustic_vowel_words(y_formant, phrase_spans, sr=SR, hop_length=HOP_LENGTH)

    lead_tubes = _words_to_quantized_tubes(
        timed_words,
        formatter,
        extractor,
        f0_hz,
        voiced_probs,
        flatness,
        rms_env,
        beat_times,
        beat_ticks,
        global_bpm,
    )

    paren_harm_tubes: List[VocalNoteTube] = []
    if backing_words:
        paren_harm_tubes = _words_to_quantized_tubes(
            backing_words,
            formatter,
            extractor,
            f0_hz,
            voiced_probs,
            flatness,
            rms_env,
            beat_times,
            beat_ticks,
            global_bpm,
            pitch_shift_semitones=3,
        )

    return lead_tubes, paren_harm_tubes, section_markers, False


# ==========================================
# 7. MAIN ENTRYPOINT FOR STAGE 5 VOCALS & HARMONIES
# ==========================================
def build_vocals_and_harmonies_tracks(
    stem_dir: str,
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
    global_bpm: float,
    song_title: str = "Song",
    start_track_num: int = 5,
    force_instrumental: bool = False,
    use_whisper: bool = False,
    lyrics_path: Optional[str] = None,
    audio_path: Optional[str] = None,
    album_dir: Optional[str] = None,
    song_id: str = "",
) -> Tuple[List[EventList], dict]:
    """
    Evaluates Lead and Backing vocal stems in `stem_dir` using the 4-Tier Lyric Ingestion Cascade:
    - Tier 1: Synced .lrc sidecar (<Song>.lrc or lyrics.lrc)
    - Tier 2: Plain .txt sidecar (<Song>.txt or lyrics.txt, with [Section] & (harmony) parsing)
    - Tier 3: Embedded ID3/Vorbis tags (USLT / SYLT / LYRICS)
    - Tier 4: VAD-Gated Whisper / Acoustic Vowel-Nucleus Fallback
    Returns (list_of_pytakt_tracks, summary_dict).
    """
    resolved_lyrics_path, lyric_tier = discover_lyrics_file_or_tags(
        stem_dir=stem_dir,
        song_title=song_title,
        song_id=song_id,
        lyrics_path=lyrics_path,
        audio_path=audio_path,
        album_dir=album_dir,
    )

    # Implicit Instrumental Detection (empty lyrics.txt or [Instrumental] tag skips DSP immediately)
    inst_lyric_reason = check_explicit_instrumental_lyrics(resolved_lyrics_path)
    if inst_lyric_reason:
        return [], {
            "active": False,
            "reason": inst_lyric_reason,
            "lyric_source": lyric_tier,
            "part_vocals_notes": 0,
            "harm1_notes": 0,
            "harm2_notes": 0,
            "phrases": 0,
            "overdrive_phrases": 0,
            "talkie_notes": 0,
            "melisma_notes": 0,
            "lead_tubes": [],
            "phrase_spans": [],
            "section_markers": [],
        }

    lead_wav = os.path.join(stem_dir, "vocals_lead.wav")
    if not os.path.exists(lead_wav):
        lead_wav = os.path.join(stem_dir, "vocals.wav")
    backing_wav = os.path.join(stem_dir, "vocals_backing.wav")

    gate_lead = evaluate_vocal_activity_gate(
        lead_wav, stem_dir, force_instrumental=force_instrumental, is_backing_stem=False
    )

    if not gate_lead["active"]:
        return [], {
            "active": False,
            "reason": gate_lead["reason"],
            "lyric_source": lyric_tier or "None",
            "part_vocals_notes": 0,
            "harm1_notes": 0,
            "harm2_notes": 0,
            "phrases": 0,
            "overdrive_phrases": 0,
            "talkie_notes": 0,
            "melisma_notes": 0,
            "lead_tubes": [],
            "phrase_spans": [],
            "section_markers": [],
        }

    lead_tubes, paren_harm2_tubes, section_markers, is_exp_inst = transcribe_stem_to_tubes(
        wav_path=lead_wav,
        y_vox=gate_lead["y_vox"],
        y_formant=gate_lead["y_formant"],
        stem_dir=stem_dir,
        song_title=song_title,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        global_bpm=global_bpm,
        use_whisper=use_whisper,
        resolved_lyrics_path=resolved_lyrics_path,
    )

    if is_exp_inst:
        return [], {
            "active": False,
            "reason": "Explicit [Instrumental] lyric file",
            "lyric_source": lyric_tier,
            "part_vocals_notes": 0,
            "harm1_notes": 0,
            "harm2_notes": 0,
            "phrases": 0,
            "overdrive_phrases": 0,
            "talkie_notes": 0,
            "melisma_notes": 0,
            "lead_tubes": [],
            "phrase_spans": [],
            "section_markers": [],
        }

    if len(lead_tubes) < 8:
        return [], {
            "active": False,
            "reason": f"Too few transcribed vocal notes ({len(lead_tubes)} < 8)",
            "lyric_source": lyric_tier or "Tier 4 (Acoustic Fallback)",
            "part_vocals_notes": 0,
            "harm1_notes": 0,
            "harm2_notes": 0,
            "phrases": 0,
            "overdrive_phrases": 0,
            "talkie_notes": 0,
            "melisma_notes": 0,
            "lead_tubes": [],
            "phrase_spans": [],
            "section_markers": [],
        }

    # Check for Suno Backing Vocals ('vocals_backing.wav') or parenthetical (backing vocals) for HARM1 + HARM2
    harm2_tubes: List[VocalNoteTube] = []
    if os.path.exists(backing_wav):
        gate_back = evaluate_vocal_activity_gate(
            backing_wav, stem_dir, force_instrumental=force_instrumental, is_backing_stem=True
        )
        if gate_back["active"]:
            raw_harm2, _, _, _ = transcribe_stem_to_tubes(
                wav_path=backing_wav,
                y_vox=gate_back["y_vox"],
                y_formant=gate_back["y_formant"],
                stem_dir=stem_dir,
                song_title=song_title,
                beat_times=beat_times,
                beat_ticks=beat_ticks,
                global_bpm=global_bpm,
                use_whisper=False,
                resolved_lyrics_path=None,
            )
            if len(raw_harm2) >= 4:
                harm2_tubes = snap_harmony_to_lead_tubes(lead_tubes, raw_harm2)

    if paren_harm2_tubes:
        combined_harm2 = list(harm2_tubes) + list(paren_harm2_tubes)
        harm2_tubes = snap_harmony_to_lead_tubes(lead_tubes, combined_harm2)

    # Minimum Harmony Density Gate: require >= 12 HARM2 notes on full-length songs (or >= 4 on short test clips)
    # to emit HARM1/HARM2 tracks; otherwise fold non-overlapping parenthetical ad-libs (>= 60 ticks clear) into PART VOCALS
    MIN_HARM2_NOTES = 12 if len(lead_tubes) >= 40 else 4
    if not os.path.exists(backing_wav) and len(harm2_tubes) < MIN_HARM2_NOTES:
        duet_harm2_tubes = detect_parallel_duet_harmonies(
            gate_lead["y_vox"], lead_tubes, sr=SR, hop_length=HOP_LENGTH
        )
        if len(duet_harm2_tubes) >= MIN_HARM2_NOTES:
            combined_duet = list(harm2_tubes) + list(duet_harm2_tubes)
            harm2_tubes = snap_harmony_to_lead_tubes(lead_tubes, combined_duet)

    if 0 < len(harm2_tubes) < MIN_HARM2_NOTES:
        for h_tube in harm2_tubes:
            is_clear = all(
                (h_tube.end_tick + 60 <= l_tube.start_tick) or (h_tube.start_tick >= l_tube.end_tick + 60)
                for l_tube in lead_tubes
            )
            if is_clear:
                if h_tube.lyric.endswith("$"):
                    h_tube.lyric = h_tube.lyric[:-1]
                lead_tubes.append(h_tube)
        lead_tubes.sort(key=lambda t: t.start_tick)
        harm2_tubes = []

    max_phrase_end_tick = int(beat_ticks[-1]) - 60
    solo_phrases = build_phrase_markers_and_overdrive(lead_tubes, max_end_tick=max_phrase_end_tick)
    tracks: List[EventList] = []
    tk_cursor = start_track_num

    # Build PART VOCALS
    part_vox_track = build_pytakt_vocal_track(
        track_name="PART VOCALS",
        track_num=tk_cursor,
        channel=4,
        tubes=lead_tubes,
        phrase_spans=solo_phrases,
        include_overdrive=True,
    )
    tracks.append(part_vox_track)
    tk_cursor += 1

    # If backing harmonies are active, emit HARM1 and HARM2 with unified phrase envelopes
    if harm2_tubes:
        ensemble_phrases = build_phrase_markers_and_overdrive(
            lead_tubes, extra_harmony_tubes=harm2_tubes, max_end_tick=max_phrase_end_tick
        )
        # Synchronize HARM1 Overdrive markers with PART VOCALS solo_phrases
        solo_od_spans = [sp for sp in solo_phrases if sp.is_overdrive]
        if solo_od_spans and ensemble_phrases:
            for esp in ensemble_phrases:
                esp.is_overdrive = False
            for s_od in solo_od_spans:
                # Find the overlapping or closest non-OD ensemble phrase
                candidates = [
                    esp
                    for esp in ensemble_phrases[: max(1, len(ensemble_phrases) - 1)]
                    if not esp.is_overdrive
                    and not (esp.end_tick <= s_od.start_tick or esp.start_tick >= s_od.end_tick)
                ]
                if not candidates:
                    candidates = [
                        esp
                        for esp in ensemble_phrases[: max(1, len(ensemble_phrases) - 1)]
                        if not esp.is_overdrive
                    ]
                if candidates:
                    best_esp = min(candidates, key=lambda e: abs(e.start_tick - s_od.start_tick))
                    best_esp.is_overdrive = True
        harm1_track = build_pytakt_vocal_track(
            track_name="HARM1",
            track_num=tk_cursor,
            channel=5,
            tubes=lead_tubes,
            phrase_spans=ensemble_phrases,
            include_overdrive=True,
        )
        tracks.append(harm1_track)
        tk_cursor += 1

        harm2_track = build_pytakt_vocal_track(
            track_name="HARM2",
            track_num=tk_cursor,
            channel=6,
            tubes=harm2_tubes,
            phrase_spans=ensemble_phrases,
            include_overdrive=False,  # HARM1 governs Overdrive for the harmony ensemble
        )
        tracks.append(harm2_track)

    talkie_count = sum(1 for n in lead_tubes if n.unpitched)
    melisma_count = sum(1 for n in lead_tubes if n.lyric == "+")
    od_count = sum(1 for sp in solo_phrases if sp.is_overdrive)

    summary = {
        "active": True,
        "reason": gate_lead["reason"],
        "lyric_source": lyric_tier or ("Tier 4 (Whisper/Acoustic)" if use_whisper else "Tier 4 (Acoustic Fallback)"),
        "part_vocals_notes": len(lead_tubes),
        "harm1_notes": len(lead_tubes) if harm2_tubes else 0,
        "harm2_notes": len(harm2_tubes),
        "phrases": len(solo_phrases),
        "overdrive_phrases": od_count,
        "talkie_notes": talkie_count,
        "melisma_notes": melisma_count,
        "lead_tubes": lead_tubes,
        "phrase_spans": solo_phrases,
        "section_markers": section_markers,
    }
    return tracks, summary