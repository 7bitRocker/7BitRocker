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

import hashlib
import json
import os
import re
import threading
from dataclasses import dataclass
from typing import List, Tuple, Optional, Dict

import numpy as np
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
PITCH_RANGE_SHIFT = 0   # C-2: Vocal Range Shift marker in inter-phrase gap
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
    "that'd": ["That-", "'d"],
    "what'd": ["What-", "'d"],
    "there'd": ["There-", "'d"],
    "where'd": ["Where-", "'d"],
    "it'll": ["It-", "'ll"],
    "must've": ["Must-", "'ve"],
    "might've": ["Might-", "'ve"],
    "should've": ["Should-", "'ve"],
    "would've": ["Would-", "'ve"],
    "could've": ["Could-", "'ve"],
    "shouldn't": ["Should-", "n't"],
    "wouldn't": ["Would-", "n't"],
    "couldn't": ["Could-", "n't"],
    "mustn't": ["Must-", "n't"],
    "mightn't": ["Might-", "n't"],
    "needn't": ["Need-", "n't"],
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
    "tonight": ["to-", "night"],
}

SINGLE_SYLLABLE_CONTRACTIONS = {
    "don't",
    "won't",
    "can't",
    "shan't",
    "ain't",
    "i've",
    "you've",
    "we've",
    "they've",
    "who've",
    "i'd",
    "you'd",
    "he'd",
    "she'd",
    "we'd",
    "they'd",
    "who'd",
    "how'd",
    "why'd",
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
    range_shift_after: bool = False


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
    _companion_cache: Optional[dict] = None,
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
                c_cache_key = (os.path.normcase(os.path.abspath(c_path)), int(win_samples))
                cached_c = _companion_cache.get(c_cache_key) if _companion_cache is not None else None
                if cached_c is not None:
                    c_env_full, c_global_rms = cached_c
                    c_wins = min(len(c_env_full), n_wins)
                    if c_wins > 0:
                        companion_env[:c_wins] = np.maximum(companion_env[:c_wins], c_env_full[:c_wins])
                        Companion_rms_list.append(c_global_rms)
                else:
                    y_c, _ = librosa.load(c_path, sr=SR, mono=True)
                    total_c_wins = len(y_c) // win_samples
                    if total_c_wins > 0:
                        c_env_full = np.sqrt(
                            np.mean(y_c[: total_c_wins * win_samples].reshape(total_c_wins, win_samples) ** 2, axis=1)
                        )
                        c_global_rms = float(np.sqrt(np.mean(y_c ** 2)))
                        if _companion_cache is not None:
                            _companion_cache[c_cache_key] = (c_env_full, c_global_rms)
                        c_wins = min(total_c_wins, n_wins)
                        companion_env[:c_wins] = np.maximum(companion_env[:c_wins], c_env_full[:c_wins])
                        Companion_rms_list.append(c_global_rms)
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

    @staticmethod
    def normalize_lyric_line(raw_text: str) -> str:
        """
        RBN Lyric Text Normalizer (v5.5.0):
        - Converts curly apostrophes to ASCII `'`
        - Strips commas (`,`), quotation marks (`"`, `“`, `”`), colons/semicolons, and periods (`.`)
          EXCEPT inside dotted abbreviations like `A.M.` / `P.M.` / `U.S.A.`
        - Normalizes RBN standard spellings (`"Alright"` -> `"All right"`, `"Woah"` -> `"Whoa"`, `"Yea"` -> `"Yeah"`)
        """
        if not raw_text:
            return ""
        txt = str(raw_text).replace("\u2019", "'").replace("\u2018", "'")

        # Protect dotted abbreviations (e.g. A.M., P.M., U.S.A.) before stripping periods
        abbrev_map: List[str] = []

        def _stash_abbrev(m: re.Match) -> str:
            idx_a = len(abbrev_map)
            abbrev_map.append(m.group(0))
            return f"__RBNABBR{idx_a}__"

        txt = re.sub(r"\b(?:[A-Za-z]\.){2,}", _stash_abbrev, txt)
        txt = re.sub(r"[\u2014\u2013]", " ", txt)
        # Strip commas, quotes, periods (outside stashed abbrevs), colons/semicolons,
        # and raw RBN lyric control symbols (#, ^, %, $, +, =) before intentional RBN formatting.
        txt = re.sub(r'[,"\u201c\u201d\u201e\u00ab\u00bb\.\;\:\#\^\%\$\+\=]', "", txt)
        for idx_a, val_a in enumerate(abbrev_map):
            txt = txt.replace(f"__RBNABBR{idx_a}__", val_a)

        def _repl_alright(m: re.Match) -> str:
            w = m.group(0)
            if w.isupper():
                return "ALL RIGHT"
            if w[0].isupper():
                return "All right"
            return "all right"

        def _repl_whoa(m: re.Match) -> str:
            w = m.group(0)
            if w.isupper():
                return "WHOA"
            if w[0].isupper():
                return "Whoa"
            return "whoa"

        def _repl_yeah(m: re.Match) -> str:
            w = m.group(0)
            if w.isupper():
                return "YEAH"
            if w[0].isupper():
                return "Yeah"
            return "yeah"

        txt = re.sub(r"\balright\b", _repl_alright, txt, flags=re.IGNORECASE)
        txt = re.sub(r"\bwoah+\b", _repl_whoa, txt, flags=re.IGNORECASE)
        txt = re.sub(r"\byea\b", _repl_yeah, txt, flags=re.IGNORECASE)
        return re.sub(r"\s+", " ", txt).strip()

    @staticmethod
    def capitalize_lyric_token(lyric_tok: str) -> str:
        """Capitalizes the first alphabetic character of `lyric_tok`."""
        if not lyric_tok or lyric_tok == "+":
            return lyric_tok
        m = re.search(r"[A-Za-z]", lyric_tok)
        if not m:
            return lyric_tok
        i = m.start()
        if i > 0 and lyric_tok[:i] == "'":
            return lyric_tok
        return lyric_tok[:i] + lyric_tok[i].upper() + lyric_tok[i + 1 :]

    def clean_and_syllabify_word(self, raw_word: str, is_phrase_start: bool = False) -> List[str]:
        norm = self.normalize_lyric_line(raw_word)
        norm = re.sub(r"[\(\)\[\]]", "", norm).strip()
        if not norm:
            return []

        # Handle multi-word expansions (e.g. "Alright" -> "All right")
        if " " in norm:
            sub_words = [w for w in norm.split(" ") if w]
            multi_out: List[str] = []
            for w_idx, sw in enumerate(sub_words):
                multi_out.extend(
                    self.clean_and_syllabify_word(sw, is_phrase_start=(is_phrase_start and w_idx == 0))
                )
            return multi_out

        # Preserve leading apostrophe only on genuine contractions ('ve, 'd, 'll, 'cause, 'til, 'em)
        cleaned = norm
        if cleaned.startswith("'") and cleaned.endswith("'") and len(cleaned) >= 2:
            cleaned = cleaned.strip("'")
        elif cleaned.endswith("'") and not cleaned.lower().endswith("in'"):
            cleaned = cleaned.rstrip("'")
        elif cleaned.startswith("'") and not re.match(
            r"^'(?:d|ve|ll|re|m|s|cause|til|tis|twas|em|round|bout)\b", cleaned, flags=re.IGNORECASE
        ):
            cleaned = cleaned.lstrip("'")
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
            syllables[0] = self.capitalize_lyric_token(syllables[0])
        return syllables

    syllabify_word = clean_and_syllabify_word

    def _split_single_token(self, token: str) -> List[str]:
        # Preserve dotted abbreviations like A.M. / P.M. / U.S.A.
        abbrev_match = re.match(r"^((?:[A-Za-z]\.){2,})([\!\?]+)?$", token)
        if abbrev_match:
            return [abbrev_match.group(1) + (abbrev_match.group(2) or "")]

        # Separate trailing ! or ? so hyphenation doesn't break
        punct_match = re.match(r"^([A-Za-z0-9'\.]+?)([\!\?]+)?$", token)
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

        if lower_core in SINGLE_SYLLABLE_CONTRACTIONS:
            return [core + punct]

        # General multi-syllable RBN contraction rules before n't, 've, and 'd
        for c_suf in ("n't", "'ve", "'d"):
            if lower_core.endswith(c_suf) and len(core) > len(c_suf) + 1:
                stem = core[: -len(c_suf)]
                if re.search(r"[aeiouyAEIOUY]", stem):
                    stem_syls = self._split_single_token(stem)
                    if stem_syls:
                        stem_syls[-1] = stem_syls[-1].rstrip("-") + "-"
                        return stem_syls + [core[-len(c_suf) :] + punct]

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
                word_flat = flatness[n_f0:n_f1]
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

        # Choose '^' (generous talkie) for short soft-onset words ('w', 'y', 'h', 'm') or exclamations
        clean_alpha = re.sub(r"[^a-zA-Z]", "", word_text).lower()
        word_use_caret = len(syllables) <= 2 and (
            clean_alpha.startswith(("w", "y", "h", "m")) or word_text.endswith("!")
        )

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
                # Place '#' or '^' AFTER any trailing hyphen per RBN/Magma rule (e.g. 'cow-#', 'ard-^', 'ice#')
                syl_alpha = re.sub(r"^[^A-Za-z]+", "", syl_text).lower()
                use_syl_caret = word_use_caret or syl_alpha.startswith(("w", "y", "h", "m"))
                talkie_suffix = "^" if use_syl_caret else "#"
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
    padded = np.concatenate([[False], ~active, [False]])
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

    # Coalesce short adjacent acoustic shards (< 0.72s gap when at least one side is < 1.25s)
    # up to max_phrase_sec so breath-sized phrases never shatter into 100+ tiny shards
    if len(phrases) >= 2:
        coalesce_gap = max(float(min_rest_sec), 0.72)
        coalesced: List[Tuple[float, float]] = [phrases[0]]
        for p_s, p_e in phrases[1:]:
            prev_s, prev_e = coalesced[-1]
            gap_s = p_s - prev_e
            prev_dur = prev_e - prev_s
            cur_dur = p_e - p_s
            if (
                gap_s < coalesce_gap
                and (prev_dur < 1.25 or cur_dur < 1.25)
                and (p_e - prev_s) <= float(max_phrase_sec)
            ):
                coalesced[-1] = (prev_s, p_e)
            else:
                coalesced.append((p_s, p_e))
        phrases = coalesced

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
    clean_song_title = re.sub(r"^(?:B\d+(?:\.\d+)?\s+\d{1,2}\s*-\s*|B\d{1,2}-\s*)", "", song_title or "", flags=re.IGNORECASE).strip()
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
    """Extracts embedded USLT / SYLT / LYRICS text from an audio file via ffprobe (`-show_format -show_streams`)."""
    import json
    import shutil
    import subprocess
    import sys

    if not audio_path or not os.path.isfile(audio_path):
        return ""
    exe_name = "ffprobe.exe" if os.name == "nt" else "ffprobe"
    py_dir = os.path.dirname(os.path.abspath(sys.executable))
    home_dir = os.path.expanduser("~")
    meipass = getattr(sys, "_MEIPASS", None)
    cands = [
        os.environ.get("AUTOCHARTER_FFPROBE_EXE", "").strip(),
        os.path.join(str(meipass), "bin", exe_name) if meipass else "",
        os.path.join(str(meipass), exe_name) if meipass else "",
        os.path.join(py_dir, "_internal", "bin", exe_name),
        os.path.join(py_dir, "bin", exe_name),
        os.path.join(py_dir, "Library", "bin", exe_name),
        shutil.which("ffprobe") or "",
        os.path.join(home_dir, "miniconda3", "envs", "autocharter", "Library", "bin", exe_name),
        os.path.join(home_dir, "miniconda3", "Library", "bin", exe_name),
        r"C:\ffmpeg\bin\ffprobe.exe" if os.name == "nt" else "",
        r"C:\Program Files\ffmpeg\bin\ffprobe.exe" if os.name == "nt" else "",
    ]
    ffprobe_exe = next((c for c in cands if c and os.path.isfile(c)), None)

    if ffprobe_exe:
        try:
            extra_kw = {"creationflags": int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))} if os.name == "nt" else {}
            res = subprocess.run(
                [
                    ffprobe_exe,
                    "-v",
                    "quiet",
                    "-print_format",
                    "json",
                    "-show_format",
                    "-show_streams",
                    "-i",
                    audio_path,
                ],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15.0,
                check=False,
                **extra_kw,
            )
            if res.returncode == 0 and res.stdout:
                data = json.loads(res.stdout)
                tag_sources: list[dict] = []
                fmt_tags = (data.get("format") or {}).get("tags")
                if isinstance(fmt_tags, dict):
                    tag_sources.append(fmt_tags)
                for st_obj in (data.get("streams") or []):
                    if isinstance(st_obj, dict) and isinstance(st_obj.get("tags"), dict):
                        tag_sources.append(st_obj["tags"])
                for tags in tag_sources:
                    for k, v in tags.items():
                        kl = str(k).lower()
                        if v and ("lyric" in kl or "uslt" in kl or "sylt" in kl or kl == "©lyr"):
                            txt_v = str(v).strip()
                            if txt_v:
                                return txt_v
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
        with open(lyrics_path, "r", encoding="utf-8-sig", errors="ignore") as f:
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
_TORCH_IMPORT_LOCK = threading.Lock()
CTC_SAMPLE_RATE = 16000
CTC_HOP_SAMPLES = 320
CTC_FRAME_SEC = CTC_HOP_SAMPLES / float(CTC_SAMPLE_RATE)  # 0.020s (20 ms per CTC frame)


def _import_torch_and_torchaudio(need_torchaudio: bool = True):
    """
    Lazily import `torch` (and optionally `torchaudio`) safely even after `librosa.load()`.
    `librosa` registers uninitialized `importlib.util._LazyModule` entries (e.g. `resampy`,
    `samplerate`) in `sys.modules`; during `import torch`, PyTorch's `torch.library` calls
    `inspect.getmodule()`, which probes `__file__` on every `sys.modules` entry and crashes
    on legacy `resampy` (`pkg_resources` removed in modern `setuptools`). Temporarily shelving
    uninitialized `_LazyModule` entries around the first `torch` import prevents that crash.
    """
    import importlib.util
    import sys

    if "torch" in sys.modules and (not need_torchaudio or "torchaudio" in sys.modules):
        import torch

        if need_torchaudio:
            import torchaudio

            return torch, torchaudio
        return torch, None

    with _TORCH_IMPORT_LOCK:
        shelved = {}
        if "torch" not in sys.modules:
            for mod_name, mod_obj in list(sys.modules.items()):
                if isinstance(mod_obj, importlib.util._LazyModule):
                    shelved[mod_name] = sys.modules.pop(mod_name)
        try:
            import torch

            if need_torchaudio:
                import torchaudio

                return torch, torchaudio
            return torch, None
        finally:
            for mod_name, mod_obj in shelved.items():
                sys.modules.setdefault(mod_name, mod_obj)


def _get_mms_fa_bundle() -> Tuple[Optional[object], Optional[Dict[str, int]]]:
    """Lazy-loads and caches torchaudio.pipelines.MMS_FA model and character dictionary."""
    if "loaded" in _MMS_FA_CACHE:
        return _MMS_FA_CACHE.get("model"), _MMS_FA_CACHE.get("dict")  # type: ignore
    try:
        _, torchaudio = _import_torch_and_torchaudio(need_torchaudio=True)

        bundle = torchaudio.pipelines.MMS_FA
        model = bundle.get_model(with_star=False)
        model.eval()
        char_dict = dict(bundle.get_dict(star=None))
        _MMS_FA_CACHE["model"] = model
        _MMS_FA_CACHE["dict"] = char_dict
        _MMS_FA_CACHE["loaded"] = True
        return model, char_dict
    except ImportError:
        _MMS_FA_CACHE["model"] = None
        _MMS_FA_CACHE["dict"] = None
        _MMS_FA_CACHE["loaded"] = True
        return None, None
    except Exception:
        return None, None


_ORIG_GET_MMS_FA_BUNDLE = _get_mms_fa_bundle


def _get_mms_fa_char_dict() -> Optional[Dict[str, int]]:
    """
    Returns the MMS_FA character dictionary without allocating the 1.18 GB neural
    network weights on CPU when hitting/resampling a pre-cached `_mms_fa_emissions.npy`.
    """
    if _get_mms_fa_bundle is not _ORIG_GET_MMS_FA_BUNDLE:
        _, c_dict = _get_mms_fa_bundle()
        return c_dict
    if "dict" in _MMS_FA_CACHE and _MMS_FA_CACHE["dict"] is not None:
        return _MMS_FA_CACHE.get("dict")  # type: ignore
    try:
        _, torchaudio = _import_torch_and_torchaudio(need_torchaudio=True)

        char_dict = dict(torchaudio.pipelines.MMS_FA.get_dict(star=None))
        _MMS_FA_CACHE["dict"] = char_dict
        return char_dict
    except Exception:
        return None


def _compute_ctc_emissions_meta(
    y_audio: np.ndarray,
    sr: int,
    char_dict: Dict[str, int],
    model_id: str,
) -> dict:
    h_aud = hashlib.sha256()
    h_aud.update(f"sr={int(sr)};len={len(y_audio)};".encode("utf-8"))
    h_aud.update(np.ascontiguousarray(y_audio, dtype=np.float32).tobytes())
    return {
        "schema_version": 2,
        "audio_sha256": h_aud.hexdigest(),
        "preprocessing": {
            "orig_sr": int(sr),
            "target_sr": int(CTC_SAMPLE_RATE),
            "hop_samples": int(CTC_HOP_SAMPLES),
            "frame_sec": round(float(CTC_FRAME_SEC), 6),
            "chunk_sec": 30,
            "conv_lookahead": 80,
        },
        "model_id": str(model_id),
        "vocab": [[str(k), int(v)] for k, v in sorted(char_dict.items(), key=lambda kv: (kv[1], kv[0]))],
    }


def _resolve_active_mms_fa_model_id() -> str:
    if _get_mms_fa_bundle is not _ORIG_GET_MMS_FA_BUNDLE:
        try:
            m_obj, _ = _get_mms_fa_bundle()
            if m_obj is not None:
                return f"custom:{getattr(m_obj, '__module__', '')}.{getattr(m_obj, '__qualname__', getattr(m_obj, '__name__', type(m_obj).__name__))}"
        except Exception:
            pass
    return "torchaudio.pipelines.MMS_FA"


def _write_ctc_emissions_meta_atomic(meta_file: str, meta_dict: dict) -> None:
    tmp_meta = f"{meta_file}.{os.getpid()}.tmp"
    try:
        with open(tmp_meta, "w", encoding="utf-8") as mf:
            json.dump(meta_dict, mf, indent=2, sort_keys=True)
        os.replace(tmp_meta, meta_file)
    except Exception:
        if os.path.exists(tmp_meta):
            try:
                os.remove(tmp_meta)
            except Exception:
                pass


def _get_or_compute_ctc_emissions(
    y_audio: np.ndarray,
    sr: int = SR,
    stem_dir: Optional[str] = None,
    min_duration_sec: float = 15.0,
) -> Tuple[Optional[np.ndarray], Optional[Dict[str, int]]]:
    """
    Computes (or loads from `<stem_dir>/_mms_fa_emissions.npy` + `_mms_fa_emissions.meta.json`)
    the 20ms CTC character log-probability emissions using `torchaudio.pipelines.MMS_FA`.

    Cache Validation (`v5.6.3`):
      - Keys `_mms_fa_emissions.npy` by vocal audio SHA-256 fingerprint, preprocessing
        parameters, model identity, and exact character vocabulary via `_mms_fa_emissions.meta.json`.
      - Legacy/external Colab `.npy` files without `.meta.json` are accepted only when no vocal WAV
        in `stem_dir` is newer than the `.npy`, vocabulary width matches `len(char_dict)` exactly,
        and `duration_diff <= 0.50s` (resampling to `expected_frames` and writing `.meta.json` atomically).
    """
    if y_audio is None or len(y_audio) < int(sr * min_duration_sec):
        return None, None

    try:
        audio_duration = float(len(y_audio)) / float(sr)
        expected_frames = max(1, int(round(audio_duration / CTC_FRAME_SEC)))
        cache_file = (
            os.path.join(stem_dir, "_mms_fa_emissions.npy")
            if (stem_dir and os.path.isdir(stem_dir))
            else None
        )
        meta_file = f"{os.path.splitext(cache_file)[0]}.meta.json" if cache_file else None

        char_dict = _get_mms_fa_char_dict()
        active_model_id = _resolve_active_mms_fa_model_id()
        expected_meta = (
            _compute_ctc_emissions_meta(y_audio, sr, char_dict, active_model_id)
            if char_dict is not None
            else None
        )

        if cache_file and os.path.isfile(cache_file) and char_dict is not None and expected_meta is not None:
            try:
                meta_ok = False
                is_legacy_external = False
                if meta_file and os.path.isfile(meta_file):
                    with open(meta_file, "r", encoding="utf-8") as mf:
                        cached_meta = json.load(mf)
                    meta_ok = (
                        isinstance(cached_meta, dict)
                        and cached_meta.get("audio_sha256") == expected_meta["audio_sha256"]
                        and cached_meta.get("preprocessing") == expected_meta["preprocessing"]
                        and cached_meta.get("model_id") == expected_meta["model_id"]
                        and cached_meta.get("vocab") == expected_meta["vocab"]
                    )
                    if not meta_ok:
                        print(
                            "   ⚠️ Stale _mms_fa_emissions.npy invalidated "
                            "(vocal audio fingerprint, preprocessing, model, or vocabulary changed)"
                        )
                else:
                    npy_mtime = os.path.getmtime(cache_file)
                    newer_vox_wav = False
                    if stem_dir:
                        for v_name in ("vocals_lead.wav", "vocals.wav"):
                            vp = os.path.join(stem_dir, v_name)
                            if os.path.isfile(vp) and os.path.getmtime(vp) > npy_mtime + 0.01:
                                newer_vox_wav = True
                                break
                    if newer_vox_wav:
                        print("   ⚠️ Stale legacy _mms_fa_emissions.npy invalidated (vocal WAV modified)")
                    else:
                        meta_ok = True
                        is_legacy_external = True

                if meta_ok:
                    cached_em = np.load(cache_file)
                    if (
                        isinstance(cached_em, np.ndarray)
                        and cached_em.ndim == 2
                        and cached_em.shape[0] >= 2
                        and int(cached_em.shape[1]) == len(char_dict)
                        and bool(np.all(np.isfinite(cached_em)))
                    ):
                        src_n = int(cached_em.shape[0])
                        npy_duration = float(src_n) * CTC_FRAME_SEC
                        duration_diff = abs(npy_duration - audio_duration)
                        if duration_diff <= 0.50:
                            em_f32 = cached_em.astype(np.float32)
                            if src_n != expected_frames:
                                pos = np.linspace(0.0, float(src_n - 1), expected_frames, dtype=np.float64)
                                idx0 = np.floor(pos).astype(np.int64)
                                idx1 = np.minimum(idx0 + 1, src_n - 1)
                                alpha = (pos - idx0.astype(np.float64)).astype(np.float32)[:, np.newaxis]
                                resampled = (1.0 - alpha) * em_f32[idx0] + alpha * em_f32[idx1]
                                row_max = np.max(resampled, axis=1, keepdims=True)
                                log_sum_exp = row_max + np.log(
                                    np.sum(np.exp(resampled - row_max), axis=1, keepdims=True) + 1e-12
                                )
                                em_f32 = (resampled - log_sum_exp).astype(np.float32)
                                tmp_cache = f"{cache_file}.{os.getpid()}.tmp.npy"
                                try:
                                    np.save(tmp_cache, np.clip(em_f32, -65000.0, 65000.0).astype(np.float16))
                                    os.replace(tmp_cache, cache_file)
                                except Exception:
                                    if os.path.exists(tmp_cache):
                                        try:
                                            os.remove(tmp_cache)
                                        except Exception:
                                            pass
                                print(
                                    f"   🔄 Resampled cached _mms_fa_emissions.npy "
                                    f"({src_n} -> {expected_frames} frames; diff={npy_duration - audio_duration:+.3f}s <= 0.50s)"
                                )
                            if is_legacy_external and meta_file:
                                _write_ctc_emissions_meta_atomic(meta_file, expected_meta)
                            return em_f32, char_dict
                        print(
                            f"   ⚠️ Stale _mms_fa_emissions.npy invalidated "
                            f"({npy_duration:.2f}s vs audio {audio_duration:.2f}s; diff={npy_duration - audio_duration:+.3f}s > 0.50s)"
                        )
                    else:
                        print("   ⚠️ Corrupt/incompatible _mms_fa_emissions.npy invalidated; recomputing...")
            except Exception:
                print("   ⚠️ Unreadable _mms_fa_emissions.npy invalidated; recomputing...")

        model, char_dict = _get_mms_fa_bundle()
        if model is None or char_dict is None:
            return None, None
        final_meta = _compute_ctc_emissions_meta(y_audio, sr, char_dict, _resolve_active_mms_fa_model_id())

        torch, _ = _import_torch_and_torchaudio(need_torchaudio=False)

        y_16k = (
            librosa.resample(y_audio, orig_sr=sr, target_sr=CTC_SAMPLE_RATE)
            if sr != CTC_SAMPLE_RATE
            else y_audio
        )

        # Run MMS_FA in 30-second chunks with 80-sample wav2vec2 conv receptive-field lookahead
        # (400-sample kernel - 320-sample stride = 80 samples) so zero frames are dropped at chunk boundaries.
        chunk_samples = 30 * CTC_SAMPLE_RATE
        conv_lookahead = 80
        target_16k_len = max(400, expected_frames * CTC_HOP_SAMPLES + conv_lookahead)
        if len(y_16k) < target_16k_len:
            y_16k_pad = np.pad(y_16k, (0, target_16k_len - len(y_16k)), mode="constant")
        else:
            y_16k_pad = y_16k

        em_chunks: List[np.ndarray] = []
        req_dev = os.environ.get("AUTOCHARTER_DEVICE", "auto").strip().lower()
        use_cuda_mms = bool(
            req_dev not in ("cpu", "0", "false")
            and hasattr(torch, "cuda")
            and torch.cuda.is_available()
            and hasattr(model, "to")
        )
        run_device = "cuda" if use_cuda_mms else "cpu"
        if use_cuda_mms:
            try:
                model = model.to("cuda")  # type: ignore[attr-defined]
            except Exception:
                run_device = "cpu"
        with torch.inference_mode():
            for s0 in range(0, expected_frames * CTC_HOP_SAMPLES, chunk_samples):
                s1 = min(len(y_16k_pad), s0 + chunk_samples + conv_lookahead)
                seg = y_16k_pad[s0:s1]
                if len(seg) < 400:
                    seg = np.pad(seg, (0, 400 - len(seg)), mode="constant")
                wav_t = torch.from_numpy(np.ascontiguousarray(seg, dtype=np.float32)).unsqueeze(0)
                if run_device == "cuda":
                    try:
                        em_t, _ = model(wav_t.to("cuda"))  # type: ignore
                    except Exception:
                        run_device = "cpu"
                        if hasattr(model, "to"):
                            model = model.to("cpu")  # type: ignore[attr-defined]
                        em_t, _ = model(wav_t)  # type: ignore
                else:
                    em_t, _ = model(wav_t)  # type: ignore
                em_chunks.append(em_t[0].cpu().numpy().astype(np.float32))

        if not em_chunks:
            return None, None

        full_em = np.concatenate(em_chunks, axis=0)[:expected_frames]
        if cache_file:
            tmp_cache = f"{cache_file}.{os.getpid()}.tmp.npy"
            try:
                np.save(tmp_cache, np.clip(full_em, -65000.0, 65000.0).astype(np.float16))
                os.replace(tmp_cache, cache_file)
                if meta_file:
                    _write_ctc_emissions_meta_atomic(meta_file, final_meta)
            except Exception:
                if os.path.exists(tmp_cache):
                    try:
                        os.remove(tmp_cache)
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
        torch, torchaudio = _import_torch_and_torchaudio(need_torchaudio=True)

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

        s_end = max(s_start + 0.050, min(s_limit, s_ctc_end))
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
                    else:
                        s_end = s_limit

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

    if aligned_words and rms_env is not None and len(rms_env) > 0:
        aligned_words = snap_words_to_vocal_rising_edge(
            aligned_words, rms_env=rms_env, frame_sec=frame_sec
        )

    return aligned_words if aligned_words else None


def compute_true_voiced_singing_gate_20ms(
    y_vox: np.ndarray,
    sr: int = SR,
    n_ctc_frames: Optional[int] = None,
    active_rms_ratio: float = 0.18,
    min_vband_ratio: float = 0.40,
) -> Tuple[np.ndarray, float, np.ndarray]:
    """
    Computes a 20ms frame-level True Voiced Singing Gate on `vocals.wav` combining:
      1. Local RMS energy >= 18% of the 75th-percentile active vocal RMS, and
      2. Vocal-band (200-3500 Hz) energy ratio vs. full-band energy (rejecting
         sub-bass thumps, acoustic guitar pick clicks, and unvoiced inhale breath noise).

    Returns `(vocal_gate_20ms, first_voiced_sec, rms_total_20ms)`.
    """
    if y_vox is None or len(y_vox) == 0:
        empty_len = max(0, int(n_ctc_frames or 0))
        return np.zeros(empty_len, dtype=bool), 0.0, np.zeros(empty_len, dtype=np.float32)

    hop_20ms = max(1, int(round(CTC_FRAME_SEC * float(sr))))
    win_20ms = max(hop_20ms * 2, 1024)
    rms_total = librosa.feature.rms(y=y_vox, frame_length=win_20ms, hop_length=hop_20ms)[0].astype(np.float32)

    nyq_guard = min(3500.0, 0.45 * float(sr))
    if nyq_guard > 240.0:
        y_vband = _bandpass_filter(y_vox, sr, low_hz=200.0, high_hz=nyq_guard)
        rms_vband = librosa.feature.rms(y=y_vband, frame_length=win_20ms, hop_length=hop_20ms)[0].astype(np.float32)
    else:
        rms_vband = rms_total.copy()

    if n_ctc_frames is not None and n_ctc_frames > 0:
        if len(rms_total) > n_ctc_frames:
            rms_total = rms_total[:n_ctc_frames]
            rms_vband = rms_vband[:n_ctc_frames]
        elif len(rms_total) < n_ctc_frames:
            pad_n = n_ctc_frames - len(rms_total)
            rms_total = np.pad(rms_total, (0, pad_n), mode="edge")
            rms_vband = np.pad(rms_vband, (0, pad_n), mode="edge")

    if len(rms_total) == 0:
        return np.zeros(0, dtype=bool), 0.0, rms_total

    peak_rms = float(np.max(rms_total))
    if peak_rms <= 1e-6:
        return np.zeros(len(rms_total), dtype=bool), 0.0, rms_total

    active_pool = rms_total[rms_total > max(0.0020, 0.05 * peak_rms)]
    p75_active_rms = float(np.percentile(active_pool, 75)) if len(active_pool) > 0 else peak_rms
    rms_gate_thr = max(0.0018, float(active_rms_ratio) * p75_active_rms)

    vband_energy_ratio = (rms_vband.astype(np.float64) ** 2) / (rms_total.astype(np.float64) ** 2 + 1e-10)
    vocal_gate = (
        (rms_total >= rms_gate_thr)
        & (rms_vband >= 0.75 * rms_gate_thr)
        & (vband_energy_ratio >= float(min_vband_ratio))
    )

    # Identify first_voiced_sec: require sustained voiced singing confirmation so brief
    # pre-vocal inhale breaths or isolated guitar pick transients do not unlock the intro early.
    first_idx: Optional[int] = None
    n_f = len(vocal_gate)
    strong_vband_thr = max(rms_gate_thr, 0.28 * p75_active_rms)
    for t_i in range(n_f):
        if not vocal_gate[t_i]:
            continue
        c_hi = min(n_f, t_i + 6)   # 120ms unbroken voiced onset (rejects brief inhale breaths)
        w_hi = min(n_f, t_i + 12)  # 240ms confirmation window
        if np.all(vocal_gate[t_i:c_hi]) and int(np.sum(vocal_gate[t_i:w_hi])) >= min(8, max(1, w_hi - t_i)):
            if float(np.max(rms_vband[t_i:w_hi])) >= strong_vband_thr:
                first_idx = t_i
                break

    if first_idx is None:
        for t_i in range(n_f):
            if not vocal_gate[t_i]:
                continue
            w_hi = min(n_f, t_i + 6)
            if int(np.sum(vocal_gate[t_i:w_hi])) >= min(4, max(1, w_hi - t_i)):
                first_idx = t_i
                break

    if first_idx is None:
        nz_idx = np.where(vocal_gate)[0]
        first_idx = int(nz_idx[0]) if len(nz_idx) > 0 else 0

    first_voiced_sec = float(first_idx) * CTC_FRAME_SEC
    return vocal_gate.astype(bool), first_voiced_sec, rms_total


def mask_ctc_emissions_with_vocal_gate(
    ctc_emissions: np.ndarray,
    vocal_gate: np.ndarray,
    first_voiced_sec: float,
    pre_onset_pad_sec: float = 0.05,
    min_gap_sec: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Forces the CTC blank token (`-` / index 0) log-probability to `0.0` and all non-blank
    character log-probabilities (`1..V-1`) to `-10.0` on:
      1. All frames prior to `first_voiced_sec - pre_onset_pad_sec` (`0.05s`), and
      2. All frames inside any sustained instrumental gap (`>= min_gap_sec` = `1.0s`
         consecutively below `vocal_gate`).

    Returns `(masked_emissions, force_blank_mask)`.
    """
    if ctc_emissions is None or ctc_emissions.ndim != 2 or ctc_emissions.shape[0] == 0:
        return ctc_emissions, np.zeros(0, dtype=bool)

    T = int(ctc_emissions.shape[0])
    if vocal_gate is None or len(vocal_gate) == 0:
        gate = np.ones(T, dtype=bool)
    elif len(vocal_gate) >= T:
        gate = vocal_gate[:T].astype(bool)
    else:
        gate = np.pad(vocal_gate.astype(bool), (0, T - len(vocal_gate)), mode="edge")

    force_blank = np.zeros(T, dtype=bool)
    cutoff_sec = max(0.0, float(first_voiced_sec) - float(pre_onset_pad_sec))
    cutoff_frame = min(T, max(0, int(np.floor(cutoff_sec / CTC_FRAME_SEC))))
    if cutoff_frame > 0:
        force_blank[:cutoff_frame] = True

    min_gap_frames = max(1, int(round(float(min_gap_sec) / CTC_FRAME_SEC)))
    inactive = ~gate
    padded = np.concatenate([[False], inactive, [False]])
    g_starts = np.where(padded[1:] & ~padded[:-1])[0]
    g_ends = np.where(~padded[1:] & padded[:-1])[0]
    for g0, g1 in zip(g_starts, g_ends):
        if (int(g1) - int(g0)) >= min_gap_frames:
            force_blank[int(g0) : int(g1)] = True

    masked = np.array(ctc_emissions, dtype=np.float32, copy=True)
    if np.any(force_blank):
        masked[force_blank, 0] = 0.0
        masked[force_blank, 1:] = -10.0

    return masked, force_blank


def snap_words_to_vocal_rising_edge(
    words: List[TimedWord],
    rms_env: Optional[np.ndarray],
    frame_sec: float,
    min_pre_attack_sec: float = 0.080,
    rising_edge_ratio: float = 0.25,
) -> List[TimedWord]:
    """
    Word Onset Rising-Edge Snap:
    If a CTC-aligned word's start timestamp lands in a low-energy pre-attack tail
    (`> 80 ms` before the local vocal RMS rising edge at `25%` of local peak RMS),
    snaps the word's start timestamp (and leading syllable span) forward to the
    actual vocal attack rising edge prior to MIDI grid quantization.
    """
    if not words or rms_env is None or len(rms_env) == 0 or frame_sec <= 0.0:
        return words

    n_rms = len(rms_env)
    for i, w in enumerate(words):
        w_start = float(w.start_sec)
        w_end = float(w.end_sec)
        if w_end <= w_start:
            continue

        first_syl_end = (
            float(w.syllable_spans[0][2])
            if (w.syllable_spans and len(w.syllable_spans) > 0)
            else w_end
        )
        f0 = max(0, min(n_rms - 1, int(np.floor(w_start / frame_sec))))
        f1 = max(f0 + 1, min(n_rms, int(np.ceil(first_syl_end / frame_sec)) + 1))

        # If the word onset sits in a deep pre-attack silence valley (< 10% of full-word peak)
        # or the first syllable window was placed completely in near-silence, inspect up to w_end.
        f1_word = max(f1, min(n_rms, int(np.ceil(w_end / frame_sec)) + 1))
        peak_word = float(np.max(rms_env[f0:f1_word]))
        peak_initial = float(np.max(rms_env[f0:f1]))
        if (peak_word > 1e-5 and float(rms_env[f0]) < 0.10 * peak_word) or peak_initial < 0.012:
            f1 = f1_word

        seg_rms = rms_env[f0:f1]
        if len(seg_rms) < 2:
            continue
        local_peak = float(np.max(seg_rms))
        if local_peak <= 1e-5:
            continue

        edge_thr = float(rising_edge_ratio) * local_peak
        if float(seg_rms[0]) >= edge_thr:
            continue

        pk_rel = int(np.argmax(seg_rms))
        edge_sec: Optional[float] = None
        for rel_k in range(1, pk_rel + 1):
            r_curr = float(seg_rms[rel_k])
            if r_curr >= edge_thr:
                r_prev = float(seg_rms[rel_k - 1])
                frac = (
                    (edge_thr - r_prev) / max(1e-9, r_curr - r_prev)
                    if r_curr > r_prev
                    else 0.0
                )
                edge_sec = (float(f0 + rel_k - 1) + float(np.clip(frac, 0.0, 1.0))) * float(frame_sec)
                break

        if edge_sec is None or (edge_sec - w_start) <= float(min_pre_attack_sec):
            continue

        n_syls_w = len(w.syllable_spans) if w.syllable_spans else 1
        min_w_dur = 0.042 * float(n_syls_w)
        if i + 1 < len(words):
            strict_next_bound = float(words[i + 1].start_sec) - 0.012
            if strict_next_bound <= w_start + min_w_dur:
                continue
            eff_w_end = min(w_end, strict_next_bound)
        else:
            eff_w_end = w_end

        new_start = min(edge_sec, max(w_start, eff_w_end - min_w_dur))
        if new_start <= w_start + 1e-4:
            continue

        w.start_sec = new_start
        w.end_sec = eff_w_end
        if w.syllable_spans:
            cur_s = new_start
            rem_syls = len(w.syllable_spans)
            new_spans: List[Tuple[str, float, float]] = []
            for s_idx, (s_txt, orig_ss, orig_se) in enumerate(w.syllable_spans):
                rem_after = rem_syls - 1 - s_idx
                max_this_s = max(cur_s, w.end_sec - 0.040 * float(rem_after) - 0.038)
                ss = new_start if s_idx == 0 else min(max(cur_s, float(orig_ss)), max_this_s)
                max_this_e = max(ss + 0.038, w.end_sec - 0.040 * float(rem_after))
                se = (
                    max(ss + 0.038, w.end_sec)
                    if s_idx == rem_syls - 1
                    else min(max(ss + 0.038, float(orig_se)), max_this_e)
                )
                new_spans.append((s_txt, ss, se))
                cur_s = se + 0.002
            w.syllable_spans = new_spans
            w.start_sec = new_spans[0][1]
            w.end_sec = new_spans[-1][2]

    return words


def _align_plain_lines_globally_with_ctc(
    plain_lines: List[Tuple[str, str, Optional[str]]],
    masked_ctc_emissions: np.ndarray,
    force_blank_mask: Optional[np.ndarray],
    char_dict: Dict[str, int],
    rms_env: Optional[np.ndarray],
    onset_env: np.ndarray,
    frame_sec: float,
    formatter: LyricFormatter,
    first_voiced_sec: float = 0.0,
) -> Optional[Tuple[List[TimedWord], List[TimedWord], List[Tuple[float, str]]]]:
    """
    Global Full-Song Tier 2 (.txt) CTC Forced Aligner:
    Aligns all plain-text lyric lines simultaneously across the vocal-gated full-song
    `masked_ctc_emissions` via `torchaudio.functional.forced_align`, preventing mid-line
    breath pauses from causing heuristic phrase-island drift across verses.
    """
    if (
        not plain_lines
        or masked_ctc_emissions is None
        or masked_ctc_emissions.ndim != 2
        or len(masked_ctc_emissions) == 0
        or not char_dict
    ):
        return None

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

    # Build global flat character target stream across all lines
    # Each line entry: (line_idx, is_backing_only, sec_tag, sim_back_txt, word_syl_entries)
    line_records: List[
        Tuple[
            int,
            bool,
            Optional[str],
            str,
            List[Tuple[str, List[Tuple[str, List[int]]]]],
        ]
    ] = []
    flat_ids: List[int] = []

    for line_idx, (lead_txt, back_txt, sec_tag) in enumerate(plain_lines):
        primary_txt = lead_txt.strip() if lead_txt and lead_txt.strip() else ""
        is_backing_only = False
        sim_back_txt = back_txt.strip() if back_txt and back_txt.strip() else ""
        if not primary_txt and sim_back_txt:
            primary_txt = sim_back_txt
            sim_back_txt = ""
            is_backing_only = True
        if not primary_txt:
            continue

        words = [w for w in primary_txt.split() if w.strip()]
        word_syl_entries: List[Tuple[str, List[Tuple[str, List[int]]]]] = []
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

        if word_syl_entries:
            line_records.append((line_idx, is_backing_only, sec_tag, sim_back_txt, word_syl_entries))

    if not flat_ids or not line_records:
        return None

    c_f0 = max(
        0,
        min(
            len(masked_ctc_emissions) - 1,
            int(np.floor(max(0.0, float(first_voiced_sec) - 0.05) / CTC_FRAME_SEC)),
        ),
    )
    em_slice = masked_ctc_emissions[c_f0:]
    if em_slice.shape[0] <= len(flat_ids) * 2:
        return None

    try:
        torch, torchaudio = _import_torch_and_torchaudio(need_torchaudio=True)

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

    total_audio_sec = float(len(masked_ctc_emissions)) * CTC_FRAME_SEC
    min_vocal_sec = FIRST_VOCAL_MIN_SEC if total_audio_sec > 5.0 else 0.0
    base_sec = float(c_f0) * CTC_FRAME_SEC

    # Unpack global syllable spans: [rec_idx, w_idx, s_txt, s_start, s_ctc_end]
    flat_syls: List[List[object]] = []
    cur_tok = 0
    for rec_idx, (_, _, _, _, word_syl_entries) in enumerate(line_records):
        for w_idx, (_, s_list) in enumerate(word_syl_entries):
            for s_txt, c_ids in s_list:
                n_c = len(c_ids)
                s_start = max(
                    min_vocal_sec,
                    base_sec + float(token_spans[cur_tok].start) * CTC_FRAME_SEC,
                )
                s_ctc_end = min(
                    total_audio_sec,
                    base_sec + float(token_spans[cur_tok + n_c - 1].end) * CTC_FRAME_SEC,
                )
                flat_syls.append([rec_idx, w_idx, s_txt, s_start, max(s_start + 0.040, s_ctc_end)])
                cur_tok += n_c

    if not flat_syls:
        return None

    # Enforce monotonic starts, masked instrumental-gap barriers, and 0.22 * peak_rms tail clamping
    M = len(flat_syls)
    for m in range(M):
        rec_curr = int(flat_syls[m][0])  # type: ignore
        s_start = float(flat_syls[m][3])  # type: ignore
        s_ctc_end = float(flat_syls[m][4])  # type: ignore

        if m > 0:
            prev_end = float(flat_syls[m - 1][4])  # type: ignore
            if s_start < prev_end + 0.012:
                prev_start = float(flat_syls[m - 1][3])  # type: ignore
                s_start = max(s_start, prev_start + 0.050)
                flat_syls[m - 1][4] = max(prev_start + 0.038, s_start - 0.012)
                flat_syls[m][3] = s_start
                s_ctc_end = max(s_ctc_end, s_start + 0.040)

        if m + 1 < M:
            rec_next = int(flat_syls[m + 1][0])  # type: ignore
            next_start = float(flat_syls[m + 1][3])  # type: ignore
            if rec_next == rec_curr:
                next_cap = min(next_start - 0.015, max(s_ctc_end, s_start) + 1.15)
            else:
                next_cap = min(next_start - 0.045, max(s_ctc_end, s_start) + 1.80)
        else:
            next_cap = min(total_audio_sec, max(s_ctc_end, s_start) + 1.80)

        # Never let a syllable sustain into a masked >= 1.0s instrumental gap
        if force_blank_mask is not None and len(force_blank_mask) > 0 and next_cap > s_ctc_end:
            fb_lo = max(0, min(len(force_blank_mask), int(np.ceil(s_ctc_end / CTC_FRAME_SEC))))
            fb_hi = max(fb_lo, min(len(force_blank_mask), int(np.ceil(next_cap / CTC_FRAME_SEC))))
            if fb_hi > fb_lo and np.any(force_blank_mask[fb_lo:fb_hi]):
                first_fb = fb_lo + int(np.argmax(force_blank_mask[fb_lo:fb_hi]))
                next_cap = min(next_cap, float(first_fb) * CTC_FRAME_SEC)

        s_limit = max(s_start + 0.045, next_cap)
        s_end = s_limit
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
                            s_end = max(s_start + 0.045, min(s_limit, max(s_ctc_end, clamped_e)))
                            break

        flat_syls[m][4] = max(s_start + 0.045, min(s_limit, s_end))

    # Group syllables by (rec_idx, w_idx) -> build TimedWords and phrase IDs
    syls_by_rec_w: Dict[Tuple[int, int], List[Tuple[str, float, float]]] = {}
    for rec_obj, w_obj, stxt_obj, ss_obj, se_obj in flat_syls:
        syls_by_rec_w.setdefault((int(rec_obj), int(w_obj)), []).append(  # type: ignore
            (str(stxt_obj), float(ss_obj), float(se_obj))  # type: ignore
        )

    lead_words: List[TimedWord] = []
    backing_words: List[TimedWord] = []
    section_markers: List[Tuple[float, str]] = []
    cur_pid = 0

    for rec_idx, (_line_idx, is_backing_only, sec_tag, sim_back_txt, word_syl_entries) in enumerate(line_records):
        rec_words: List[TimedWord] = []
        total_rec_syls = 0
        for w_idx, (w_text, _) in enumerate(word_syl_entries):
            w_syls = syls_by_rec_w.get((rec_idx, w_idx), [])
            if not w_syls:
                continue
            total_rec_syls += len(w_syls)
            rec_words.append(
                TimedWord(
                    text=w_text,
                    start_sec=w_syls[0][1],
                    end_sec=w_syls[-1][2],
                    phrase_id=cur_pid,
                    syllable_spans=w_syls,
                )
            )
        if not rec_words:
            continue

        line_start_sec = rec_words[0].start_sec
        line_end_sec = rec_words[-1].end_sec

        # Guard against trailing/leading consonant hops across a masked >= 1.0s instrumental gap
        if force_blank_mask is not None and len(force_blank_mask) > 0 and line_end_sec > line_start_sec + 1.0:
            lf0 = max(0, min(len(force_blank_mask), int(np.ceil(line_start_sec / CTC_FRAME_SEC))))
            lf1 = max(lf0, min(len(force_blank_mask), int(np.floor(line_end_sec / CTC_FRAME_SEC))))
            if lf1 > lf0 and np.any(force_blank_mask[lf0:lf1]):
                sub_fb = force_blank_mask[lf0:lf1]
                first_gap_f = lf0 + int(np.argmax(sub_fb))
                last_gap_f = lf1 - 1 - int(np.argmax(sub_fb[::-1]))
                gap_start_sec = float(first_gap_f) * CTC_FRAME_SEC
                gap_end_sec = float(last_gap_f + 1) * CTC_FRAME_SEC
                med_w_sec = float(np.median([0.5 * (w.start_sec + w.end_sec) for w in rec_words]))
                raw_line_txt = " ".join(w_t for (w_t, _) in word_syl_entries)
                prev_word_floor = (
                    (backing_words[-1].end_sec + 0.025)
                    if (is_backing_only and backing_words)
                    else ((lead_words[-1].end_sec + 0.025) if (not is_backing_only and lead_words) else min_vocal_sec)
                )
                realigned: Optional[List[TimedWord]] = None
                if med_w_sec <= gap_start_sec and gap_start_sec >= line_start_sec + 0.45:
                    realigned = _align_line_words_to_acoustic_window(
                        raw_line_txt,
                        max(min_vocal_sec, prev_word_floor, line_start_sec - 0.04),
                        gap_start_sec + 0.04,
                        cur_pid,
                        onset_env,
                        frame_sec,
                        formatter,
                        rms_env=rms_env,
                        ctc_emissions=masked_ctc_emissions,
                        char_dict=char_dict,
                    )
                elif med_w_sec >= gap_end_sec and line_end_sec >= gap_end_sec + 0.45:
                    realigned = _align_line_words_to_acoustic_window(
                        raw_line_txt,
                        max(min_vocal_sec, prev_word_floor, gap_end_sec - 0.04),
                        line_end_sec + 0.10,
                        cur_pid,
                        onset_env,
                        frame_sec,
                        formatter,
                        rms_env=rms_env,
                        ctc_emissions=masked_ctc_emissions,
                        char_dict=char_dict,
                    )
                if realigned:
                    rec_words = realigned
                    line_start_sec = rec_words[0].start_sec
                    line_end_sec = rec_words[-1].end_sec

        if sec_tag:
            section_markers.append((line_start_sec, sec_tag))

        # Split extra-long lines (>= 15 syllables and >= 4.5s) at the largest internal breath pause
        used_two_pids = False
        if not is_backing_only and total_rec_syls >= 15 and (line_end_sec - line_start_sec) >= 4.5 and len(rec_words) >= 4:
            lo_k = max(1, len(rec_words) // 4)
            hi_k = min(len(rec_words) - 1, (3 * len(rec_words)) // 4 + 1)
            best_k = -1
            best_gap = -1.0
            for k in range(lo_k, hi_k):
                gap_k = rec_words[k].start_sec - rec_words[k - 1].end_sec
                if gap_k > best_gap:
                    best_gap = gap_k
                    best_k = k
            if best_k > 0 and best_gap >= 0.18:
                for w_sub in rec_words[best_k:]:
                    w_sub.phrase_id = cur_pid + 1
                used_two_pids = True

        if is_backing_only:
            backing_words.extend(rec_words)
        else:
            lead_words.extend(rec_words)
            if sim_back_txt:
                backing_words.extend(
                    _align_line_words_to_acoustic_window(
                        sim_back_txt,
                        line_start_sec,
                        max(line_start_sec + 0.35, line_end_sec),
                        cur_pid,
                        onset_env,
                        frame_sec,
                        formatter,
                        rms_env=rms_env,
                        ctc_emissions=masked_ctc_emissions,
                        char_dict=char_dict,
                    )
                )

        cur_pid += 2 if used_two_pids else 1

    for w_seq in (lead_words, backing_words):
        for k_w in range(1, len(w_seq)):
            prev_w = w_seq[k_w - 1]
            curr_w = w_seq[k_w]
            if curr_w.start_sec < prev_w.end_sec + 0.012:
                # Trim previous word's tail first; if still overlapping, shift current word forward
                clamped_prev_e = max(prev_w.start_sec + 0.038, curr_w.start_sec - 0.012)
                if clamped_prev_e < prev_w.end_sec:
                    prev_w.end_sec = clamped_prev_e
                    if prev_w.syllable_spans:
                        ls_txt, ls_s, _ = prev_w.syllable_spans[-1]
                        prev_w.syllable_spans[-1] = (ls_txt, min(ls_s, clamped_prev_e - 0.030), clamped_prev_e)
                if curr_w.start_sec < prev_w.end_sec + 0.012:
                    shifted_s = prev_w.end_sec + 0.012
                    curr_w.start_sec = shifted_s
                    curr_w.end_sec = max(curr_w.end_sec, shifted_s + 0.042)
                    if curr_w.syllable_spans:
                        fs_txt, _, fs_e = curr_w.syllable_spans[0]
                        curr_w.syllable_spans[0] = (fs_txt, shifted_s, max(fs_e, shifted_s + 0.038))
                        curr_w.end_sec = max(curr_w.end_sec, curr_w.syllable_spans[-1][2])

    if lead_words and rms_env is not None and len(rms_env) > 0:
        lead_words = snap_words_to_vocal_rising_edge(lead_words, rms_env=rms_env, frame_sec=frame_sec)
    if backing_words and rms_env is not None and len(rms_env) > 0:
        backing_words = snap_words_to_vocal_rising_edge(backing_words, rms_env=rms_env, frame_sec=frame_sec)

    return lead_words, backing_words, section_markers


def detect_lrc_vocal_desync(
    lrc_lines: List[Tuple[float, Optional[float], str, str]],
    rms_full: np.ndarray,
    frame_sec: float,
    phrase_spans: List[Tuple[float, float]],
    ctc_emissions: Optional[np.ndarray] = None,
    lyrics_guard: str = "",
    max_fail_ratio: float = 0.25,
    max_onset_drift_sec: float = 1.20,
    char_dict: Optional[Dict[str, int]] = None,
    y_vox: Optional[np.ndarray] = None,
    sr: int = SR,
    formatter: Optional[LyricFormatter] = None,
    min_ctc_score_gain: float = 0.90,
    min_ctc_global_score: float = -3.50,
    min_ctc_median_shift_sec: float = 0.60,
) -> dict:
    """
    Upgrade 6 (v5.4.4): Stage 5 Acoustic Vocal-Activity vs. LRC Timestamp Desync Guard.
    Measures what fraction of Tier 1 `.lrc` lines overlap silent vocal frames or drift
    > `max_onset_drift_sec` (1.2s) from actual vocal phrase onsets in `vocals.wav`
    (and `_mms_fa_emissions.npy` CTC non-blank probability when available), and compares
    Tier 1 windowed CTC phonetic fit against Tier 2 global CTC alignment when `char_dict`
    is provided.
    """
    total_lines = len(lrc_lines)
    guard_mode = str(lyrics_guard or "").strip().lower()
    if guard_mode in ("trust_lrc", "off", "disable"):
        return {
            "desynced": False,
            "fail_ratio": 0.0,
            "failed_lines": 0,
            "total_lines": total_lines,
            "reason": f"lyrics_guard={guard_mode}",
        }
    if guard_mode == "strict_audio_align" and total_lines > 0:
        return {
            "desynced": True,
            "fail_ratio": 1.0,
            "failed_lines": total_lines,
            "total_lines": total_lines,
            "reason": "lyrics_guard=strict_audio_align",
        }

    if total_lines == 0 or (len(rms_full) == 0 and ctc_emissions is None):
        return {
            "desynced": False,
            "fail_ratio": 0.0,
            "failed_lines": 0,
            "total_lines": total_lines,
            "reason": "no_audio_or_lines",
        }

    eff_frame_sec = max(1e-4, float(frame_sec))
    if len(rms_full) > 0:
        nz = rms_full[rms_full > 0.0010]
        p90 = float(np.percentile(nz, 90)) if len(nz) > 0 else 0.0
        rms_thr = max(0.0020, 0.14 * p90)
        vocal_active = (rms_full >= rms_thr).astype(bool)
    else:
        rms_thr = 0.0020
        vocal_active = np.zeros(0, dtype=bool)

    if ctc_emissions is not None and getattr(ctc_emissions, "ndim", 0) == 2 and ctc_emissions.shape[0] > 0:
        ctc_frame_sec = float(CTC_HOP_SAMPLES) / float(CTC_SAMPLE_RATE)
        blank_logp = np.clip(ctc_emissions[:, 0].astype(np.float64), -30.0, 0.0)
        non_blank_prob = 1.0 - np.clip(np.exp(blank_logp), 0.0, 1.0)
        ctc_active = non_blank_prob >= 0.14
        if len(vocal_active) > 0:
            ctc_idx = np.clip(
                np.round(np.arange(len(vocal_active)) * (eff_frame_sec / ctc_frame_sec)).astype(int),
                0,
                len(ctc_active) - 1,
            )
            vocal_active = vocal_active | ((rms_full >= 0.45 * rms_thr) & ctc_active[ctc_idx])
        else:
            vocal_active = ctc_active
            eff_frame_sec = ctc_frame_sec

    n_frames = len(vocal_active)
    if n_frames == 0:
        return {
            "desynced": False,
            "fail_ratio": 0.0,
            "failed_lines": 0,
            "total_lines": total_lines,
            "reason": "empty_activity_envelope",
        }

    # Collect active vocal spans & phrase onsets for drift check
    active_spans: List[Tuple[float, float]] = list(phrase_spans) if phrase_spans else []
    padded = np.concatenate([[False], vocal_active, [False]])
    s_idxs = np.where(padded[1:] & ~padded[:-1])[0]
    e_idxs = np.where(~padded[1:] & padded[:-1])[0]
    for s_i, e_i in zip(s_idxs, e_idxs):
        if (e_i - s_i) * eff_frame_sec >= 0.12:
            active_spans.append((float(s_i) * eff_frame_sec, float(e_i) * eff_frame_sec))

    onset_anchors = sorted({float(s0) for s0, _ in active_spans})
    failed_lines = 0
    for idx, (t_start_raw, explicit_end, _lead_txt, _back_txt) in enumerate(lrc_lines):
        t0 = max(0.0, float(t_start_raw))
        if explicit_end is not None and float(explicit_end) > t0:
            next_t = float(explicit_end)
        elif idx + 1 < total_lines:
            next_t = max(t0 + 0.45, float(lrc_lines[idx + 1][0]))
        else:
            next_t = t0 + 3.50
        win_end = min(max(t0 + 0.45, next_t - 0.05), t0 + 3.50)

        f0 = max(0, min(n_frames - 1, int(round(max(0.0, t0 - 0.15) / eff_frame_sec))))
        f1 = max(f0 + 1, min(n_frames, int(round(win_end / eff_frame_sec))))
        overlap_frac = float(np.mean(vocal_active[f0:f1])) if f1 > f0 else 0.0

        in_active_span = any((s0 - 0.35) <= t0 <= (s1 + 0.25) for s0, s1 in active_spans)
        nearest_onset_drift = (
            min(abs(t0 - anc) for anc in onset_anchors) if onset_anchors else float("inf")
        )

        # Fail if line window is mostly silent OR line start lands outside active singing and > 1.2s from any phrase onset
        if overlap_frac < 0.12 or (not in_active_span and nearest_onset_drift > max_onset_drift_sec):
            failed_lines += 1

    fail_ratio = float(failed_lines) / float(max(1, total_lines))
    is_desynced = fail_ratio > float(max_fail_ratio)
    reason = (
        f"{failed_lines}/{total_lines} ({fail_ratio:.0%}) LRC lines failed vocal activity/onset alignment"
        if is_desynced
        else "ok"
    )
    ctc_diag: Dict[str, float] = {}

    if (
        not is_desynced
        and ctc_emissions is not None
        and getattr(ctc_emissions, "ndim", 0) == 2
        and ctc_emissions.shape[0] > 0
        and char_dict
        and total_lines >= 3
    ):
        try:
            eff_fmt = formatter if formatter is not None else LyricFormatter()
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
            valid_lines: List[Tuple[int, Tuple[float, Optional[float], str, str], List[int], int]] = []
            for orig_i, lrc_item in enumerate(lrc_lines):
                primary_txt = (lrc_item[2] or lrc_item[3] or "").strip()
                if not primary_txt:
                    continue
                words = [w for w in primary_txt.split() if w.strip()]
                line_ids: List[int] = []
                n_syls = 0
                for w_idx, w in enumerate(words):
                    syls = eff_fmt.clean_and_syllabify_word(w, is_phrase_start=(w_idx == 0))
                    if not syls:
                        continue
                    for s_txt in syls:
                        norm_s = s_txt.lower()
                        for dg, d_word in digit_map.items():
                            norm_s = norm_s.replace(dg, d_word)
                        c_ids = [char_dict[c] for c in norm_s if c in char_dict and c not in ("-", "*")]
                        if not c_ids and "a" in char_dict:
                            c_ids = [char_dict["a"]]
                        if c_ids:
                            line_ids.extend(c_ids)
                            n_syls += 1
                if len(line_ids) >= 2:
                    valid_lines.append((orig_i, lrc_item, line_ids, n_syls))

            if len(valid_lines) >= 3:
                torch, torchaudio = _import_torch_and_torchaudio(need_torchaudio=True)
                total_em_sec = float(len(ctc_emissions)) * CTC_FRAME_SEC
                min_v_sec = FIRST_VOCAL_MIN_SEC if total_em_sec > 5.0 else 0.0

                t1_token_scores: List[float] = []
                t1_starts: List[float] = []
                scorable_line_flags: List[bool] = []
                for orig_i, (t_start_raw, explicit_end, _lead_txt, _back_txt), ids, n_syls in valid_lines:
                    t_start = max(min_v_sec, float(t_start_raw))
                    is_last = (orig_i + 1) >= total_lines
                    if explicit_end is not None and float(explicit_end) > t_start:
                        nxt = float(explicit_end)
                    elif orig_i + 1 < total_lines:
                        nxt_cand = next(
                            (
                                float(lrc_lines[k_i][0])
                                for k_i in range(orig_i + 1, total_lines)
                                if float(lrc_lines[k_i][0]) > t_start + 0.35
                            ),
                            None,
                        )
                        nxt = nxt_cand if nxt_cand is not None else max(t_start + 3.0, min(total_em_sec, t_start + 12.0))
                    else:
                        nxt = max(t_start + 4.0, min(total_em_sec, t_start + 16.0))
                    dyn_cap = max(
                        14.5 if is_last else 9.8,
                        (1.20 if is_last else 0.70) * float(max(1, n_syls)),
                    )
                    win_end = min(t_start + dyn_cap, max(t_start + 0.35, nxt - 0.08))
                    f0 = max(0, min(len(ctc_emissions) - 1, int(round(t_start / CTC_FRAME_SEC))))
                    f1 = min(len(ctc_emissions), max(f0 + 2, int(round(win_end / CTC_FRAME_SEC))))
                    min_ctc_frames = len(ids) + sum(1 for a, b in zip(ids, ids[1:]) if a == b)
                    if (f1 - f0) < min_ctc_frames:
                        scorable_line_flags.append(False)
                        continue
                    em_slice = ctc_emissions[f0:f1]
                    em_t = torch.from_numpy(np.ascontiguousarray(em_slice, dtype=np.float32)).unsqueeze(0)
                    tg_t = torch.tensor([ids], dtype=torch.int32)
                    al_t, sc_t = torchaudio.functional.forced_align(em_t, tg_t, blank=0)
                    sp_t = torchaudio.functional.merge_tokens(al_t[0], sc_t[0])
                    if len(sp_t) == len(ids):
                        scorable_line_flags.append(True)
                        t1_token_scores.extend(float(sp.score) for sp in sp_t)
                        t1_starts.append(
                            float(f0) * CTC_FRAME_SEC + float(sp_t[0].start) * CTC_FRAME_SEC
                        )
                    else:
                        scorable_line_flags.append(True)
                        t1_token_scores.extend([-8.0] * len(ids))
                        t1_starts.append(t_start)

                all_ids = [cid for _, _, ids, _ in valid_lines for cid in ids]
                if y_vox is not None and len(y_vox) > 0:
                    vgate, first_v_sec, _ = compute_true_voiced_singing_gate_20ms(
                        y_vox, sr=sr, n_ctc_frames=len(ctc_emissions)
                    )
                    masked_em, _ = mask_ctc_emissions_with_vocal_gate(
                        ctc_emissions, vgate, first_v_sec
                    )
                else:
                    masked_em = ctc_emissions
                    first_v_sec = 0.0

                gf0 = max(
                    0,
                    min(
                        len(masked_em) - 1,
                        int(np.floor(max(0.0, float(first_v_sec) - 0.05) / CTC_FRAME_SEC)),
                    ),
                )
                min_global_ctc = len(all_ids) + sum(1 for a, b in zip(all_ids, all_ids[1:]) if a == b)
                if (len(masked_em) - gf0) >= min_global_ctc and len(t1_starts) >= 3:
                    em_g = torch.from_numpy(
                        np.ascontiguousarray(masked_em[gf0:], dtype=np.float32)
                    ).unsqueeze(0)
                    tg_g = torch.tensor([all_ids], dtype=torch.int32)
                    al_g, sc_g = torchaudio.functional.forced_align(em_g, tg_g, blank=0)
                    sp_g = torchaudio.functional.merge_tokens(al_g[0], sc_g[0])
                    if len(sp_g) == len(all_ids):
                        t2_starts: List[float] = []
                        t2_scorable_scores: List[float] = []
                        cur_tok = 0
                        for (_, _, ids, _), is_scorable in zip(valid_lines, scorable_line_flags):
                            if is_scorable:
                                t2_starts.append(
                                    float(gf0) * CTC_FRAME_SEC
                                    + float(sp_g[cur_tok].start) * CTC_FRAME_SEC
                                )
                                t2_scorable_scores.extend(
                                    float(sp_g[cur_tok + j_t].score) for j_t in range(len(ids))
                                )
                            cur_tok += len(ids)
                        t1_mean_score = float(np.mean(t1_token_scores))
                        t2_mean_score = float(np.mean(t2_scorable_scores)) if t2_scorable_scores else t1_mean_score
                        score_gain = t2_mean_score - t1_mean_score
                        line_shifts = [abs(a - b) for a, b in zip(t1_starts, t2_starts)]
                        median_shift_sec = float(np.median(line_shifts))
                        p75_shift_sec = float(np.percentile(line_shifts, 75))
                        ctc_diag = {
                            "ctc_tier1_score": round(t1_mean_score, 4),
                            "ctc_tier2_score": round(t2_mean_score, 4),
                            "ctc_score_gain": round(score_gain, 4),
                            "ctc_median_shift_sec": round(median_shift_sec, 4),
                            "ctc_p75_shift_sec": round(p75_shift_sec, 4),
                        }
                        ctc_desynced = (
                            (t2_mean_score >= float(min_ctc_global_score))
                            and (score_gain >= float(min_ctc_score_gain))
                            and (
                                median_shift_sec >= float(min_ctc_median_shift_sec)
                                or p75_shift_sec >= 1.50
                            )
                        )
                        if ctc_desynced:
                            is_desynced = True
                            reason = (
                                f"CTC phonetic mismatch (Tier1={t1_mean_score:.2f} vs "
                                f"Tier2={t2_mean_score:.2f}, gain=+{score_gain:.2f}, "
                                f"median_shift={median_shift_sec:.2f}s, p75_shift={p75_shift_sec:.2f}s)"
                            )
        except Exception:
            pass

    result = {
        "desynced": bool(is_desynced),
        "fail_ratio": round(fail_ratio, 4),
        "failed_lines": int(failed_lines),
        "total_lines": int(total_lines),
        "reason": reason,
    }
    if ctc_diag:
        result.update(ctc_diag)
    return result


_LIVE_BANTER_INTRO_RE = re.compile(
    r"^\s*(?:"
    r"here(?:'s| is) a song (?:about|called|for)\b"
    r"|this (?:next )?song(?:'s| is) (?:about|called|for)\b"
    r"|this one(?:'s| is) (?:about|called|for)\b"
    r"|how (?:are )?(?:you guys|y'all|everybody|everyone) doing\b"
    r"|good evening\b"
    r"|(?:thank you|thanks) (?:so much|very much|everybody|everyone|guys)\b"
    r")",
    re.I,
)

_LIVE_BANTER_OUTRO_RE = re.compile(
    r"\b(?:"
    r"so you guys sound (?:so )?(?:good|great|amazing|awesome)"
    r"|you guys sound (?:so )?(?:good|great|amazing|awesome)"
    r"|don't be shy(?: guys| everybody| everyone| tonight)?"
    r"|thank you (?:so much|very much|all|everybody|everyone|guys|good\s*night)"
    r"|thanks (?:so much|very much|everybody|everyone|guys|a lot)"
    r"|good\s*night (?:everybody|everyone|guys|y'all)"
    r"|give it up for"
    r"|make some noise (?:for|everybody|everyone|guys)"
    r")\b",
    re.I,
)


def _measure_band_and_sfx_rms_window(
    stem_dir: Optional[str],
    t0: float,
    t1: float,
    sr_probe: int = 11025,
    _cache: Optional[dict] = None,
) -> Tuple[float, float, float]:
    """Return `(max_inst_rms_in_win, sfx_rms_in_win, song_median_inst_rms)` for live-banter gating.
    Returns `w_inst = -1.0` when stem audio is unavailable or shorter than `[t0, t1]`."""
    if not stem_dir or not os.path.isdir(stem_dir):
        return -1.0, 0.0, 0.0
    cache = _cache if _cache is not None else {}
    if "loaded" not in cache:
        abs_sd = os.path.abspath(stem_dir)
        parent_sd = (
            os.path.dirname(abs_sd)
            if os.path.basename(os.path.normpath(abs_sd)) == "_ensemble_analysis"
            else ""
        )
        sfx_y = None
        has_sfx_file = False
        for cand_sd in (abs_sd, parent_sd):
            if not cand_sd:
                continue
            sfx_p = os.path.join(cand_sd, "sfx.wav")
            if os.path.isfile(sfx_p):
                has_sfx_file = True
                try:
                    y_s, _ = librosa.load(sfx_p, sr=sr_probe, mono=True)
                    if y_s.size >= sr_probe:
                        sfx_y = y_s
                        break
                except Exception:
                    pass

        inst_names = [
            "guitar.wav",
            "ac_guitar.wav",
            "e_guitar.wav",
            "drums.wav",
            "bass.wav",
            "piano.wav",
            "piano_acoustic.wav",
            "keys_synth.wav",
            "strings.wav",
            "wind.wav",
            "pitched_perc.wav",
            "sitar.wav",
        ]
        # Only include `other.wav` when raw DeFormer `sfx.wav` is absent (since DeFormer `other.wav` contains `sfx.wav` applause)
        if not has_sfx_file:
            inst_names.append("other.wav")

        inst_signals: List[np.ndarray] = []
        for fn in inst_names:
            p = os.path.join(abs_sd, fn)
            if os.path.isfile(p):
                try:
                    y, _ = librosa.load(p, sr=sr_probe, mono=True)
                    if y.size >= sr_probe:
                        inst_signals.append(y)
                except Exception:
                    pass
        song_med = 0.0
        max_len = 0
        if inst_signals:
            max_rms_list = []
            for y in inst_signals:
                max_len = max(max_len, len(y))
                r = librosa.feature.rms(y=y, frame_length=1024, hop_length=512)[0]
                nz = r[r > 1e-4]
                if nz.size > 0:
                    max_rms_list.append(float(np.median(nz)))
            song_med = max(max_rms_list) if max_rms_list else 0.0
        cache["inst"] = inst_signals
        cache["sfx"] = sfx_y
        cache["song_med"] = song_med
        cache["dur_sec"] = float(max_len) / float(sr_probe) if max_len > 0 else 0.0
        cache["loaded"] = True

    inst_signals = cache["inst"]
    sfx_y = cache["sfx"]
    song_med = float(cache["song_med"])
    if not inst_signals:
        return -1.0, 0.0, 0.0

    s0 = max(0, int(round(t0 * sr_probe)))
    s1 = max(s0 + 128, int(round(t1 * sr_probe)))
    win_inst = 0.0
    measured_any = False
    for y in inst_signals:
        if s0 + 128 <= len(y):
            seg = y[s0 : min(len(y), s1)]
            if seg.size >= 128:
                measured_any = True
                win_inst = max(win_inst, float(np.sqrt(np.mean(seg * seg))))
    win_sfx = 0.0
    if sfx_y is not None and s0 + 128 <= len(sfx_y):
        seg_s = sfx_y[s0 : min(len(sfx_y), s1)]
        if seg_s.size >= 128:
            win_sfx = float(np.sqrt(np.mean(seg_s * seg_s)))
    if not measured_any:
        return -1.0, win_sfx, song_med
    return win_inst, win_sfx, song_med


def _estimate_lrc_line_end_sec(t_s: float, t_e: Optional[float], lead_t: str) -> float:
    if t_e is not None and float(t_e) > float(t_s):
        return float(t_e)
    n_words = max(1, len((lead_t or "").split()))
    return float(t_s) + min(4.2, max(0.75, 0.28 * float(n_words)))


def filter_live_stage_banter_and_crowd_lines(
    lrc_lines: List[Tuple[float, Optional[float], str, str]],
    plain_lines: List[Tuple[str, str, Optional[str]]],
    stem_dir: Optional[str] = None,
    lyrics_guard: str = "",
) -> Tuple[List[Tuple[float, Optional[float], str, str]], List[Tuple[str, str, Optional[str]]], List[str]]:
    """
    v8.0.0 Main-Singer-Only Vocal Guard:
      Filters live intro/outro spoken stage banter (e.g. "Here's a song about...",
      "So you guys sound good", "Thank you so much") and post-song crowd-only applause/singalong
      tails when corroborated by stem audio (`band_silent`/`band_ended` or roaring `sfx.wav`
      applause after instruments stop). Never prunes trusted `.lrc` files, studio songs with
      active band accompaniment, or studio a cappella / stemless lyrics.
    """
    guard_low = str(lyrics_guard or "").strip().lower()
    if guard_low in ("trust_lrc", "off", "disable"):
        return lrc_lines, plain_lines, []

    pruned_texts: List[str] = []
    probe_cache: dict = {}

    if lrc_lines and len(lrc_lines) >= 2:
        n = len(lrc_lines)
        keep_mask = [True] * n

        # 1. Leading intro spoken stage banter (first 2 lines only, preserving at least 1 line)
        for i in range(min(2, n - 1)):
            if sum(keep_mask) <= 1:
                break
            t_s, t_e, lead_t, _back_t = lrc_lines[i]
            if not lead_t or not _LIVE_BANTER_INTRO_RE.search(lead_t):
                continue
            est_e = _estimate_lrc_line_end_sec(float(t_s), t_e, lead_t)
            win_e = min(float(lrc_lines[i + 1][0]), max(float(t_s) + 0.8, est_e))
            pause_after = float(lrc_lines[i + 1][0]) - win_e
            w_inst, w_sfx, song_med = _measure_band_and_sfx_rms_window(stem_dir, t_s, win_e, _cache=probe_cache)
            band_silent = (w_inst >= 0.0 and song_med >= 0.010 and w_inst < 0.008)
            band_quiet = (w_inst >= 0.0 and song_med >= 0.010 and w_inst < max(0.012, 0.28 * song_med))
            if band_silent or (band_quiet and pause_after >= 4.0) or (w_sfx >= 0.015 and pause_after >= 3.5 and w_inst < 0.012):
                keep_mask[i] = False
                pruned_texts.append(lead_t)

        # 2. Trailing outro spoken stage banter or post-song crowd-only tail (last 3 lines, backward)
        for i in range(n - 1, max(0, n - 4), -1):
            if not keep_mask[i] or sum(keep_mask) <= 1:
                continue
            t_s, t_e, lead_t, _back_t = lrc_lines[i]
            if not lead_t:
                continue
            prev_idx = next((j for j in range(i - 1, -1, -1) if keep_mask[j]), None)
            prev_end = (
                _estimate_lrc_line_end_sec(float(lrc_lines[prev_idx][0]), lrc_lines[prev_idx][1], lrc_lines[prev_idx][2])
                if prev_idx is not None
                else 0.0
            )
            pause_prev = (float(t_s) - prev_end) if prev_idx is not None else 0.0
            win_e = t_e if (t_e is not None and t_e > t_s) else (t_s + 2.5)
            w_inst, w_sfx, song_med = _measure_band_and_sfx_rms_window(stem_dir, t_s, win_e, _cache=probe_cache)
            band_ended = (w_inst >= 0.0 and song_med >= 0.010 and w_inst < 0.0045)
            band_faded = (w_inst >= 0.0 and song_med >= 0.010 and w_inst < max(0.009, 0.22 * song_med))
            is_banter_txt = bool(_LIVE_BANTER_OUTRO_RE.search(lead_t))
            # Require real acoustic corroboration (band ended/faded or post-music crowd roar)
            if (
                is_banter_txt
                and (
                    band_ended
                    or (band_faded and (pause_prev >= 3.5 or w_sfx >= 0.012 or (i < n - 1 and not keep_mask[i + 1])))
                )
            ) or (band_ended and w_sfx >= 0.020):
                keep_mask[i] = False
                pruned_texts.append(lead_t)
            else:
                break

        lrc_lines = [ln for ln, k in zip(lrc_lines, keep_mask) if k]

    if plain_lines and len(plain_lines) >= 2 and stem_dir and os.path.isdir(stem_dir):
        # For untimed `.txt` / USLT lyrics, NEVER prune unless real stem audio corroborates a band-silent
        # intro or a band-ended / crowd-applause outro tail!
        w_in, sfx_in, med_in = _measure_band_and_sfx_rms_window(stem_dir, 0.0, 4.5, _cache=probe_cache)
        dur_tot = float(probe_cache.get("dur_sec", 0.0))
        intro_corroborated = (w_in >= 0.0 and med_in >= 0.010 and (w_in < 0.008 or sfx_in >= 0.015))
        outro_corroborated = False
        if dur_tot >= 12.0:
            w_out, sfx_out, med_out = _measure_band_and_sfx_rms_window(
                stem_dir, max(0.0, dur_tot - 6.0), dur_tot, _cache=probe_cache
            )
            outro_corroborated = (w_out >= 0.0 and med_out >= 0.010 and (w_out < 0.005 or sfx_out >= 0.018))

        if intro_corroborated:
            removed_in = 0
            while len(plain_lines) > 1 and removed_in < 2 and _LIVE_BANTER_INTRO_RE.search(plain_lines[0][0] or ""):
                pruned_texts.append(plain_lines[0][0])
                plain_lines = plain_lines[1:]
                removed_in += 1
        if outro_corroborated:
            removed_out = 0
            while len(plain_lines) > 1 and removed_out < 3 and _LIVE_BANTER_OUTRO_RE.search(plain_lines[-1][0] or ""):
                pruned_texts.append(plain_lines[-1][0])
                plain_lines = plain_lines[:-1]
                removed_out += 1

    return lrc_lines, plain_lines, pruned_texts


def parse_and_align_lyrics_file(
    lyrics_path: str,
    y_formant: np.ndarray,
    phrase_spans: List[Tuple[float, float]],
    formatter: LyricFormatter,
    sr: int = SR,
    hop_length: int = HOP_LENGTH,
    y_vox: Optional[np.ndarray] = None,
    stem_dir: Optional[str] = None,
    lyrics_guard: str = "",
) -> Optional[ParsedLyricBundle]:
    """
    Loads a synced .lrc or plain .txt lyric file and aligns every word and syllable using
    `torchaudio.pipelines.MMS_FA` CTC forced alignment (with automatic fallback to the
    Acoustic Sub-Island & Vowel-Peak Dynamic Aligner).
    Also extracts [Section] headers and (parenthetical backing vocals) for HARM2!
    """
    if not lyrics_path or not os.path.exists(lyrics_path):
        return None

    with open(lyrics_path, "r", encoding="utf-8-sig", errors="ignore") as f:
        raw_lines = [ln.strip() for ln in f.readlines()]

    non_empty = [ln for ln in raw_lines if ln and not ln.startswith("#")]
    if not non_empty:
        return ParsedLyricBundle([], [], [], is_explicit_instrumental=True)

    # Check if file explicitly marks the track as [Instrumental]
    if len(non_empty) == 1 and re.fullmatch(r"\[?\s*instrumental\s*\]?", non_empty[0], re.I):
        return ParsedLyricBundle([], [], [], is_explicit_instrumental=True)

    lrc_multi_regex = re.compile(r"^((?:\[\d+:\d+(?:\.\d+)?\])+)(.*)$")
    lrc_tag_regex = re.compile(r"\[(\d+):(\d+(?:\.\d+)?)\]")
    inline_time_tag_regex = re.compile(r"<\d+:\d+(?:\.\d+)?>|\[\d+:\d+(?:\.\d+)?\]")
    offset_regex = re.compile(r"^\[offset:\s*([+-]?\d+)\s*\]$", re.I)
    padded_tag_regex = re.compile(r"^\[(?:7br_)?padded:\s*(true|1|yes)\s*\]$", re.I)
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
    lrc_already_padded = False

    # Pass 1: Pre-scan global header tags ([offset:...] and [7br_padded:...]) regardless of file order
    for ln_hdr in non_empty:
        if padded_tag_regex.match(ln_hdr):
            lrc_already_padded = True
        else:
            off_m_hdr = offset_regex.match(ln_hdr)
            if off_m_hdr:
                lrc_offset_sec = float(int(off_m_hdr.group(1))) / 1000.0

    for ln in non_empty:
        if padded_tag_regex.match(ln) or offset_regex.match(ln):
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
            body = inline_time_tag_regex.sub(" ", lrc_m.group(2)).strip()
            body = re.sub(r"\s+", " ", body).strip()
            eff_pad_sec = 0.0 if lrc_already_padded else lead_in_pad_sec
            t_secs = [
                max(0.0, int(mm_s) * 60.0 + float(ss_s) - lrc_offset_sec) + eff_pad_sec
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
            back_txt = formatter.normalize_lyric_line(" ".join(back_matches).strip())
            lead_txt = formatter.normalize_lyric_line(paren_regex.sub("", body).strip())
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
        clean_plain = re.sub(r"\s+", " ", inline_time_tag_regex.sub(" ", ln)).strip()
        back_matches = paren_regex.findall(clean_plain)
        back_txt = formatter.normalize_lyric_line(" ".join(back_matches).strip())
        lead_txt = formatter.normalize_lyric_line(paren_regex.sub("", clean_plain).strip())
        if lead_txt or back_txt:
            plain_lines.append((lead_txt, back_txt, pending_sec_tag))
            pending_sec_tag = None

    if lrc_lines:
        lrc_lines.sort(key=lambda x: x[0])
    if section_markers:
        section_markers.sort(key=lambda x: x[0])

    # v8.0.0 Main-Singer-Only Vocal Guard: strip live intro/outro spoken stage banter & post-song crowd tail
    if lrc_lines or plain_lines:
        lrc_lines, plain_lines, pruned_banter = filter_live_stage_banter_and_crowd_lines(
            lrc_lines=lrc_lines,
            plain_lines=plain_lines,
            stem_dir=stem_dir,
            lyrics_guard=lyrics_guard,
        )
        if pruned_banter:
            print(
                f"   [LiveBanterGuard] Filtered {len(pruned_banter)} live stage-banter / post-song crowd line(s): "
                + "; ".join(repr(s) for s in pruned_banter[:4]),
                flush=True,
            )

    # Pre-compute formant onset strength, RMS envelopes, and 16 kHz MMS_FA CTC emissions
    onset_env = librosa.onset.onset_strength(y=y_formant, sr=sr, hop_length=hop_length)
    rms_full = librosa.feature.rms(y=y_formant, frame_length=1024, hop_length=hop_length)[0]
    frame_sec = hop_length / float(sr)
    ctc_emissions, char_dict = _get_or_compute_ctc_emissions(
        y_vox if y_vox is not None else y_formant, sr=sr, stem_dir=stem_dir
    )

    lead_words: List[TimedWord] = []
    backing_words: List[TimedWord] = []
    tier2_source_label = "Tier 2 (.txt)"

    # Upgrade 6 (v5.4.4): Stage 5 Acoustic Vocal-Activity vs. LRC Timestamp Desync Guard
    if lrc_lines:
        desync_chk = detect_lrc_vocal_desync(
            lrc_lines=lrc_lines,
            rms_full=rms_full,
            frame_sec=frame_sec,
            phrase_spans=phrase_spans,
            ctc_emissions=ctc_emissions,
            lyrics_guard=lyrics_guard,
            char_dict=char_dict,
            y_vox=(y_vox if y_vox is not None else y_formant),
            sr=sr,
            formatter=formatter,
        )
        if desync_chk["desynced"]:
            print(
                "   ⚠️ Tier 1 .lrc desync detected; falling back to Tier 2 CTC Forced Alignment via _mms_fa_emissions.npy"
                f" ({desync_chk['reason']})"
            )
            # Re-bind timestamped LRC lines & section markers into plain_lines for Tier 2 CTC alignment
            sec_idx = 0
            fallback_plain: List[Tuple[str, str, Optional[str]]] = []
            for t_s, _t_e, l_txt, b_txt in lrc_lines:
                attached_sec: Optional[str] = None
                while sec_idx < len(section_markers) and section_markers[sec_idx][0] <= t_s + 0.05:
                    attached_sec = section_markers[sec_idx][1]
                    sec_idx += 1
                if l_txt or b_txt:
                    fallback_plain.append((l_txt, b_txt, attached_sec))
            fallback_plain.extend(plain_lines)
            plain_lines = fallback_plain
            section_markers = []
            lrc_lines = []
            tier2_source_label = "Tier 2 (CTC Fallback from desynced .lrc)"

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
                    v_lo = max(0, int(round(max(t_start + 0.35, next_raw_t - 0.35) / frame_sec)))
                    v_hi = min(len(rms_full), max(v_lo + 1, int(round(next_raw_t / frame_sec))))
                    f_raw = min(len(rms_full) - 1, max(0, int(round(next_raw_t / frame_sec))))
                    if v_hi > v_lo:
                        v_idx = v_lo + int(np.argmin(rms_full[v_lo:v_hi]))
                        if float(rms_full[v_idx]) < 0.65 * float(rms_full[f_raw]):
                            next_t = max(t_start + 0.35, min(next_raw_t, float(v_idx) * frame_sec))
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

        # Enforce strict monotonic inter-line separation across .lrc phrase_id boundaries
        # so words from consecutive .lrc lines never interleave or domino-merge into giant phrases
        def _enforce_lrc_phrase_separation(words_list: List[TimedWord], min_gap_sec: float = 0.08) -> None:
            if not words_list:
                return
            by_pid: Dict[int, List[TimedWord]] = {}
            for w in words_list:
                by_pid.setdefault(int(w.phrase_id), []).append(w)
            sorted_pids = sorted(by_pid.keys())
            for i_p in range(len(sorted_pids) - 1):
                cur_w = by_pid[sorted_pids[i_p]]
                nxt_w = by_pid[sorted_pids[i_p + 1]]
                if not cur_w or not nxt_w:
                    continue
                nxt_start = min(float(w.start_sec) for w in nxt_w)
                cur_start = min(float(w.start_sec) for w in cur_w)
                cur_end = max(float(w.end_sec) for w in cur_w)
                limit_end = nxt_start - min_gap_sec
                if cur_end > limit_end and limit_end > cur_start + 0.12:
                    scale = (limit_end - cur_start) / max(1e-4, cur_end - cur_start)
                    for w in cur_w:
                        w.start_sec = cur_start + (float(w.start_sec) - cur_start) * scale
                        w.end_sec = max(w.start_sec + 0.04, cur_start + (float(w.end_sec) - cur_start) * scale)
                        if w.syllable_spans:
                            scaled_spans: List[Tuple[str, float, float]] = []
                            for syl_txt, s0, s1 in w.syllable_spans:
                                ns0 = cur_start + (float(s0) - cur_start) * scale
                                ns1 = max(ns0 + 0.02, cur_start + (float(s1) - cur_start) * scale)
                                scaled_spans.append((syl_txt, ns0, ns1))
                            w.syllable_spans = scaled_spans

        _enforce_lrc_phrase_separation(lead_words)
        _enforce_lrc_phrase_separation(backing_words)
        return ParsedLyricBundle(
            lead_words, backing_words, section_markers, False, source_tier="Tier 1 (.lrc)"
        )

    # PATH B: Plain .TXT Tier 2 Forced Alignment (Vocal-Gated Global CTC + Gated Phrase-Island Fallback)
    if plain_lines:
        y_gate_src = y_vox if y_vox is not None else y_formant
        vocal_gate_20ms, first_voiced_sec, _ = compute_true_voiced_singing_gate_20ms(
            y_gate_src,
            sr=sr,
            n_ctc_frames=(len(ctc_emissions) if ctc_emissions is not None else None),
        )
        masked_ctc: Optional[np.ndarray] = None
        force_blank_20ms: Optional[np.ndarray] = None
        if ctc_emissions is not None:
            masked_ctc, force_blank_20ms = mask_ctc_emissions_with_vocal_gate(
                ctc_emissions=ctc_emissions,
                vocal_gate=vocal_gate_20ms,
                first_voiced_sec=first_voiced_sec,
                pre_onset_pad_sec=0.05,
                min_gap_sec=1.0,
            )

        if masked_ctc is not None and char_dict is not None:
            global_ctc_res = _align_plain_lines_globally_with_ctc(
                plain_lines=plain_lines,
                masked_ctc_emissions=masked_ctc,
                force_blank_mask=force_blank_20ms,
                char_dict=char_dict,
                rms_env=rms_full,
                onset_env=onset_env,
                frame_sec=frame_sec,
                formatter=formatter,
                first_voiced_sec=first_voiced_sec,
            )
            if global_ctc_res is not None:
                g_lead, g_back, g_secs = global_ctc_res
                if g_lead or g_back:
                    merged_secs = sorted(list(section_markers) + list(g_secs), key=lambda x: x[0])
                    return ParsedLyricBundle(
                        g_lead,
                        g_back,
                        merged_secs,
                        False,
                        source_tier=tier2_source_label,
                    )

        finer_spans = detect_active_vocal_phrases(
            y_formant, sr=sr, hop_length=hop_length, min_rest_sec=0.22, max_phrase_sec=3.60
        )
        raw_spans = finer_spans if finer_spans else phrase_spans
        audio_dur_sec = float(len(y_gate_src)) / float(max(1, sr))
        gate_min_sec = max(
            FIRST_VOCAL_MIN_SEC if audio_dur_sec > 5.0 else 0.0,
            max(0.0, first_voiced_sec - 0.05),
        )
        gated_spans = [
            (max(gate_min_sec, float(s0)), float(s1))
            for (s0, s1) in raw_spans
            if float(s1) > gate_min_sec + 0.08
        ]
        use_spans = gated_spans if gated_spans else raw_spans
        if use_spans:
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
                            ctc_emissions=masked_ctc,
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
                            ctc_emissions=masked_ctc,
                            char_dict=char_dict,
                        )
                    )
            if lead_words and len(rms_full) > 0:
                lead_words = snap_words_to_vocal_rising_edge(lead_words, rms_env=rms_full, frame_sec=frame_sec)
            if backing_words and len(rms_full) > 0:
                backing_words = snap_words_to_vocal_rising_edge(backing_words, rms_env=rms_full, frame_sec=frame_sec)
            return ParsedLyricBundle(
                lead_words, backing_words, section_markers, False, source_tier=tier2_source_label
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


_WHISPER_MODEL_CACHE: Dict[str, object] = {}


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
        model = _WHISPER_MODEL_CACHE.get("faster_whisper:base.en")
        if model is None:
            model = WhisperModel("base.en", device="auto", compute_type="int8")
            _WHISPER_MODEL_CACHE["faster_whisper:base.en"] = model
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
            _import_torch_and_torchaudio(need_torchaudio=False)
            import whisper
            model = _WHISPER_MODEL_CACHE.get("openai_whisper:base.en")
            if model is None:
                model = whisper.load_model("base.en")
                _WHISPER_MODEL_CACHE["openai_whisper:base.en"] = model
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


def enforce_word_talkie_consistency(
    tubes: List[VocalNoteTube],
    phrase_spans: Optional[List[VocalPhraseSpan]] = None,
) -> List[VocalNoteTube]:
    """
    Part 5.3 (v5.5.0) Whole-Word Talkie Consistency & Generous ('^') Talkies:
    - Never mix pitched and talkie ('#' / '^') syllables within the same word; if any syllable
      in a multi-syllable word is unpitched, convert every syllable of that word to unpitched
      with hyphens ('-' or '=') placed strictly BEFORE '#' or '^' (e.g. `cow-# ard-^ ice#`).
    - Use '^' (generous talkie scoring) instead of '#' when the enclosing phrase has <= 3
      syllables or when a talkie syllable starts with a soft/glottal consonant ('w', 'y', 'h', 'm').
    """
    if not tubes:
        return tubes

    def _split_lyric_parts(raw_lyr: str) -> Tuple[str, str, str, str]:
        """Returns (stem_without_hyphen_or_tags, connector_hyphen_or_eq, talkie_tag, hud_mod)."""
        s = str(raw_lyr or "")
        if s == "+":
            return "+", "", "", ""
        hud_mod = ""
        while s and s[-1] in ("%", "$"):
            hud_mod = s[-1] + hud_mod
            s = s[:-1]
        talkie_tag = ""
        connector = ""
        # Handle both canonical `cow-#` and malformed `cow#-` ordering, normalizing to `cow-#`
        while s and s[-1] in ("#", "^", "-", "="):
            ch = s[-1]
            if ch in ("#", "^") and not talkie_tag:
                talkie_tag = ch
            elif ch in ("-", "=") and not connector:
                connector = ch
            s = s[:-1]
        return s, connector, talkie_tag, hud_mod

    # Assign each tube to a phrase bucket
    if phrase_spans:
        phrase_buckets: List[List[VocalNoteTube]] = []
        assigned_ids = set()
        for sp in phrase_spans:
            b_notes = [
                t
                for t in tubes
                if sp.start_tick <= t.start_tick and t.end_tick <= sp.end_tick and id(t) not in assigned_ids
            ]
            for bn in b_notes:
                assigned_ids.add(id(bn))
            if b_notes:
                phrase_buckets.append(b_notes)
        leftovers = [t for t in tubes if id(t) not in assigned_ids]
        if leftovers:
            by_pid_left: Dict[int, List[VocalNoteTube]] = {}
            for t in leftovers:
                by_pid_left.setdefault(int(t.phrase_id), []).append(t)
            for pid_k in sorted(by_pid_left.keys()):
                phrase_buckets.append(by_pid_left[pid_k])
    else:
        by_pid: Dict[int, List[VocalNoteTube]] = {}
        for t in tubes:
            by_pid.setdefault(int(t.phrase_id), []).append(t)
        phrase_buckets = [by_pid[k] for k in sorted(by_pid.keys())]

    melisma_ids_to_drop = set()

    for p_notes in phrase_buckets:
        p_sorted = sorted(p_notes, key=lambda x: (x.start_tick, x.start_sec))
        # Group consecutive syllables belonging to the same word (connected by '-' or '=')
        words: List[List[VocalNoteTube]] = []
        cur_word: List[VocalNoteTube] = []
        expect_next_syllable = False

        for t in p_sorted:
            if t.lyric == "+":
                if cur_word:
                    cur_word.append(t)
                else:
                    words.append([t])
                continue

            _stem, conn, _tk_tag, _hud = _split_lyric_parts(t.lyric)
            if cur_word and expect_next_syllable:
                cur_word.append(t)
            else:
                if cur_word:
                    words.append(cur_word)
                cur_word = [t]
            expect_next_syllable = conn in ("-", "=")

        if cur_word:
            words.append(cur_word)

        # Whole-word talkie propagation
        for w_group in words:
            has_talkie = any(
                bool(wt.unpitched) or (_split_lyric_parts(wt.lyric)[2] in ("#", "^"))
                for wt in w_group
                if wt.lyric != "+"
            )
            if has_talkie:
                last_syl: Optional[VocalNoteTube] = None
                for wt in w_group:
                    if wt.lyric == "+":
                        if last_syl is not None:
                            last_syl.end_sec = max(last_syl.end_sec, wt.end_sec)
                            last_syl.end_tick = max(last_syl.end_tick, wt.end_tick)
                        melisma_ids_to_drop.add(id(wt))
                    else:
                        wt.unpitched = True
                        wt.midi_pitch = PITCH_TALKIE_DEFAULT
                        last_syl = wt

        active_p_notes = [t for t in p_sorted if id(t) not in melisma_ids_to_drop]
        phrase_syl_count = sum(1 for t in active_p_notes if t.lyric != "+")

        for t in active_p_notes:
            if t.lyric == "+":
                continue
            stem, conn, tk_tag, hud_mod = _split_lyric_parts(t.lyric)
            is_unp = bool(t.unpitched) or (tk_tag in ("#", "^"))
            if is_unp:
                t.unpitched = True
                t.midi_pitch = PITCH_TALKIE_DEFAULT
                alpha_stem = re.sub(r"^[^A-Za-z]+", "", stem).lower()
                use_caret = (
                    (tk_tag == "^")
                    or (phrase_syl_count <= 3)
                    or alpha_stem.startswith(("w", "y", "h", "m"))
                )
                marker = "^" if use_caret else "#"
                t.lyric = f"{stem}{conn}{marker}{hud_mod}"
            else:
                t.midi_pitch = int(np.clip(int(t.midi_pitch), PITCH_MIN, PITCH_MAX))
                t.lyric = f"{stem}{conn}{hud_mod}"

    if melisma_ids_to_drop:
        tubes[:] = [t for t in tubes if id(t) not in melisma_ids_to_drop]
    return tubes


def _vocal_grid_ticks_for_bpm(global_bpm: float) -> int:
    """Returns 1/128th (15 ticks) below 90 BPM and 1/64th (30 ticks) at >= 90 BPM."""
    return GRID_128TH if float(global_bpm) < 90.0 else GRID_64TH


def apply_phrase_lyric_capitalization(
    tubes: List[VocalNoteTube],
    phrase_spans: Optional[List[VocalPhraseSpan]] = None,
) -> None:
    """
    Capitalize the first syllable of every new MIDI 105 phrase and any word immediately
    following `?` or `!` mid-phrase (Part 5.3).
    """
    if not tubes:
        return
    if phrase_spans:
        groups = [
            sorted(
                [n for n in tubes if sp.start_tick <= n.start_tick and n.end_tick <= sp.end_tick and n.lyric != "+"],
                key=lambda x: (x.start_tick, x.start_sec),
            )
            for sp in phrase_spans
        ]
    else:
        by_pid: Dict[int, List[VocalNoteTube]] = {}
        for n in tubes:
            if n.lyric != "+":
                by_pid.setdefault(int(n.phrase_id), []).append(n)
        groups = [
            sorted(by_pid[k], key=lambda x: (x.start_tick, x.start_sec))
            for k in sorted(by_pid.keys())
        ]
    for p_notes in groups:
        cap_next = True
        in_continuation_syllable = False
        for n in p_notes:
            core_no_tags = re.sub(r"[#^%$]+$", "", str(n.lyric))
            if cap_next and not in_continuation_syllable:
                n.lyric = LyricFormatter.capitalize_lyric_token(str(n.lyric))
                core_no_tags = re.sub(r"[#^%$]+$", "", str(n.lyric))
            ends_hyphen = core_no_tags.endswith(("-", "="))
            stripped_punct_chk = core_no_tags.rstrip("-=")
            cap_next = stripped_punct_chk.endswith(("?", "!"))
            in_continuation_syllable = ends_hyphen


def quantize_and_clean_tubes(
    tubes: List[VocalNoteTube],
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
    global_bpm: float,
) -> List[VocalNoteTube]:
    """Quantizes VocalNoteTubes to the 1/64th (or 1/128th < 90 BPM) grid and enforces MIDI 36-83 & non-overlap."""
    if not tubes:
        return []

    enforce_word_talkie_consistency(tubes)
    grid_step = _vocal_grid_ticks_for_bpm(global_bpm)
    raw_min_tick = float(np.interp(FIRST_VOCAL_MIN_SEC, beat_times, beat_ticks))
    min_vocal_tick = max(0, int(np.ceil(raw_min_tick / float(grid_step)) * grid_step))
    end_tick_limit = int(beat_ticks[-1]) - MIN_PHRASE_TICKS - PHRASE_PAD_TICKS * 2
    sorted_tubes = sorted(tubes, key=lambda n: n.start_sec)
    quantized: List[VocalNoteTube] = []

    for n in sorted_tubes:
        if n.unpitched or str(n.lyric).rstrip("%$").endswith(("#", "^")):
            n.unpitched = True
            n.midi_pitch = PITCH_TALKIE_DEFAULT
        else:
            n.midi_pitch = int(np.clip(int(n.midi_pitch), PITCH_MIN, PITCH_MAX))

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
    global_bpm: float = 120.0,
    beat_times: Optional[np.ndarray] = None,
    beat_ticks: Optional[np.ndarray] = None,
) -> List[VocalPhraseSpan]:
    """
    Constructs MIDI 105 Phrase Markers and MIDI 116 Overdrive markers (v5.5.0):
    - Enforces >= 15..30-tick (1/128..1/64) leading and trailing buffer around enclosed tubes
      (never touching a tube boundary at 0 ticks), while respecting >= 120-tick pitched-to-talkie gaps.
    - Snaps MIDI 105 (and matching MIDI 116) end ticks onto strong beats (`% 480 == 0` or `% 240 == 0`)
      whenever clearance (`>= 120` ticks) to the next phrase permits.
    - Enforces whole-word talkie consistency, generous (`^`) talkies, RBN phrase/post-`?!` capitalization,
      and `>= 26` / `> 26`-semitone Vocal Range Shift (`%` + `range_shift_after=True` -> `MIDI 0`).
    """
    enforce_word_talkie_consistency(tubes)
    if extra_harmony_tubes:
        enforce_word_talkie_consistency(extra_harmony_tubes)

    all_tubes = list(tubes) + (list(extra_harmony_tubes) if extra_harmony_tubes else [])
    if not all_tubes:
        return []

    MIN_TUBE_PAD = GRID_128TH  # 15 ticks minimum buffer (> 0 ticks)

    by_phrase: Dict[int, List[VocalNoteTube]] = {}
    for n in all_tubes:
        if not n.unpitched and not str(n.lyric).rstrip("%$").endswith(("#", "^")):
            n.midi_pitch = int(np.clip(int(n.midi_pitch), PITCH_MIN, PITCH_MAX))
        if n.start_tick < MIN_TUBE_PAD:
            shift_up = MIN_TUBE_PAD - n.start_tick
            n.start_tick += shift_up
            n.end_tick = max(n.start_tick + MIN_TUBE_PAD, n.end_tick + shift_up)
        by_phrase.setdefault(n.phrase_id, []).append(n)

    pids = sorted(by_phrase.keys())
    spans: List[VocalPhraseSpan] = []

    for pid in pids:
        p_notes = sorted(by_phrase[pid], key=lambda x: x.start_tick)
        min_nt = min(x.start_tick for x in p_notes)
        max_nt = max(x.end_tick for x in p_notes)
        p_start = max(0, min_nt - PHRASE_PAD_TICKS)
        p_end = max_nt + PHRASE_PAD_TICKS
        if max_end_tick is not None and p_end > max_end_tick:
            if max_nt + MIN_TUBE_PAD > max_end_tick:
                # Trim note tail slightly so >= 15-tick trailing buffer fits inside max_end_tick
                target_nt_end = max(min_nt + MIN_TUBE_PAD, max_end_tick - MIN_TUBE_PAD)
                for x in p_notes:
                    if x.end_tick > target_nt_end:
                        x.end_tick = max(x.start_tick + MIN_TUBE_PAD, target_nt_end)
                max_nt = max(x.end_tick for x in p_notes)
            p_end = max(max_nt + MIN_TUBE_PAD, min(max_end_tick, max_nt + PHRASE_PAD_TICKS))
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

    def _is_talkie_tube(t_note: VocalNoteTube) -> bool:
        return bool(t_note.unpitched) or str(t_note.lyric).rstrip("%$").endswith(("#", "^"))

    voice_track_sets: List[List[VocalNoteTube]] = [tubes]
    if extra_harmony_tubes:
        voice_track_sets.append(extra_harmony_tubes)
        voice_track_sets.append(all_tubes)

    def _notes_in_span(v_set: List[VocalNoteTube], c_start: int, c_end: int) -> List[VocalNoteTube]:
        return [n for n in v_set if c_start <= n.start_tick and n.end_tick <= c_end]

    def _has_pitched_to_talkie_transition(
        c_start: int, c_end: int, n_start: int, n_end: int
    ) -> bool:
        for v_set in voice_track_sets:
            v_curr = _notes_in_span(v_set, c_start, c_end)
            v_next = _notes_in_span(v_set, n_start, n_end)
            if v_curr and v_next:
                v_last = max(v_curr, key=lambda n: (n.end_tick, n.start_tick))
                v_first = min(v_next, key=lambda n: (n.start_tick, n.end_tick))
                if (not _is_talkie_tube(v_last)) and _is_talkie_tube(v_first):
                    return True
        return False

    # Merge any overlapping or too-close phrase markers (< MIN_PHRASE_GAP_TICKS apart),
    # while capping merged HARM1/HARM2 ensemble phrases at <= 5760 ticks (3 measures) when a clean note gap exists
    MAX_ENSEMBLE_PHRASE_TICKS = 5760
    merged: List[VocalPhraseSpan] = []
    for sp in spans:
        if merged and sp.start_tick < merged[-1].end_tick + MIN_PHRASE_GAP_TICKS:
            proposed_len = max(merged[-1].end_tick, sp.end_tick) - merged[-1].start_tick
            prev_notes = _notes_in_span(all_tubes, merged[-1].start_tick, merged[-1].end_tick)
            cur_notes = _notes_in_span(all_tubes, sp.start_tick, sp.end_tick)
            prev_note_end = max(x.end_tick for x in prev_notes) if prev_notes else (merged[-1].end_tick - PHRASE_PAD_TICKS)
            cur_note_start = min(x.start_tick for x in cur_notes) if cur_notes else (sp.start_tick + PHRASE_PAD_TICKS)
            is_p2t = _has_pitched_to_talkie_transition(
                merged[-1].start_tick, merged[-1].end_tick, sp.start_tick, sp.end_tick
            )
            req_gap = 120 if is_p2t else MIN_PHRASE_GAP_TICKS
            if proposed_len > MAX_ENSEMBLE_PHRASE_TICKS and cur_note_start > prev_note_end:
                needed_note_gap = 2 * MIN_TUBE_PAD + req_gap
                target_prev_nt_end = cur_note_start - needed_note_gap
                can_trim_prev = prev_notes and all(
                    (pn.end_tick <= target_prev_nt_end) or (pn.start_tick + MIN_TUBE_PAD <= target_prev_nt_end)
                    for pn in prev_notes
                )
                if can_trim_prev:
                    for pn in prev_notes:
                        if pn.end_tick > target_prev_nt_end:
                            pn.end_tick = max(pn.start_tick + MIN_TUBE_PAD, target_prev_nt_end)
                    new_prev_nt_end = max(x.end_tick for x in prev_notes)
                    cand_prev_sp_end = new_prev_nt_end + MIN_TUBE_PAD
                    cand_cur_sp_start = cur_note_start - MIN_TUBE_PAD
                    if (
                        (cand_prev_sp_end - merged[-1].start_tick) >= MIN_PHRASE_TICKS
                        and (sp.end_tick - cand_cur_sp_start) >= MIN_PHRASE_TICKS
                        and (cand_cur_sp_start - cand_prev_sp_end) >= req_gap
                    ):
                        merged[-1].end_tick = cand_prev_sp_end
                        sp.start_tick = cand_cur_sp_start
                        merged.append(sp)
                        continue
            merged[-1].end_tick = max(merged[-1].end_tick, sp.end_tick)
            merged[-1].end_sec = max(merged[-1].end_sec, sp.end_sec)
        else:
            merged.append(sp)

    # Enforce RB3 Pitched-to-Talkie 120-Tick MIDI 105 Phrase Buffer AND >= 15-tick tube buffers (> 0 ticks)
    idx = 0
    while idx < len(merged) - 1:
        curr_sp = merged[idx]
        next_sp = merged[idx + 1]
        curr_notes = _notes_in_span(all_tubes, curr_sp.start_tick, curr_sp.end_tick)
        next_notes = _notes_in_span(all_tubes, next_sp.start_tick, next_sp.end_tick)

        if curr_notes and next_notes:
            is_p2t = _has_pitched_to_talkie_transition(
                curr_sp.start_tick, curr_sp.end_tick, next_sp.start_tick, next_sp.end_tick
            )
            req_gap = 120 if is_p2t else MIN_PHRASE_GAP_TICKS
            max_curr_nt_end = max(n.end_tick for n in curr_notes)
            min_next_nt_start = min(n.start_tick for n in next_notes)

            # Check whether current envelopes already satisfy >= 15t tube buffers + req_gap
            need_adjust = (
                (curr_sp.end_tick < max_curr_nt_end + MIN_TUBE_PAD)
                or (next_sp.start_tick > min_next_nt_start - MIN_TUBE_PAD)
                or ((next_sp.start_tick - curr_sp.end_tick) < req_gap)
            )
            if need_adjust:
                # 1. Try adjusting next_sp.start_tick to min_next_nt_start - pad (keeping >= 15t buffer)
                best_next_start = min_next_nt_start - PHRASE_PAD_TICKS
                if (best_next_start - (max_curr_nt_end + MIN_TUBE_PAD)) < req_gap:
                    best_next_start = min_next_nt_start - MIN_TUBE_PAD

                after_limit = (
                    max(next_sp.end_tick, merged[idx + 2].start_tick - 120)
                    if (idx + 2) < len(merged)
                    else (max_end_tick if max_end_tick is not None else best_next_start + MIN_PHRASE_TICKS)
                )
                cand_next_end = next_sp.end_tick
                if cand_next_end - best_next_start < MIN_PHRASE_TICKS:
                    cand_next_end = min(after_limit, max(cand_next_end, best_next_start + MIN_PHRASE_TICKS))
                if cand_next_end - best_next_start >= MIN_PHRASE_TICKS:
                    next_sp.start_tick = best_next_start
                    next_sp.end_tick = cand_next_end

                # 2. Try tightening curr_sp.end_tick (or clamping curr_notes tails keeping >= GRID_64TH / MIN_TUBE_PAD)
                target_sp_end = next_sp.start_tick - req_gap
                target_nt_max_end = target_sp_end - MIN_TUBE_PAD
                min_note_dur = GRID_64TH if is_p2t else MIN_TUBE_PAD
                can_clamp_notes = all(
                    (cn.end_tick <= target_nt_max_end) or (cn.start_tick + min_note_dur <= target_nt_max_end)
                    for cn in curr_notes
                )
                if can_clamp_notes:
                    clamped_nt_end = max(min(cn.end_tick, target_nt_max_end) for cn in curr_notes)
                    desired_end = max(
                        clamped_nt_end + MIN_TUBE_PAD,
                        min(curr_sp.end_tick, target_sp_end),
                    )
                    prev_gap_req = (
                        120
                        if (
                            idx > 0
                            and _has_pitched_to_talkie_transition(
                                merged[idx - 1].start_tick,
                                merged[idx - 1].end_tick,
                                curr_sp.start_tick,
                                curr_sp.end_tick,
                            )
                        )
                        else MIN_PHRASE_GAP_TICKS
                    )
                    prev_limit = 0 if idx == 0 else (merged[idx - 1].end_tick + prev_gap_req)
                    min_curr_nt_start = min(cn.start_tick for cn in curr_notes)
                    cand_curr_start = min(curr_sp.start_tick, min_curr_nt_start - MIN_TUBE_PAD)
                    cand_curr_start = max(prev_limit, cand_curr_start)
                    if desired_end - cand_curr_start < MIN_PHRASE_TICKS:
                        cand_curr_start = max(
                            prev_limit,
                            min(cand_curr_start, desired_end - MIN_PHRASE_TICKS),
                        )
                    if (
                        cand_curr_start <= (min_curr_nt_start - MIN_TUBE_PAD)
                        and (desired_end - cand_curr_start) >= MIN_PHRASE_TICKS
                        and (next_sp.start_tick - desired_end) >= req_gap
                    ):
                        for cn in curr_notes:
                            if cn.end_tick > target_nt_max_end:
                                cn.end_tick = max(cn.start_tick + min_note_dur, target_nt_max_end)
                        curr_sp.start_tick = cand_curr_start
                        curr_sp.end_tick = desired_end

                # 3. Guaranteed Magma/CARV fallback: merge tightly-packed phrases if buffers + gap cannot both fit
                max_curr_nt_after = max(n.end_tick for n in curr_notes)
                min_next_nt_after = min(n.start_tick for n in next_notes)
                if (
                    (next_sp.start_tick - curr_sp.end_tick) < req_gap
                    or curr_sp.end_tick < (max_curr_nt_after + MIN_TUBE_PAD)
                    or next_sp.start_tick > (min_next_nt_after - MIN_TUBE_PAD)
                ):
                    curr_sp.end_tick = max(curr_sp.end_tick, next_sp.end_tick)
                    curr_sp.end_sec = max(curr_sp.end_sec, next_sp.end_sec)
                    del merged[idx + 1]
                    continue

        idx += 1

    # Enforce MAX_ENSEMBLE_PHRASE_TICKS cap if any fallback merge produced an oversized phrase (> 5760t)
    split_merged: List[VocalPhraseSpan] = []
    for sp in merged:
        if (sp.end_tick - sp.start_tick) <= MAX_ENSEMBLE_PHRASE_TICKS:
            split_merged.append(sp)
            continue
        sp_notes = sorted(_notes_in_span(all_tubes, sp.start_tick, sp.end_tick), key=lambda n: (n.start_tick, n.end_tick))
        if len(sp_notes) < 2:
            split_merged.append(sp)
            continue
        # Repeatedly split at the widest valid interior gap if span > MAX_ENSEMBLE_PHRASE_TICKS
        pending = [sp]
        while pending:
            cur = pending.pop(0)
            if (cur.end_tick - cur.start_tick) <= MAX_ENSEMBLE_PHRASE_TICKS:
                split_merged.append(cur)
                continue
            c_nt = sorted(_notes_in_span(all_tubes, cur.start_tick, cur.end_tick), key=lambda n: (n.start_tick, n.end_tick))
            if len(c_nt) < 2:
                split_merged.append(cur)
                continue
            best_i = -1
            best_gap = -1
            for gi in range(len(c_nt) - 1):
                # Do not split inside simultaneous harmony overlaps
                left_slice = c_nt[: gi + 1]
                right_slice = c_nt[gi + 1 :]
                left_end = max(x.end_tick for x in left_slice)
                right_start = min(x.start_tick for x in right_slice)
                # Never split before a '+' melisma or after a hyphenated '-' / '=' syllable on any vocal track
                if any(str(x.lyric).strip() == "+" for x in right_slice if x.start_tick == right_start):
                    continue
                if any(
                    str(x.lyric).strip().rstrip("%$#^").endswith(("-", "="))
                    for x in left_slice
                    if x.end_tick == left_end
                ):
                    continue
                is_p2t_g = _has_pitched_to_talkie_transition(
                    cur.start_tick,
                    left_end + MIN_TUBE_PAD,
                    right_start - MIN_TUBE_PAD,
                    cur.end_tick,
                )
                need_g = (120 if is_p2t_g else MIN_PHRASE_GAP_TICKS) + 2 * MIN_TUBE_PAD
                gap_t = right_start - left_end
                if gap_t >= need_g and gap_t > best_gap:
                    # Also ensure both halves satisfy MIN_PHRASE_TICKS
                    if (left_end + MIN_TUBE_PAD - cur.start_tick) >= MIN_PHRASE_TICKS and (
                        cur.end_tick - (right_start - MIN_TUBE_PAD)
                    ) >= MIN_PHRASE_TICKS:
                        best_gap = gap_t
                        best_i = gi
            if best_i >= 0:
                left_notes = c_nt[: best_i + 1]
                right_notes = c_nt[best_i + 1 :]
                left_end_t = max(x.end_tick for x in left_notes) + MIN_TUBE_PAD
                right_start_t = min(x.start_tick for x in right_notes) - MIN_TUBE_PAD
                left_sp = VocalPhraseSpan(
                    phrase_id=cur.phrase_id,
                    start_tick=cur.start_tick,
                    end_tick=left_end_t,
                    start_sec=cur.start_sec,
                    end_sec=max(x.end_sec for x in left_notes),
                    is_overdrive=False,
                )
                right_sp = VocalPhraseSpan(
                    phrase_id=cur.phrase_id,
                    start_tick=right_start_t,
                    end_tick=cur.end_tick,
                    start_sec=min(x.start_sec for x in right_notes),
                    end_sec=cur.end_sec,
                    is_overdrive=False,
                )
                pending.insert(0, right_sp)
                pending.insert(0, left_sp)
            else:
                split_merged.append(cur)
    for new_pid, sp_item in enumerate(split_merged):
        sp_item.phrase_id = new_pid
    merged = split_merged

    # Final Tube-Buffer & Strong-Beat End-Tick Snapping Pass (Part 5.2):
    # - Guarantee every MIDI 105 phrase starts >= 15..30 ticks before first tube and ends >= 15..30 ticks after last tube
    # - Snap phrase end tick (and matching MIDI 116 Overdrive) onto `% 480 == 0` or `% 240 == 0` when >= 120-tick clearance permits
    sec_per_tick_fallback = 60.0 / (max(40.0, float(global_bpm)) * float(TICKS_PER_BEAT))
    has_beat_grid = (
        beat_times is not None
        and beat_ticks is not None
        and len(beat_times) >= 2
        and len(beat_ticks) == len(beat_times)
    )

    def _tick_to_sec_final(tk: int) -> float:
        if has_beat_grid:
            return float(np.interp(float(tk), beat_ticks, beat_times))
        return float(tk) * sec_per_tick_fallback

    for idx, curr_sp in enumerate(merged):
        c_notes = _notes_in_span(all_tubes, curr_sp.start_tick, curr_sp.end_tick)
        if not c_notes:
            continue
        orig_start_tick = int(curr_sp.start_tick)
        orig_end_tick = int(curr_sp.end_tick)
        min_nt = min(n.start_tick for n in c_notes)
        max_nt = max(n.end_tick for n in c_notes)
        if curr_sp.start_tick > min_nt - MIN_TUBE_PAD:
            prev_is_p2t = (
                idx > 0
                and _has_pitched_to_talkie_transition(
                    merged[idx - 1].start_tick,
                    merged[idx - 1].end_tick,
                    curr_sp.start_tick,
                    curr_sp.end_tick,
                )
            )
            prev_req_gap = 120 if prev_is_p2t else MIN_PHRASE_GAP_TICKS
            prev_floor = 0 if idx == 0 else (merged[idx - 1].end_tick + prev_req_gap)
            curr_sp.start_tick = max(prev_floor, min_nt - PHRASE_PAD_TICKS)
        if idx + 1 < len(merged):
            next_is_p2t = _has_pitched_to_talkie_transition(
                curr_sp.start_tick,
                curr_sp.end_tick,
                merged[idx + 1].start_tick,
                merged[idx + 1].end_tick,
            )
            next_req_gap = 120 if next_is_p2t else MIN_PHRASE_GAP_TICKS
            hard_end_cap = merged[idx + 1].start_tick - next_req_gap
            max_allowed_end = merged[idx + 1].start_tick - 120
        else:
            hard_end_cap = max_end_tick if max_end_tick is not None else (curr_sp.end_tick + TICKS_PER_BEAT)
            max_allowed_end = hard_end_cap

        min_valid_end = max(curr_sp.start_tick + MIN_PHRASE_TICKS, max_nt + MIN_TUBE_PAD)
        if curr_sp.end_tick < min_valid_end:
            curr_sp.end_tick = min(min_valid_end, hard_end_cap) if hard_end_cap >= (max_nt + MIN_TUBE_PAD) else min_valid_end
        if idx + 1 < len(merged) and curr_sp.end_tick > hard_end_cap:
            curr_sp.end_tick = max(max_nt + MIN_TUBE_PAD, hard_end_cap)
            if curr_sp.end_tick > merged[idx + 1].start_tick - next_req_gap:
                # Never allow overlapping MIDI 105 phrase markers
                curr_sp.end_tick = min(curr_sp.end_tick, merged[idx + 1].start_tick - MIN_PHRASE_GAP_TICKS)

        if (curr_sp.end_tick - curr_sp.start_tick) <= MAX_ENSEMBLE_PHRASE_TICKS:
            max_allowed_end = min(max_allowed_end, curr_sp.start_tick + MAX_ENSEMBLE_PHRASE_TICKS)

        if max_allowed_end >= min_valid_end:
            search_hi = min(max_allowed_end, curr_sp.end_tick + TICKS_PER_BEAT)
            first_240 = ((min_valid_end + 239) // 240) * 240
            strong_cands = [t_c for t_c in range(first_240, search_hi + 1, 240) if t_c >= min_valid_end]
            if strong_cands:
                # Prefer closest strong beat to natural padded end, breaking ties in favor of quarter-note beats (% 480 == 0)
                best_strong = min(
                    strong_cands,
                    key=lambda t_c: (abs(t_c - curr_sp.end_tick), 0 if (t_c % TICKS_PER_BEAT == 0) else 1),
                )
                curr_sp.end_tick = int(best_strong)

        # Synchronize phrase start_sec / end_sec to finalized MIDI 105 ticks so OD rest-gap checks are exact
        if has_beat_grid:
            curr_sp.start_sec = _tick_to_sec_final(curr_sp.start_tick)
            curr_sp.end_sec = _tick_to_sec_final(curr_sp.end_tick)
        else:
            curr_sp.start_sec = float(curr_sp.start_sec) + (int(curr_sp.start_tick) - orig_start_tick) * sec_per_tick_fallback
            curr_sp.end_sec = float(curr_sp.end_sec) + (int(curr_sp.end_tick) - orig_end_tick) * sec_per_tick_fallback

    # Re-verify whole-word talkie `^` vs `#` per finalized MIDI 105 phrase and apply RBN capitalization
    enforce_word_talkie_consistency(tubes, phrase_spans=merged)
    apply_phrase_lyric_capitalization(tubes, merged)
    if extra_harmony_tubes:
        enforce_word_talkie_consistency(extra_harmony_tubes, phrase_spans=merged)
        apply_phrase_lyric_capitalization(extra_harmony_tubes, merged)

    # Vocal Range Shift ('%' + MIDI 0 C-2 marker in inter-phrase gap when pitch shifts >= 26 / > 26 semitones)
    for idx in range(len(merged) - 1):
        curr_sp = merged[idx]
        next_sp = merged[idx + 1]
        curr_lead = _notes_in_span(tubes, curr_sp.start_tick, curr_sp.end_tick)
        next_lead = _notes_in_span(tubes, next_sp.start_tick, next_sp.end_tick)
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
            combined_span = max(p_curr + p_next) - min(p_curr + p_next)
            if abs(med_next - med_curr) >= 26.0 or (
                combined_span > 26 and abs(float(np.mean(p_next)) - float(np.mean(p_curr))) >= 14.0
            ):
                curr_sp.range_shift_after = True
                non_melisma_curr = [n for n in curr_lead if n.lyric != "+"]
                target_lead_note = max(
                    non_melisma_curr if non_melisma_curr else curr_lead,
                    key=lambda n: (n.start_tick, n.end_tick),
                )
                if not str(target_lead_note.lyric).endswith(("%", "$", "+")):
                    target_lead_note.lyric = f"{target_lead_note.lyric}%"

    # Select Overdrive phrases evenly across the song (max 7 per song) requiring >= 0.62s finalized rest gap
    # on BOTH ensemble phrases and lead-vocal phrases (so PART VOCALS and HARM1 stay 100% OD-synchronized).
    od_gap_req = max(float(MIN_OVERDRIVE_GAP_SEC), 0.62 if has_beat_grid else float(MIN_OVERDRIVE_GAP_SEC))
    lead_phrase_indices = [
        idx
        for idx, sp in enumerate(merged)
        if any(sp.start_tick <= n.start_tick and n.end_tick <= sp.end_tick for n in tubes)
    ]
    lead_next_start: Dict[int, float] = {}
    for li_pos in range(len(lead_phrase_indices) - 1):
        cur_i = lead_phrase_indices[li_pos]
        nxt_i = lead_phrase_indices[li_pos + 1]
        lead_next_start[cur_i] = float(merged[nxt_i].start_sec)

    eligible_od_indices: List[int] = []
    for idx in range(len(merged) - 1):
        if idx not in lead_next_start:
            continue
        ens_rest_sec = float(merged[idx + 1].start_sec) - float(merged[idx].end_sec)
        lead_rest_sec = float(lead_next_start[idx]) - float(merged[idx].end_sec)
        if min(ens_rest_sec, lead_rest_sec) >= od_gap_req:
            eligible_od_indices.append(idx)

    if eligible_od_indices:
        max_od = 7
        min_phrase_step = max(3, len(merged) // 8)
        chosen: List[int] = []
        last_od_idx = -min_phrase_step
        for idx in eligible_od_indices:
            if len(chosen) >= max_od:
                break
            if idx - last_od_idx >= min_phrase_step:
                chosen.append(idx)
                last_od_idx = idx
        # If song had few large gaps and we got < 4 OD phrases, relax step down to 3
        if len(chosen) < 4 and min_phrase_step > 3:
            chosen = []
            last_od_idx = -3
            for idx in eligible_od_indices:
                if len(chosen) >= max_od:
                    break
                if idx - last_od_idx >= 3:
                    chosen.append(idx)
                    last_od_idx = idx
        for idx in chosen:
            merged[idx].is_overdrive = True

    return merged


def snap_harmony_to_lead_tubes(
    lead_tubes: List[VocalNoteTube],
    harm_tubes: List[VocalNoteTube],
    snap_window_ticks: int = 60,
) -> List[VocalNoteTube]:
    """
    Implements Rock Band / YARG 'Block Harmony' timing alignment (Part 5.4):
    - When a HARM2 note onset is within ±60 ticks of a HARM1/Lead note onset,
      locks HARM2's start AND end ticks (and lyric token) to match HARM1 exactly.
    - When HARM2 sings an independent overlapping counter-lyric, appends '$' to suppress
      Static Vocals HUD text collision.
    """
    if not harm_tubes or not lead_tubes:
        return harm_tubes

    snapped: List[VocalNoteTube] = []
    for h in sorted(harm_tubes, key=lambda x: x.start_tick):
        if not h.unpitched:
            h.midi_pitch = int(np.clip(int(h.midi_pitch), PITCH_MIN, PITCH_MAX))
        best_lead = min(lead_tubes, key=lambda l: abs(l.start_tick - h.start_tick))
        tick_diff = abs(best_lead.start_tick - h.start_tick)

        if tick_diff <= snap_window_ticks:
            h.start_tick = int(best_lead.start_tick)
            h.end_tick = max(int(best_lead.end_tick), h.start_tick + GRID_128TH)
            h.phrase_id = best_lead.phrase_id
            # Mirror lead syllable text on synchronized block harmonies; preserve genuine unisons backed by pitch evidence
            if not h.unpitched and best_lead.lyric != "+":
                h.lyric = str(best_lead.lyric).rstrip("%")
        else:
            h.end_tick = max(h.start_tick + GRID_128TH, h.end_tick)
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
            if h.start_tick < prev.end_tick + GRID_128TH:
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
    is_independent_backing_stem: bool = False,
    precomputed_cqt_mag: Optional[np.ndarray] = None,
) -> List[VocalNoteTube]:
    """
    General Parallel-Interval Vocal Duet Detector for HARM2:
      - Computes a 12-bins-per-octave CQT magnitude matrix on `y_vox` from `PITCH_MIN (36)`
        to `PITCH_MAX (83)` (or reuses `precomputed_cqt_mag` when provided).
      - On a composite vocal stem (`is_independent_backing_stem=False`), searches intervals
        that cannot be single-voice upper harmonic overtones (`+3, +4, +5, +8, +9, -3, -4, -5, -8, -9, -12`).
      - On an isolated `vocals_backing.wav` stem (`is_independent_backing_stem=True`), also
        permits genuine unisons, octaves, and fifths (`0, +12, -12, +7, -7`).
    """
    if (precomputed_cqt_mag is None and (y_vox is None or len(y_vox) < hop_length * 4)) or not lead_tubes:
        return []

    n_bins = PITCH_MAX - PITCH_MIN + 1
    if precomputed_cqt_mag is not None:
        cqt_mag = precomputed_cqt_mag
    else:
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

    candidate_offsets: Tuple[int, ...] = (
        (0, 3, 4, 5, 7, 8, 9, 12, -3, -4, -5, -7, -8, -9, -12)
        if is_independent_backing_stem
        else (3, 4, 5, 8, 9, -3, -4, -5, -8, -9, -12)
    )
    n_frames = cqt_mag.shape[1]
    duet_tubes: List[VocalNoteTube] = []
    harmonized_lead_indices: set[int] = set()

    for idx_lt, tube in enumerate(lead_tubes):
        if tube.unpitched:
            continue
        if str(tube.lyric).strip() == "+":
            if (idx_lt - 1) not in harmonized_lead_indices or lead_tubes[idx_lt - 1].phrase_id != tube.phrase_id:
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
        if e_lead <= 1e-6 and not is_independent_backing_stem:
            b_lo = max(0, b_lead - 1)
            b_hi = min(n_bins, b_lead + 2)
            e_lead = float(np.max(med_spec[b_lo:b_hi]))
        spec_peak = float(np.max(med_spec))
        ref_energy = (0.25 * spec_peak) if is_independent_backing_stem else e_lead
        if ref_energy <= 1e-5:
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

        req_ratio = 0.50 if is_independent_backing_stem else 0.34
        if best_d_sem is not None and best_e_harm >= req_ratio * ref_energy:
            harm_pitch = int(np.clip(int(tube.midi_pitch) + best_d_sem, PITCH_MIN, PITCH_MAX))
            clean_harm_lyr = str(tube.lyric).rstrip("#^")
            duet_tubes.append(
                VocalNoteTube(
                    start_sec=float(tube.start_sec),
                    end_sec=float(tube.end_sec),
                    midi_pitch=harm_pitch,
                    lyric=clean_harm_lyr or "ah",
                    phrase_id=int(tube.phrase_id),
                    unpitched=False,
                    start_tick=int(tube.start_tick),
                    end_tick=int(tube.end_tick),
                )
            )
            harmonized_lead_indices.add(idx_lt)

    return duet_tubes


def _estimate_tube_f0_and_acoustics(
    y_vox: Optional[np.ndarray],
    sr: int,
    t0_sec: float,
    t1_sec: float,
    fallback_midi: float,
) -> tuple[float, float, float, float, float]:
    """
    Measure RMS, continuous MIDI pitch (parabolic FFT peak in 85-1100 Hz),
    vowel formant concentration ratio (300-2800 Hz vs >2800 Hz), peak frequency,
    and spectral centroid over `[t0_sec, t1_sec]`.
    """
    if y_vox is None or len(y_vox) == 0 or sr <= 0:
        return 0.0, float(fallback_midi), 1.0, float(librosa.midi_to_hz(fallback_midi)), 1000.0
    i0 = max(0, min(len(y_vox), int(round(t0_sec * float(sr)))))
    i1 = max(i0, min(len(y_vox), int(round(t1_sec * float(sr)))))
    seg = np.asarray(y_vox[i0:i1], dtype=np.float64)
    if seg.size < 64:
        return 0.0, float(fallback_midi), 1.0, float(librosa.midi_to_hz(fallback_midi)), 1000.0

    rms = float(np.sqrt(np.mean(seg ** 2)))
    n_fft = 1 << int(np.ceil(np.log2(max(4096, seg.size))))
    win = np.hanning(seg.size)
    spec = np.abs(np.fft.rfft(seg * win, n=n_fft))
    pwr = spec ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))

    valid_m = freqs >= 80.0
    tot_p = float(np.sum(pwr[valid_m])) + 1e-18
    f_peak = float(freqs[int(np.argmax(pwr))]) if pwr.size > 0 else 440.0
    f_cent = float(np.sum(freqs[valid_m] * pwr[valid_m]) / tot_p)

    e_formant = float(np.sum(pwr[(freqs >= 300.0) & (freqs <= 2800.0)]))
    e_hi = float(np.sum(pwr[freqs > 2800.0]))
    e_sub = float(np.sum(pwr[(freqs >= 85.0) & (freqs < 300.0)]))
    # Include fundamental support below 300 Hz cleanly in formant-vs-bleed numerator so warm choir
    # fundamentals (150-300 Hz) are not penalized against >2800 Hz flute/violin partials
    formant_ratio = (e_formant + 0.5 * e_sub) / max(e_formant + 0.5 * e_sub + e_hi, 1e-18)

    vox_mask = (freqs >= 85.0) & (freqs <= 1150.0)
    vox_bins = np.where(vox_mask)[0]
    midi_est = float(fallback_midi)
    if vox_bins.size > 0:
        sub_p = pwr[vox_bins]
        rel_pk = int(np.argmax(sub_p))
        pk_bin = int(vox_bins[rel_pk])
        if 1 <= pk_bin < (len(pwr) - 1):
            alpha = float(np.log(max(pwr[pk_bin - 1], 1e-24)))
            beta = float(np.log(max(pwr[pk_bin], 1e-24)))
            gamma = float(np.log(max(pwr[pk_bin + 1], 1e-24)))
            denom = alpha - 2.0 * beta + gamma
            shift = 0.5 * (alpha - gamma) / denom if abs(denom) > 1e-12 else 0.0
            f0_hz = float(freqs[pk_bin]) + float(np.clip(shift, -0.5, 0.5)) * (float(sr) / float(n_fft))
        else:
            f0_hz = float(freqs[pk_bin])
        e_vox_band = float(np.sum(pwr[vox_bins]))
        if e_vox_band >= 0.05 * tot_p and f0_hz >= 80.0:
            midi_est = float(librosa.hz_to_midi(f0_hz))

    return rms, midi_est, float(formant_ratio), f_peak, f_cent


def apply_choral_harmony_guardrails(
    harm_tubes: List[VocalNoteTube],
    lead_tubes: List[VocalNoteTube],
    y_vox: Optional[np.ndarray],
    sr: int,
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
    y_lead_ref: Optional[np.ndarray] = None,
    lrc_onset_ticks: Optional[set[int]] = None,
    pitch_hysteresis_cents: float = 65.0,
    max_merge_gap_ms: float = 120.0,
    min_note_dur_ms: float = 200.0,
    orphan_lead_silence_sec: float = 0.80,
    orphan_max_rms_drop_db: float = 12.0,
) -> List[VocalNoteTube]:
    """
    Choral `HARM2`/`HARM3` De-Jitter & String-Bleed Gate (opt-in `--choral-harmonies` / `--orchestral-drums`):
      1. Violin/Flute Bleed & Relative-RMS Gate on Orphan `HARM2`:
         Whenever `HARM1` is silent (`> 0.80s` away from any `lead_tube`), rejects candidates > 12 dB
         below median `HARM1` RMS or failing the 300-2800 Hz vocal formant-vs-bleed spectral gate.
      2. Un-Lyriced `HARM2`/`HARM3` Vibrato Coalescing:
         Outside consonant-articulated `.lrc` syllable onsets, merges adjacent tubes within `<= 120 ms`
         and `<= ±65 cents` (or `<= 1` semitone) into smooth sustained tubes (`>= 200 ms` min duration).
      3. Clean RB3 Choir Lyrics:
         Tags surviving orphan choir-only tubes as clean `"Ooh"` (`centroid < 900 Hz`) or `"Ahh"` (`>= 900 Hz`).
    """
    if not harm_tubes:
        return []

    has_grid = beat_times is not None and beat_ticks is not None and len(beat_times) >= 2 and len(beat_ticks) == len(beat_times)

    def _tk_to_sec(tk_val: int) -> float:
        if has_grid:
            return float(np.interp(float(tk_val), beat_ticks, beat_times))
        return float(tk_val) / (2.0 * float(TICKS_PER_BEAT))

    # Reference median HARM1 vocal RMS across lead tubes
    ref_audio = y_lead_ref if (y_lead_ref is not None and len(y_lead_ref) > 0) else y_vox
    lead_rms_samples: list[float] = []
    if ref_audio is not None and len(ref_audio) > 0:
        for lt in lead_tubes:
            r_l, _, _, _, _ = _estimate_tube_f0_and_acoustics(
                ref_audio, sr, float(lt.start_sec), float(lt.end_sec), float(lt.midi_pitch)
            )
            if r_l > 1e-6:
                lead_rms_samples.append(r_l)
        if not lead_rms_samples and len(ref_audio) >= 512:
            fr_r = librosa.feature.rms(y=ref_audio, hop_length=HOP_LENGTH)[0]
            pos_r = fr_r[fr_r > 1e-5]
            if pos_r.size > 0:
                lead_rms_samples.append(float(np.percentile(pos_r, 85)))
    median_harm1_rms = float(np.median(lead_rms_samples)) if lead_rms_samples else 0.0

    lead_intervals_sec = [(float(lt.start_sec), float(lt.end_sec)) for lt in lead_tubes]

    def _dist_to_lead_sec(t0_s: float, t1_s: float) -> float:
        if not lead_intervals_sec:
            return 999.0
        best_d = 999.0
        for ls, le in lead_intervals_sec:
            if ls <= t1_s and t0_s <= le:
                return 0.0
            d = min(abs(t0_s - le), abs(ls - t1_s))
            if d < best_d:
                best_d = d
        return best_d

    generic_tokens = {"ah$", "ah", "ahh", "ahh$", "ooh", "ooh$", "+"}

    def _is_lrc_articulated(tube: VocalNoteTube) -> bool:
        if lrc_onset_ticks is None:
            return False
        tok_low = str(tube.lyric).strip().lower()
        if tok_low in generic_tokens:
            return False
        return any(abs(int(tube.start_tick) - int(lt_tk)) <= 60 for lt_tk in lrc_onset_ticks)

    # 1. Orphan Bleed & Relative-RMS Gate
    sorted_in = sorted(harm_tubes, key=lambda x: (int(x.start_tick), float(x.start_sec)))
    filtered_items: list[dict] = []
    for h in sorted_in:
        t0_s = float(h.start_sec) if float(h.end_sec) > float(h.start_sec) else _tk_to_sec(int(h.start_tick))
        t1_s = float(h.end_sec) if float(h.end_sec) > float(h.start_sec) else _tk_to_sec(int(h.end_tick))
        if t1_s <= t0_s:
            t1_s = t0_s + 0.05
        rms_h, f0_midi, form_ratio, f_peak, f_cent = _estimate_tube_f0_and_acoustics(
            y_vox, sr, t0_s, t1_s, float(h.midi_pitch)
        )
        dist_lead = _dist_to_lead_sec(t0_s, t1_s)
        is_orphan = dist_lead > float(orphan_lead_silence_sec)
        if is_orphan and (y_vox is not None and len(y_vox) > 0):
            if median_harm1_rms > 1e-6 and rms_h > 0.0:
                drop_db = 20.0 * float(np.log10(median_harm1_rms / max(rms_h, 1e-12)))
                if drop_db > float(orphan_max_rms_drop_db):
                    continue
            elif median_harm1_rms > 1e-6 and rms_h <= 1e-6:
                continue
            if form_ratio < 0.60 or f_peak > 2200.0 or f_cent > 2400.0:
                continue

        filtered_items.append({
            "tube": VocalNoteTube(
                lyric=str(h.lyric),
                midi_pitch=int(np.clip(int(h.midi_pitch), PITCH_MIN, PITCH_MAX)),
                start_sec=t0_s,
                end_sec=t1_s,
                start_tick=int(h.start_tick),
                end_tick=int(h.end_tick),
                unpitched=bool(h.unpitched),
                phrase_id=int(h.phrase_id),
            ),
            "lrc_art": _is_lrc_articulated(h),
            "f0_samples": [(f0_midi, max(0.02, t1_s - t0_s))],
            "cent_samples": [(f_cent, max(0.02, t1_s - t0_s))],
            "rms": rms_h,
            "is_orphan": is_orphan,
        })

    if not filtered_items:
        return []

    # 2. Un-Lyriced Vibrato Coalescing & +-65 cent Hysteresis
    hyst_st = float(pitch_hysteresis_cents) / 100.0
    max_gap_s = float(max_merge_gap_ms) / 1000.0
    coalesced: list[dict] = []

    def _weighted_center(pairs: list[tuple[float, float]]) -> float:
        w_sum = sum(w for _, w in pairs)
        if w_sum <= 1e-9:
            return float(pairs[0][0])
        return float(sum(v * w for v, w in pairs) / w_sum)

    for item in filtered_items:
        cur_t = item["tube"]
        cur_f0 = _weighted_center(item["f0_samples"])
        if not coalesced:
            coalesced.append(item)
            continue

        prev_item = coalesced[-1]
        prev_t = prev_item["tube"]
        gap_s = float(cur_t.start_sec) - float(prev_t.end_sec)
        anchor_f0 = _weighted_center(prev_item["f0_samples"])

        can_merge = (
            (not item["lrc_art"])
            and (not cur_t.unpitched)
            and (not prev_t.unpitched)
            and (gap_s <= max_gap_s)
            and (
                abs(cur_f0 - anchor_f0) <= hyst_st
                or abs(int(cur_t.midi_pitch) - int(prev_t.midi_pitch)) <= 1
                and abs(cur_f0 - anchor_f0) <= 1.15
            )
        )
        if can_merge:
            prev_t.end_sec = max(float(prev_t.end_sec), float(cur_t.end_sec))
            prev_t.end_tick = max(int(prev_t.end_tick), int(cur_t.end_tick))
            prev_item["f0_samples"].extend(item["f0_samples"])
            prev_item["cent_samples"].extend(item["cent_samples"])
            prev_item["is_orphan"] = bool(prev_item["is_orphan"] and item["is_orphan"])
            new_center = _weighted_center(prev_item["f0_samples"])
            prev_t.midi_pitch = int(np.clip(int(round(new_center)), PITCH_MIN, PITCH_MAX))
        else:
            coalesced.append(item)

    # 3. Minimum 200 ms duration gate on un-lyriced tubes & Clean Choir Lyrics (Ooh / Ahh)
    min_dur_s = float(min_note_dur_ms) / 1000.0
    final_tubes: List[VocalNoteTube] = []
    for item in coalesced:
        t_obj = item["tube"]
        dur_s = float(t_obj.end_sec) - float(t_obj.start_sec)
        if (not item["lrc_art"]) and (dur_s < min_dur_s):
            continue
        if item["is_orphan"]:
            mean_cent = _weighted_center(item["cent_samples"])
            t_obj.lyric = "Ooh" if mean_cent < 900.0 else "Ahh"
        elif str(t_obj.lyric).strip().lower() in ("ah$", "ah", ""):
            mean_cent = _weighted_center(item["cent_samples"])
            base_w = "Ooh" if mean_cent < 900.0 else "Ahh"
            overlaps_l = any(ls <= t_obj.end_sec and t_obj.start_sec <= le for ls, le in lead_intervals_sec)
            t_obj.lyric = f"{base_w}$" if overlaps_l else base_w
        final_tubes.append(t_obj)

    for i_f in range(len(final_tubes) - 1):
        cur_f = final_tubes[i_f]
        nxt_f = final_tubes[i_f + 1]
        min_gap_t = GRID_128TH
        if int(cur_f.end_tick) > int(nxt_f.start_tick) - min_gap_t:
            cur_f.end_tick = max(int(cur_f.start_tick) + GRID_128TH, int(nxt_f.start_tick) - min_gap_t)
            if int(cur_f.end_tick) > int(nxt_f.start_tick):
                cur_f.end_tick = max(int(cur_f.start_tick) + 1, int(nxt_f.start_tick) - 1)
            cur_f.end_sec = min(float(cur_f.end_sec), max(float(cur_f.start_sec) + 0.01, float(nxt_f.start_sec) - 0.015))

    return final_tubes


def extract_choral_harmony_tubes_from_audio(
    y_vox: np.ndarray,
    sr: int,
    beat_times: np.ndarray,
    beat_ticks: np.ndarray,
    lead_tubes: List[VocalNoteTube],
    y_lead_ref: Optional[np.ndarray] = None,
    lrc_onset_ticks: Optional[set[int]] = None,
    global_bpm: float = 120.0,
) -> List[VocalNoteTube]:
    """
    Pure-DSP extractor + Choral Guardrail wrapper for backing-vocal / choir stems:
      Segments active pitch regions into quantized note candidates, then passes them
      through `apply_choral_harmony_guardrails(...)` to coalesce vibrato stair-stepping
      into sustained tubes and gate out quiet high-register instrumental bleed.
    """
    if y_vox is None or len(y_vox) < 512:
        return []
    arr = np.asarray(y_vox, dtype=np.float64)
    hop = max(256, int(round(0.025 * float(sr))))
    win_len = max(1024, 1 << int(np.ceil(np.log2(0.060 * float(sr)))))
    n_frames = max(1, (arr.size - hop) // hop + 1)
    frame_sec = float(hop) / float(sr)

    frm_rms = np.zeros(n_frames, dtype=np.float64)
    frm_midi = np.full(n_frames, np.nan, dtype=np.float64)
    hann = np.hanning(win_len)
    n_fft = max(4096, win_len * 2)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    band_m = (freqs >= 85.0) & (freqs <= 4800.0)
    b_indices = np.where(band_m)[0]

    for i in range(n_frames):
        s0 = i * hop
        s1 = min(arr.size, s0 + win_len)
        seg = arr[s0:s1]
        if seg.size < 64:
            continue
        r = float(np.sqrt(np.mean(seg ** 2)))
        frm_rms[i] = r
        if r < 1e-4:
            continue
        if seg.size < win_len:
            seg_w = np.pad(seg, (0, win_len - seg.size)) * hann
        else:
            seg_w = seg[:win_len] * hann
        pwr = np.abs(np.fft.rfft(seg_w, n=n_fft)) ** 2
        if b_indices.size > 0:
            pk = int(b_indices[int(np.argmax(pwr[b_indices]))])
            f_pk = float(freqs[pk])
            if f_pk > 0.0:
                frm_midi[i] = float(librosa.hz_to_midi(f_pk))

    max_rms = float(np.max(frm_rms)) if frm_rms.size else 0.0
    if max_rms <= 1e-5:
        return []
    act_mask = (frm_rms >= max(0.001, 0.035 * max_rms)) & np.isfinite(frm_midi)
    if not np.any(act_mask):
        return []

    # Build initial raw un-coalesced micro-note chunks across active frames
    raw_cands: List[VocalNoteTube] = []
    idx = 0
    while idx < n_frames:
        if not act_mask[idx]:
            idx += 1
            continue
        cur_int_m = int(np.clip(round(float(frm_midi[idx])), PITCH_MIN, PITCH_MAX))
        j = idx + 1
        while j < n_frames and act_mask[j] and int(np.clip(round(float(frm_midi[j])), PITCH_MIN, PITCH_MAX)) == cur_int_m:
            # Split into ~180 ms micro-chunks initially when long, simulating acoustic vibrato/onset chopping
            if (j - idx) * frame_sec >= 0.180:
                break
            j += 1
        t0_s = float(idx) * frame_sec
        t1_s = max(t0_s + 0.04, float(j) * frame_sec)
        tk0 = sec_to_quantized_tick(t0_s, beat_times, beat_ticks, global_bpm)
        tk1 = max(tk0 + GRID_64TH, sec_to_quantized_tick(t1_s, beat_times, beat_ticks, global_bpm))
        raw_cands.append(
            VocalNoteTube(
                lyric="Ahh",
                midi_pitch=cur_int_m,
                start_sec=t0_s,
                end_sec=t1_s,
                start_tick=tk0,
                end_tick=tk1,
                unpitched=False,
                phrase_id=0,
            )
        )
        idx = j

    return apply_choral_harmony_guardrails(
        harm_tubes=raw_cands,
        lead_tubes=lead_tubes,
        y_vox=arr,
        sr=sr,
        beat_times=beat_times,
        beat_ticks=beat_ticks,
        y_lead_ref=y_lead_ref,
        lrc_onset_ticks=lrc_onset_ticks,
    )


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

    # 1. Add MIDI 105 Phrase Markers, MIDI 116 Overdrive Markers, and MIDI 0 Range Shift Markers
    # On PART VOCALS and HARM2, emit MIDI 105 only on phrases containing >= 1 note on that track
    # (HARM1 retains full ensemble_phrases so HARM2-only call-and-response phrases stay covered).
    if track_name in ("PART VOCALS", "HARM2"):
        active_phrase_spans = [
            sp
            for sp in phrase_spans
            if any(sp.start_tick <= n.start_tick and n.end_tick <= sp.end_tick for n in tubes)
        ]
    else:
        active_phrase_spans = list(phrase_spans)

    for idx_sp, sp in enumerate(active_phrase_spans):
        p_len = max(MIN_PHRASE_TICKS, sp.end_tick - sp.start_tick)
        has_percent_in_sp = any(
            sp.start_tick <= n.start_tick and n.end_tick <= sp.end_tick and str(n.lyric).endswith("%")
            for n in tubes
        )
        want_rs = (getattr(sp, "range_shift_after", False) or has_percent_in_sp) and (
            (idx_sp + 1) < len(active_phrase_spans)
        )
        if want_rs:
            next_sp_start = int(active_phrase_spans[idx_sp + 1].start_tick)
            last_note_end = max(
                [int(n.end_tick) for n in tubes if sp.start_tick <= n.start_tick and n.end_tick <= sp.end_tick]
                + [int(sp.start_tick) + MIN_PHRASE_TICKS]
            )
            if (next_sp_start - int(sp.start_tick + p_len)) < GRID_128TH and p_len > MIN_PHRASE_TICKS:
                trimmed_len = max(MIN_PHRASE_TICKS, last_note_end - int(sp.start_tick), next_sp_start - GRID_128TH - int(sp.start_tick))
                if trimmed_len < p_len:
                    p_len = trimmed_len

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
        if want_rs:
            gap_start = int(sp.start_tick + p_len)
            gap_end = int(active_phrase_spans[idx_sp + 1].start_tick)
            avail = gap_end - gap_start
            if avail >= GRID_128TH:
                if avail >= 30:
                    rs_t = gap_start + max(0, (avail - 30) // 2)
                    rs_len = min(30, gap_end - rs_t)
                else:
                    rs_t = gap_start
                    rs_len = avail
                ev_list.append(
                    NoteEvent(
                        t=int(rs_t),
                        n=Pitch(PITCH_RANGE_SHIFT),
                        L=int(rs_len),
                        v=100,
                        nv=0,
                        tk=track_num,
                        ch=channel,
                    )
                )

    # 2. Add M_LYRIC MetaEvents and NoteEvents (36-83) at identical start_tick
    for n in tubes:
        note_len = max(GRID_128TH, n.end_tick - n.start_tick)
        if n.unpitched or str(n.lyric).rstrip("%$").endswith(("#", "^")):
            out_pitch = PITCH_TALKIE_DEFAULT
        else:
            out_pitch = int(np.clip(int(n.midi_pitch), PITCH_MIN, PITCH_MAX))
        ev_list.append(
            MetaEvent(int(n.start_tick), M_LYRIC, str(n.lyric), tk=track_num)
        )
        ev_list.append(
            NoteEvent(
                t=int(n.start_tick),
                n=Pitch(out_pitch),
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
    prev_ended_sentence_by_pid: Dict[int, bool] = {}

    for tw in timed_words:
        is_first_in_phrase = tw.phrase_id not in seen_phrases
        seen_phrases.add(tw.phrase_id)
        should_cap = is_first_in_phrase or prev_ended_sentence_by_pid.get(tw.phrase_id, False)
        syls = formatter.clean_and_syllabify_word(tw.text, is_phrase_start=should_cap)
        if not syls:
            continue
        last_syl_core = syls[-1].rstrip("-=")
        prev_ended_sentence_by_pid[tw.phrase_id] = last_syl_core.endswith(("?", "!"))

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
    lyrics_guard: str = "",
    _out_meta: Optional[dict] = None,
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
            lyrics_guard=lyrics_guard,
        )
        if bundle is not None and _out_meta is not None and getattr(bundle, "source_tier", ""):
            _out_meta["source_tier"] = bundle.source_tier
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
        back_stem_path = (
            os.path.join(stem_dir, "vocals_backing.wav")
            if (stem_dir and os.path.isdir(stem_dir))
            else None
        )
        has_separate_backing = bool(
            back_stem_path
            and os.path.isfile(back_stem_path)
            and os.path.abspath(wav_path) != os.path.abspath(back_stem_path)
        )
        if has_separate_backing and back_stem_path is not None:
            gate_b_paren = evaluate_vocal_activity_gate(
                back_stem_path, stem_dir, force_instrumental=False, is_backing_stem=True
            )
            if gate_b_paren.get("active"):
                b_spans = [
                    (float(w.start_sec), float(w.end_sec)) for w in backing_words
                ]
                f0_b, vp_b, flat_b = extractor.extract_clean_f0(
                    gate_b_paren["y_vox"], phrase_spans=b_spans
                )
                rms_b = librosa.feature.rms(
                    y=gate_b_paren["y_formant"], frame_length=1024, hop_length=HOP_LENGTH
                )[0]
                raw_paren = _words_to_quantized_tubes(
                    backing_words,
                    formatter,
                    extractor,
                    f0_b,
                    vp_b,
                    flat_b,
                    rms_b,
                    beat_times,
                    beat_ticks,
                    global_bpm,
                    pitch_shift_semitones=0,
                )
                for pt_cand in raw_paren:
                    if pt_cand.unpitched:
                        continue
                    f0_i = max(0, int(round(pt_cand.start_sec / FRAME_SEC)))
                    f1_i = min(len(rms_b), max(f0_i + 1, int(round(pt_cand.end_sec / FRAME_SEC))))
                    if f1_i > f0_i:
                        loc_vp = float(np.max(vp_b[f0_i:f1_i])) if f1_i <= len(vp_b) else 0.0
                        loc_rms = float(np.median(rms_b[f0_i:f1_i]))
                        if loc_vp >= 0.25 and loc_rms >= 1e-4:
                            paren_harm_tubes.append(pt_cand)
        else:
            raw_paren = _words_to_quantized_tubes(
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
                pitch_shift_semitones=0,
            )
            active_rms_vals = rms_env[rms_env > 1e-4]
            active_med_rms = float(np.median(active_rms_vals)) if active_rms_vals.size > 0 else 1e-3
            paren_cqt_mag: Optional[np.ndarray] = None
            for pt_cand in raw_paren:
                if pt_cand.unpitched:
                    continue
                f0_i = max(0, int(round(pt_cand.start_sec / FRAME_SEC)))
                f1_i = min(len(rms_env), max(f0_i + 1, int(round(pt_cand.end_sec / FRAME_SEC))))
                if f1_i <= f0_i:
                    continue
                loc_vp = float(np.max(voiced_probs[f0_i:f1_i])) if f1_i <= len(voiced_probs) else 0.0
                loc_rms = float(np.median(rms_env[f0_i:f1_i]))
                if loc_vp < 0.25 or loc_rms < 1e-4:
                    continue
                overlapping_leads = [
                    l_t
                    for l_t in lead_tubes
                    if l_t.start_tick < pt_cand.end_tick and pt_cand.start_tick < l_t.end_tick
                ]
                if not overlapping_leads:
                    # Genuine call-and-response / echo syllable with independent acoustic span
                    paren_harm_tubes.append(pt_cand)
                else:
                    # Precompute full-song vocal CQT once across all parenthetical overlap checks (O(1))
                    if paren_cqt_mag is None and y_vox is not None and len(y_vox) >= HOP_LENGTH * 4:
                        paren_cqt_mag = np.abs(
                            librosa.cqt(
                                y=y_vox,
                                sr=SR,
                                hop_length=HOP_LENGTH,
                                fmin=float(librosa.midi_to_hz(PITCH_MIN)),
                                n_bins=(PITCH_MAX - PITCH_MIN + 1),
                                bins_per_octave=12,
                            )
                        )
                    # Require independent secondary harmonic CQT peak for pitched non-unison harmonies;
                    # otherwise preserve genuine unison on explicit parenthetical backing lyrics only when
                    # backed by strong voiced stem evidence (never inventing a +3 semitone shift), and omit uncertain notes.
                    duet_ev = detect_parallel_duet_harmonies(
                        y_vox,
                        overlapping_leads,
                        sr=SR,
                        hop_length=HOP_LENGTH,
                        precomputed_cqt_mag=paren_cqt_mag,
                    )
                    if duet_ev:
                        best_d = min(
                            duet_ev,
                            key=lambda d_t: abs(int(d_t.start_tick) - int(pt_cand.start_tick)),
                        )
                        pt_cand.midi_pitch = int(best_d.midi_pitch)
                        paren_harm_tubes.append(pt_cand)
                    elif loc_vp >= 0.50 and loc_rms >= max(1e-3, 0.20 * active_med_rms):
                        nearest_ol = min(
                            overlapping_leads,
                            key=lambda l_t: abs(int(l_t.start_tick) - int(pt_cand.start_tick)),
                        )
                        if abs(int(pt_cand.midi_pitch) - int(nearest_ol.midi_pitch)) <= 1:
                            pt_cand.midi_pitch = int(nearest_ol.midi_pitch)
                            paren_harm_tubes.append(pt_cand)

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
    lyrics_guard: str = "",
    choral_harmonies: bool = False,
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
    composite_vox_wav = os.path.join(stem_dir, "vocals.wav")
    if not os.path.exists(lead_wav) or (resolved_lyrics_path is not None and os.path.exists(composite_vox_wav)):
        lead_wav = composite_vox_wav
    backing_wav = os.path.join(stem_dir, "vocals_backing.wav")

    companion_gate_cache: dict = {}
    gate_lead = evaluate_vocal_activity_gate(
        lead_wav,
        stem_dir,
        force_instrumental=force_instrumental,
        is_backing_stem=False,
        _companion_cache=companion_gate_cache,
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

    vox_align_meta: dict = {}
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
        lyrics_guard=lyrics_guard,
        _out_meta=vox_align_meta,
    )
    if "CTC Fallback" in str(vox_align_meta.get("source_tier", "")):
        lyric_tier = str(vox_align_meta["source_tier"])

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
    gate_back: Optional[dict] = None
    lrc_onset_set: Optional[set[int]] = (
        {int(l.start_tick) for l in lead_tubes} if resolved_lyrics_path is not None else None
    )
    if os.path.exists(backing_wav):
        gate_back = evaluate_vocal_activity_gate(
            backing_wav,
            stem_dir,
            force_instrumental=force_instrumental,
            is_backing_stem=True,
            _companion_cache=companion_gate_cache,
        )
        if gate_back["active"]:
            if resolved_lyrics_path is not None:
                # Extract synchronized harmonies and pitched countermelodies backed by real pitch evidence
                duet_from_lead = detect_parallel_duet_harmonies(
                    gate_lead["y_vox"], lead_tubes, sr=SR, hop_length=HOP_LENGTH
                )
                duet_from_back = detect_parallel_duet_harmonies(
                    gate_back["y_vox"],
                    lead_tubes,
                    sr=SR,
                    hop_length=HOP_LENGTH,
                    is_independent_backing_stem=True,
                )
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
                if choral_harmonies:
                    raw_harm2 = apply_choral_harmony_guardrails(
                        harm_tubes=raw_harm2,
                        lead_tubes=lead_tubes,
                        y_vox=gate_back["y_vox"],
                        sr=SR,
                        beat_times=beat_times,
                        beat_ticks=beat_ticks,
                        y_lead_ref=gate_lead["y_vox"],
                        lrc_onset_ticks=lrc_onset_set,
                    )
                min_lead_tk = min(int(l.start_tick) for l in lead_tubes)
                max_lead_tk = max(int(l.end_tick) for l in lead_tubes)
                min_choral_tk = sec_to_quantized_tick(FIRST_VOCAL_MIN_SEC, beat_times, beat_ticks, global_bpm)
                max_choral_tk = int(beat_ticks[-1]) - 60 if len(beat_ticks) > 0 else (max_lead_tk + 480)
                synced_raw_harm2 = [
                    h
                    for h in raw_harm2
                    if not h.unpitched
                    and any(abs(int(l.start_tick) - int(h.start_tick)) <= 60 for l in lead_tubes)
                ]
                counter_raw_harm2 = [
                    h
                    for h in raw_harm2
                    if not h.unpitched
                    and (
                        (min_choral_tk <= int(h.start_tick) and int(h.end_tick) <= max_choral_tk)
                        if choral_harmonies
                        else ((min_lead_tk - 240) <= int(h.start_tick) <= (max_lead_tk + 480))
                    )
                    and not any(abs(int(l.start_tick) - int(h.start_tick)) <= 60 for l in lead_tubes)
                ]
                for ch_t in counter_raw_harm2:
                    if choral_harmonies and str(ch_t.lyric).strip() in ("Ooh", "Ahh"):
                        continue
                    if not str(ch_t.lyric).endswith("$") and ch_t.lyric != "+":
                        ch_t.lyric = "Ah$"
                # Prioritize authentic separated backing-vocal pitches over lead-stem duet CQT guesses
                cand_harm2: List[VocalNoteTube] = []
                claimed_lead_ticks: set[int] = set()
                for src_group in (synced_raw_harm2, list(duet_from_back), counter_raw_harm2, list(duet_from_lead)):
                    for h_cand in src_group:
                        if lead_tubes:
                            nearest_l = min(lead_tubes, key=lambda l_t: abs(int(l_t.start_tick) - int(h_cand.start_tick)))
                            if abs(int(nearest_l.start_tick) - int(h_cand.start_tick)) <= 60:
                                l_tk = int(nearest_l.start_tick)
                                if l_tk in claimed_lead_ticks:
                                    continue
                                claimed_lead_ticks.add(l_tk)
                        cand_harm2.append(h_cand)
                if len(cand_harm2) >= 4:
                    harm2_tubes = snap_harmony_to_lead_tubes(lead_tubes, cand_harm2)
            else:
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
                if choral_harmonies:
                    raw_harm2 = apply_choral_harmony_guardrails(
                        harm_tubes=raw_harm2,
                        lead_tubes=lead_tubes,
                        y_vox=gate_back["y_vox"],
                        sr=SR,
                        beat_times=beat_times,
                        beat_ticks=beat_ticks,
                        y_lead_ref=gate_lead["y_vox"],
                        lrc_onset_ticks=None,
                    )
                if len(raw_harm2) >= 4:
                    harm2_tubes = snap_harmony_to_lead_tubes(lead_tubes, raw_harm2)

    if paren_harm2_tubes:
        combined_harm2 = list(harm2_tubes) + list(paren_harm2_tubes)
        harm2_tubes = snap_harmony_to_lead_tubes(lead_tubes, combined_harm2)

    if choral_harmonies and harm2_tubes:
        harm2_ref_audio = (
            gate_back["y_vox"]
            if (gate_back is not None and gate_back.get("active") and gate_back.get("y_vox") is not None)
            else gate_lead["y_vox"]
        )
        harm2_tubes = apply_choral_harmony_guardrails(
            harm_tubes=harm2_tubes,
            lead_tubes=lead_tubes,
            y_vox=harm2_ref_audio,
            sr=SR,
            beat_times=beat_times,
            beat_ticks=beat_ticks,
            y_lead_ref=gate_lead["y_vox"],
            lrc_onset_ticks=lrc_onset_set,
        )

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

    if harm2_tubes:
        harm2_tubes.sort(key=lambda t: int(t.start_tick))
        lead_by_tick = {int(lt.start_tick): lt for lt in lead_tubes}
        for idx_h2, ht in enumerate(harm2_tubes):
            raw_l = str(ht.lyric).strip()
            has_hide = raw_l.endswith("$")
            core_l = raw_l[:-1] if has_hide else raw_l
            if not ht.unpitched:
                core_l = core_l.rstrip("#^")
            if core_l == "+":
                has_valid_parent = (
                    idx_h2 > 0
                    and (not harm2_tubes[idx_h2 - 1].unpitched)
                    and harm2_tubes[idx_h2 - 1].phrase_id == ht.phrase_id
                    and (int(ht.start_tick) - int(harm2_tubes[idx_h2 - 1].end_tick)) <= 240
                    and str(harm2_tubes[idx_h2 - 1].lyric).rstrip("$#^") != ""
                )
                if not has_valid_parent:
                    # Recover parent lead syllable text instead of emitting illegal phrase-initial/post-talkie '+'
                    fallback_syl = "ah"
                    for lt_cand in reversed(lead_tubes):
                        if int(lt_cand.start_tick) <= int(ht.start_tick):
                            cand_s = str(lt_cand.lyric).rstrip("#^$").strip()
                            if cand_s and cand_s != "+":
                                fallback_syl = cand_s
                                break
                    mt = lead_by_tick.get(int(ht.start_tick))
                    if mt is not None:
                        mt_s = str(mt.lyric).rstrip("#^$").strip()
                        if mt_s and mt_s != "+":
                            fallback_syl = mt_s
                    core_l = fallback_syl
            if not core_l:
                core_l = "ah#" if ht.unpitched else "ah"
            ht.lyric = f"{core_l}$" if (has_hide and core_l != "+") else core_l

    max_phrase_end_tick = int(beat_ticks[-1]) - 60
    tracks: List[EventList] = []
    tk_cursor = start_track_num

    # Build unified phrase spans ONCE so `lead_tubes` is never double-mutated and
    # PART VOCALS and HARM1 maintain 100% identical lyrics, talkie markers, and MIDI 116 Overdrive spans.
    if harm2_tubes:
        ensemble_phrases = build_phrase_markers_and_overdrive(
            lead_tubes,
            extra_harmony_tubes=harm2_tubes,
            max_end_tick=max_phrase_end_tick,
            global_bpm=global_bpm,
            beat_times=beat_times,
            beat_ticks=beat_ticks,
        )
        solo_phrases = [
            sp
            for sp in ensemble_phrases
            if any(sp.start_tick <= n.start_tick and n.end_tick <= sp.end_tick for n in lead_tubes)
        ]
    else:
        solo_phrases = build_phrase_markers_and_overdrive(
            lead_tubes,
            max_end_tick=max_phrase_end_tick,
            global_bpm=global_bpm,
            beat_times=beat_times,
            beat_ticks=beat_ticks,
        )
        ensemble_phrases = []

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

    # If backing harmonies are active, emit HARM1 and HARM2 with the exact unified phrase envelopes
    if harm2_tubes:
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