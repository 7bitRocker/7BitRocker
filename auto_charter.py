import os
import sys
import subprocess
from dataclasses import dataclass
from typing import List, Dict, Tuple
import numpy as np
import librosa
import soundfile as sf
from scipy.signal import butter, sosfilt

# Import Spotify's Basic Pitch AMT model
try:
    from basic_pitch.inference import predict
    HAS_BASIC_PITCH = True
except Exception as e:
    print(f"[Warning] Basic Pitch import fallback ({e})")
    HAS_BASIC_PITCH = False


# ==========================================
# 1. DATA STRUCTURES & CONSTANTS
# ==========================================
CHART_RESOLUTION = 192                        # Standard .chart resolution per quarter note
TICKS_PER_16TH = CHART_RESOLUTION // 4        # 48 ticks
TICKS_PER_8TH = CHART_RESOLUTION // 2         # 96 ticks
TICKS_PER_MEASURE_4_4 = CHART_RESOLUTION * 4  # 768 ticks
MIN_BPM = 40.0
MAX_BPM = 300.0
MIN_START_TIME_SEC = 2.5                      # Minimum 2.5s buffer before first note


@dataclass
class NoteEvent:
    tick: int
    lane: int           # 0=Green/Kick, 1=Red, 2=Yellow, 3=Blue, 4=Orange/GreenDrum
    length: int = 0     # Sustain length in ticks (0 for unsustained)
    is_hopo: bool = False
    is_tap: bool = False


@dataclass
class RawMidiNote:
    start_sec: float
    end_sec: float
    pitch: int          # MIDI pitch (0-127)
    velocity: float     # Amplitude (0.0 - 1.0)


# ==========================================
# 2. STAGE 1: 6-STEM AUDIO SEPARATION
# ==========================================
class StemSeparator:
    """Uses htdemucs_6s to isolate Drums, Bass, Vocals, Guitar, Piano (Organ), and Other (Horns)."""

    def __init__(self, output_dir: str = "separated_stems", model: str = "htdemucs_6s"):
        self.output_dir = output_dir
        self.model = model

    @staticmethod
    def create_centered_mix(audio_path: str, temp_dir: str) -> str:
        """Converts vintage hard-panned stereo mixes into a balanced center mix for Demucs."""
        os.makedirs(temp_dir, exist_ok=True)
        centered_path = os.path.join(temp_dir, "centered_input.wav")
        if os.path.exists(centered_path):
            return centered_path

        print("[Pre-Processor] Blending hard-panned stereo channels (70% mono sum) for vintage mix...")
        y, sr = librosa.load(audio_path, sr=44100, mono=False)
        if y.ndim == 2 and y.shape[0] == 2:
            mono = np.mean(y, axis=0, keepdims=True)
            # Blend 70% mono with 30% original stereo so Demucs isn't tricked by 1960s hard panning
            y_blended = (0.7 * mono) + (0.3 * y)
            sf.write(centered_path, y_blended.T, sr)
            return centered_path
        return audio_path

    def separate(self, audio_path: str, use_gpu: bool = False, vintage_pan_fix: bool = False) -> Dict[str, str]:
        target_audio = (
            self.create_centered_mix(audio_path, self.output_dir)
            if vintage_pan_fix else audio_path
        )

        song_name = os.path.splitext(os.path.basename(target_audio))[0]
        stem_folder = os.path.join(self.output_dir, self.model, song_name)

        stems = {
            "drums": os.path.join(stem_folder, "drums.wav"),
            "bass": os.path.join(stem_folder, "bass.wav"),
            "guitar": os.path.join(stem_folder, "guitar.wav"),
            "piano": os.path.join(stem_folder, "piano.wav"),
            "vocals": os.path.join(stem_folder, "vocals.wav"),
            "other": os.path.join(stem_folder, "other.wav"),
        }

        if all(os.path.exists(p) for p in stems.values()):
            print(f"[Demucs] Found cached 6-stem files in '{stem_folder}'! Skipping separation.")
            return stems

        os.makedirs(self.output_dir, exist_ok=True)
        cmd = [sys.executable, "-m", "demucs", "-n", self.model, "-o", self.output_dir]
        if not use_gpu:
            cmd.extend(["-d", "cpu"])
        cmd.append(target_audio)

        print(f"[Demucs] Separating 6 stems ({self.model}) on CPU for: {os.path.basename(target_audio)}...")
        subprocess.run(cmd, check=True)

        return stems


# ==========================================
# 3. STAGE 2: TEMPO MAPPING & SYNC TRACK
# ==========================================
class TempoMapper:
    """Calculates global BPM, beat grid, and required count-in offset."""

    @staticmethod
    def analyze_tempo(drum_stem_path: str) -> Tuple[float, float, int]:
        y, sr = librosa.load(drum_stem_path, sr=22050, mono=True)
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        bpm = float(np.ndim(tempo) and tempo[0] or tempo)

        bpm = max(MIN_BPM, min(MAX_BPM, round(bpm, 3)))

        if bpm > 210.0:
            count_in_measures = 4
        elif bpm > 160.0:
            count_in_measures = 3
        else:
            count_in_measures = 2

        sec_per_measure = (60.0 / bpm) * 4.0
        while (count_in_measures * sec_per_measure) < MIN_START_TIME_SEC:
            count_in_measures += 1

        count_in_ticks = count_in_measures * TICKS_PER_MEASURE_4_4
        count_in_sec = count_in_measures * sec_per_measure
        return bpm, count_in_sec, count_in_ticks

    @staticmethod
    def sec_to_tick(sec: float, bpm: float, offset_ticks: int = 0, quantize_grid: int = TICKS_PER_16TH) -> int:
        raw_ticks = sec * (bpm / 60.0) * CHART_RESOLUTION
        quantized = int(round(raw_ticks / quantize_grid) * quantize_grid)
        return max(0, quantized + offset_ticks)


# ==========================================
# 4. STAGE 3: DE-BLEEDING & AMT TRANSCRIPTION
# ==========================================
class Transcriber:
    """Pre-filters stems to remove drum/horn bleed before running Basic Pitch."""

    @staticmethod
    def clean_bass_stem(bass_stem_path: str) -> str:
        """Removes kick drum transients (HPSS) and high-frequency guitar bleed (<250Hz low-pass)."""
        cleaned_path = bass_stem_path.replace("bass.wav", "bass_cleaned.wav")
        if os.path.exists(cleaned_path):
            return cleaned_path

        print("[DSP Filter] Removing drum transients & high-frequency bleed from bass stem...")
        y, sr = librosa.load(bass_stem_path, sr=22050, mono=True)

        # 1. Harmonic-Percussive Source Separation: keep only harmonic bass tones, strip percussive drum clicks
        y_harmonic, _ = librosa.effects.hpss(y, margin=(1.5, 2.5))

        # 2. Butterworth Low-Pass Filter at 250 Hz (isolates fundamental bass notes)
        sos = butter(4, 350.0, btype='lowpass', fs=sr, output='sos')
        y_filtered = sosfilt(sos, y_harmonic)

        sf.write(cleaned_path, y_filtered, sr)
        return cleaned_path

    @staticmethod
    def transcribe_melodic(
        stem_path: str,
        instrument: str = "guitar"
    ) -> List[RawMidiNote]:
        """Runs Basic Pitch with instrument-specific pitch bounds and velocity gates."""
        if instrument == "bass":
            stem_path = Transcriber.clean_bass_stem(stem_path)
            min_midi, max_midi = 28, 60       # E1 (41 Hz) to G3 (196 Hz)
            min_velocity = 0.32               # Reject faint kick bleed
            onset_thresh = 0.50               # Stricter attack detection
            frame_thresh = 0.35
        else:  # guitar
            min_midi, max_midi = 40, 88       # E2 (82 Hz) to E6 (1318 Hz) - excludes low bass!
            min_velocity = 0.45               # Reject background horn/organ bleed
            onset_thresh = 0.58
            frame_thresh = 0.38

        notes: List[RawMidiNote] = []

        if HAS_BASIC_PITCH:
            print(f"[AMT] Running Basic Pitch on {os.path.basename(stem_path)} ({instrument} profile)...")
            _, _, note_events = predict(
                stem_path,
                onset_threshold=onset_thresh,
                frame_threshold=frame_thresh,
                minimum_note_length=75.0,     # Ignore micro-glitches shorter than 75ms
                minimum_frequency=float(librosa.midi_to_hz(min_midi)),
                maximum_frequency=float(librosa.midi_to_hz(max_midi))
            )
            for start_s, end_s, pitch, amplitude, _ in note_events:
                if float(amplitude) >= min_velocity and min_midi <= int(pitch) <= max_midi:
                    notes.append(RawMidiNote(
                        start_sec=float(start_s),
                        end_sec=float(end_s),
                        pitch=int(pitch),
                        velocity=float(amplitude)
                    ))

        notes.sort(key=lambda n: (n.start_sec, n.pitch))
        print(f"[AMT] Kept {len(notes)} clean {instrument} notes after de-bleed filtering.")
        return notes

    @staticmethod
    def transcribe_drums(drum_stem_path: str, bpm: float, offset_ticks: int) -> List[NoteEvent]:
        """Frequency-binned onset detector for Kick (0), Snare (1), Hi-Hat (2), Tom (3), Crash (4)."""
        print(f"[Drums] Detecting drum transients on {os.path.basename(drum_stem_path)}...")
        y, sr = librosa.load(drum_stem_path, sr=22050, mono=True)
        S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
        freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)

        bands = {
            0: (30, 120),     # Lane 0: Kick Drum
            1: (150, 400),    # Lane 1: Snare body
            3: (400, 900),    # Lane 3: Toms / Ride
            2: (3000, 8000),  # Lane 2: Hi-Hat
            4: (8000, 11000)  # Lane 4: Crash Cymbal
        }

        drum_events: Dict[Tuple[int, int], NoteEvent] = {}

        for lane, (f_low, f_high) in bands.items():
            idx = np.where((freqs >= f_low) & (freqs <= f_high))[0]
            if len(idx) == 0:
                continue
            band_energy = np.mean(S[idx, :], axis=0)
            onset_env = librosa.onset.onset_strength(
                S=librosa.power_to_db(band_energy.reshape(1, -1)), sr=sr
            )
            onset_frames = librosa.onset.onset_detect(
                onset_envelope=onset_env, sr=sr, hop_length=512, delta=0.28
            )
            onset_times = librosa.frames_to_time(onset_frames, sr=sr, hop_length=512)

            for t in onset_times:
                tick = TempoMapper.sec_to_tick(float(t), bpm, offset_ticks, quantize_grid=TICKS_PER_16TH)
                drum_events[(tick, lane)] = NoteEvent(tick=tick, lane=lane, length=0)

        return sorted(drum_events.values(), key=lambda e: (e.tick, e.lane))


# ==========================================
# 5. STAGE 4: HEURISTIC ABSTRACTION & SANITIZATION
# ==========================================
class HeuristicMapper:
    """Translates raw MIDI pitches to 5-lane gems and enforces playability rules."""

    @staticmethod
    def map_melodic_to_5_lane(
        raw_notes: List[RawMidiNote],
        bpm: float,
        offset_ticks: int,
        difficulty: str = "Expert",
        is_bass: bool = False
    ) -> List[NoteEvent]:
        if not raw_notes:
            return []

        if difficulty == "Expert":
            grid = TICKS_PER_16TH
            sustain_gap = TICKS_PER_16TH
            max_chord_size = 1 if is_bass else 2  # Monophonic bass; max 2-note chords on guitar to prevent blobbing
        elif difficulty == "Hard":
            grid = TICKS_PER_8TH if is_bass else TICKS_PER_16TH
            sustain_gap = TICKS_PER_16TH
            max_chord_size = 1 if is_bass else 2
        elif difficulty == "Medium":
            grid = TICKS_PER_8TH
            sustain_gap = CHART_RESOLUTION
            max_chord_size = 1
        else:  # Easy
            grid = CHART_RESOLUTION
            sustain_gap = CHART_RESOLUTION
            max_chord_size = 1

        tick_groups: Dict[int, List[RawMidiNote]] = {}
        for n in raw_notes:
            start_tick = TempoMapper.sec_to_tick(n.start_sec, bpm, offset_ticks, quantize_grid=grid)
            tick_groups.setdefault(start_tick, []).append(n)

        sorted_ticks = sorted(tick_groups.keys())
        chart_notes: List[NoteEvent] = []

        window_size = 16
        for i, tick in enumerate(sorted_ticks):
            # Sort simultaneous notes by loudest velocity first so we only keep dominant notes!
            group_by_loudness = sorted(tick_groups[tick], key=lambda x: x.velocity, reverse=True)
            dominant_group = group_by_loudness[:max_chord_size]

            # If a 2nd chord note is much quieter than the primary note, drop it (it's harmonic bleed)
            if len(dominant_group) > 1 and dominant_group[1].velocity < (dominant_group[0].velocity * 0.75):
                dominant_group = [dominant_group[0]]

            dominant_group.sort(key=lambda x: x.pitch)

            w_start = max(0, i - window_size // 2)
            w_end = min(len(sorted_ticks), i + window_size // 2 + 1)
            local_pitches = [
                n.pitch for t in sorted_ticks[w_start:w_end] for n in tick_groups[t]
            ]
            min_pitch = min(local_pitches) if local_pitches else dominant_group[0].pitch

            mapped_lanes = []
            for n in dominant_group:
                semitone_offset = n.pitch - min_pitch
                lane = semitone_offset % 5
                if lane not in mapped_lanes:
                    mapped_lanes.append(lane)

            mapped_lanes.sort()

            max_end_sec = max(n.end_sec for n in dominant_group)
            end_tick = TempoMapper.sec_to_tick(max_end_sec, bpm, offset_ticks, quantize_grid=TICKS_PER_16TH)
            raw_length = max(0, end_tick - tick)

            sustain_len = raw_length if raw_length > TICKS_PER_16TH else 0

            if i + 1 < len(sorted_ticks):
                next_tick = sorted_ticks[i + 1]
                max_allowed_len = (next_tick - tick) - sustain_gap
                if sustain_len > max_allowed_len:
                    sustain_len = max(0, max_allowed_len if max_allowed_len > TICKS_PER_16TH else 0)

            is_hopo = False
            if difficulty in ("Expert", "Hard") and len(mapped_lanes) == 1 and chart_notes:
                prev_tick = chart_notes[-1].tick
                prev_lanes = [cn.lane for cn in chart_notes if cn.tick == prev_tick]
                if 0 < (tick - prev_tick) <= TICKS_PER_16TH and mapped_lanes[0] not in prev_lanes:
                    is_hopo = True

            for lane in mapped_lanes:
                chart_notes.append(NoteEvent(
                    tick=tick,
                    lane=lane,
                    length=sustain_len,
                    is_hopo=is_hopo
                ))

        return chart_notes

    @staticmethod
    def reduce_drums(expert_drums: List[NoteEvent], difficulty: str) -> List[NoteEvent]:
        if difficulty == "Expert":
            return expert_drums

        tick_map: Dict[int, List[NoteEvent]] = {}
        for ev in expert_drums:
            tick_map.setdefault(ev.tick, []).append(ev)

        reduced: List[NoteEvent] = []
        for tick, events in sorted(tick_map.items()):
            if difficulty == "Easy" and (tick % CHART_RESOLUTION != 0):
                continue
            if difficulty == "Medium" and (tick % TICKS_PER_8TH != 0):
                continue

            lanes = sorted(list({e.lane for e in events}))

            if difficulty == "Hard":
                reduced.extend(events[:3])
            elif difficulty == "Medium":
                if len(lanes) >= 3:
                    lanes = [0, 1] if (0 in lanes and 1 in lanes) else lanes[:2]
                for l in lanes:
                    reduced.append(NoteEvent(tick=tick, lane=l))
            elif difficulty == "Easy":
                if 0 in lanes and len(lanes) > 1:
                    lanes = [l for l in lanes if l != 0][:1]
                else:
                    lanes = lanes[:1]
                for l in lanes:
                    reduced.append(NoteEvent(tick=tick, lane=l))

        return reduced


# ==========================================
# 6. STAGE 5: .CHART, SONG.INI & AUDIO EXPORT
# ==========================================
class ChartSerializer:
    """Exports notes.chart, song.ini, and count-in padded audio files in pure Python."""

    @staticmethod
    def pad_and_export_audio(input_path: str, output_path: str, delay_sec: float):
        print(f"[Audio] Writing count-in padded audio to: {os.path.basename(output_path)}...")
        y, sr = librosa.load(input_path, sr=44100, mono=False)
        if y.ndim == 1:
            y = np.vstack([y, y])

        pad_samples = int(round(delay_sec * sr))
        silence = np.zeros((y.shape[0], pad_samples), dtype=y.dtype)
        padded = np.concatenate([silence, y], axis=1).T

        sf.write(output_path, padded, sr)

    @staticmethod
    def write_song_ini(output_dir: str, song_name: str, artist: str, song_length_ms: int):
        ini_path = os.path.join(output_dir, "song.ini")
        lines = [
            "[song]",
            f"name = {song_name}",
            f"artist = {artist}",
            "charter = AutoCharter Hybrid Engine v2",
            "genre = blues rock",
            "year = 1968",
            f"song_length = {song_length_ms}",
            "diff_guitar = 3",
            "diff_bass = 2",
            "diff_drums = 3",
            "diff_keys = 3",
            "preview_start_time = 15000",
        ]
        with open(ini_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"[Serializer] Saved metadata to: {ini_path}")

    @staticmethod
    def write_chart(
        output_path: str,
        song_name: str,
        artist: str,
        bpm: float,
        count_in_ticks: int,
        tracks: Dict[str, List[NoteEvent]],
        music_filename: str = "song.wav"
    ):
        bpm_milli = int(round(bpm * 1000))
        all_ticks = [ev.tick + ev.length for trk in tracks.values() for ev in trk]
        end_tick = (max(all_ticks) if all_ticks else count_in_ticks) + TICKS_PER_MEASURE_4_4

        lines = [
            "[Song]",
            "{",
            f'  Name = "{song_name}"',
            f'  Artist = "{artist}"',
            '  Charter = "AutoCharter Hybrid Engine v2"',
            "  Offset = 0",
            f"  Resolution = {CHART_RESOLUTION}",
            '  Player2 = bass',
            "  Difficulty = 0",
            "  PreviewStart = 0",
            "  PreviewEnd = 0",
            '  Genre = "blues rock"',
            '  MediaType = "cd"',
            f'  MusicStream = "{music_filename}"',
            "}",
            "[SyncTrack]",
            "{",
            "  0 = TS 4",
            f"  0 = B {bpm_milli}",
            "}",
            "[Events]",
            "{",
            f'  {count_in_ticks} = E "music_start"',
            f'  {count_in_ticks} = E "prc_intro"',
            f'  {end_tick} = E "music_end"',
            f'  {end_tick + CHART_RESOLUTION} = E "end"',
            "}"
        ]

        for track_name, events in tracks.items():
            lines.append(f"[{track_name}]")
            lines.append("{")
            events.sort(key=lambda x: (x.tick, x.lane))

            phrase_interval = CHART_RESOLUTION * 40
            next_phrase_tick = count_in_ticks + phrase_interval

            last_hopo_tick = -1
            for ev in events:
                if ev.tick >= next_phrase_tick:
                    lines.append(f"  {ev.tick} = S 2 {CHART_RESOLUTION * 4}")
                    next_phrase_tick = ev.tick + phrase_interval

                lines.append(f"  {ev.tick} = N {ev.lane} {ev.length}")
                if ev.is_hopo and ev.tick != last_hopo_tick:
                    lines.append(f"  {ev.tick} = N 5 0")
                    last_hopo_tick = ev.tick
                elif ev.is_tap and ev.tick != last_hopo_tick:
                    lines.append(f"  {ev.tick} = N 6 0")
                    last_hopo_tick = ev.tick

            lines.append("}")

        with open(output_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        print(f"[Serializer] Saved chart to: {output_path}")


# ==========================================
# 7. MAIN EXECUTION PIPELINE
# ==========================================
def generate_chart_package(
    audio_file: str,
    output_folder: str,
    song_title: str,
    artist: str,
    use_gpu: bool = False,
    vintage_pan_fix: bool = False
):
    os.makedirs(output_folder, exist_ok=True)

    # 1. Separate 6 Stems via htdemucs_6s (Isolates Guitar from Organ/Piano and Horns/Other!)
    cache_dir = os.path.join(os.path.dirname(os.path.abspath(output_folder)), "stem_cache")
    separator = StemSeparator(output_dir=cache_dir, model="htdemucs_6s")
    stems = separator.separate(audio_file, use_gpu=use_gpu, vintage_pan_fix=vintage_pan_fix)

    # 2. Analyze Tempo & Count-In Offset from isolated Drum Stem
    bpm, count_in_sec, count_in_ticks = TempoMapper.analyze_tempo(stems["drums"])
    print(f"[TempoMapper] Detected BPM: {bpm} | Count-In: {count_in_ticks // TICKS_PER_MEASURE_4_4} measures ({count_in_sec:.2f}s)")

    # 3. Transcribe Isolated Guitar, Filtered Bass, and Drums
    raw_guitar = Transcriber.transcribe_melodic(stems["guitar"], instrument="guitar")
    raw_bass = Transcriber.transcribe_melodic(stems["bass"], instrument="bass")
    expert_drums = Transcriber.transcribe_drums(stems["drums"], bpm, count_in_ticks)

    # 4. Map to 5-Lane Mechanics & Generate Reductions
    tracks = {
        "ExpertSingle": HeuristicMapper.map_melodic_to_5_lane(raw_guitar, bpm, count_in_ticks, "Expert", is_bass=False),
        "HardSingle": HeuristicMapper.map_melodic_to_5_lane(raw_guitar, bpm, count_in_ticks, "Hard", is_bass=False),
        "MediumSingle": HeuristicMapper.map_melodic_to_5_lane(raw_guitar, bpm, count_in_ticks, "Medium", is_bass=False),
        "EasySingle": HeuristicMapper.map_melodic_to_5_lane(raw_guitar, bpm, count_in_ticks, "Easy", is_bass=False),
        "ExpertDoubleBass": HeuristicMapper.map_melodic_to_5_lane(raw_bass, bpm, count_in_ticks, "Expert", is_bass=True),
        "HardDoubleBass": HeuristicMapper.map_melodic_to_5_lane(raw_bass, bpm, count_in_ticks, "Hard", is_bass=True),
        "MediumDoubleBass": HeuristicMapper.map_melodic_to_5_lane(raw_bass, bpm, count_in_ticks, "Medium", is_bass=True),
        "EasyDoubleBass": HeuristicMapper.map_melodic_to_5_lane(raw_bass, bpm, count_in_ticks, "Easy", is_bass=True),
        "ExpertDrums": expert_drums,
        "HardDrums": HeuristicMapper.reduce_drums(expert_drums, "Hard"),
        "MediumDrums": HeuristicMapper.reduce_drums(expert_drums, "Medium"),
        "EasyDrums": HeuristicMapper.reduce_drums(expert_drums, "Easy"),
    }

    # 5. Export notes.chart, padded stems, and song.ini
    chart_path = os.path.join(output_folder, "notes.chart")
    ChartSerializer.write_chart(
        output_path=chart_path,
        song_name=song_title,
        artist=artist,
        bpm=bpm,
        count_in_ticks=count_in_ticks,
        tracks=tracks,
        music_filename="song.wav"
    )

    stem_mapping = {
        "drums.wav": stems["drums"],
        "bass.wav": stems["bass"],
        "guitar.wav": stems["guitar"],
        "keys.wav": stems["piano"],
        "vocals.wav": stems["vocals"],
        "song.wav": stems["other"],     # Horns / backing mix
    }
    for out_name, src_path in stem_mapping.items():
        ChartSerializer.pad_and_export_audio(src_path, os.path.join(output_folder, out_name), count_in_sec)

    duration_sec = librosa.get_duration(path=stems["drums"]) + count_in_sec
    ChartSerializer.write_song_ini(output_folder, song_title, artist, int(duration_sec * 1000))
    print(f"\n[Success!] Upgraded 6-stem song package ready in: {os.path.abspath(output_folder)}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Hybrid Auto-Charter v2 for Clone Hero and YARG")
    parser.add_argument("audio", help="Path to input audio file (.mp3, .flac, .wav)")
    parser.add_argument("-o", "--out", default="./output_song", help="Output song directory")
    parser.add_argument("--title", default="Custom Track", help="Song title")
    parser.add_argument("--artist", default="Unknown Artist", help="Artist name")
    parser.add_argument("--gpu", action="store_true", help="Enable CUDA GPU acceleration if available")
    parser.add_argument("--vintage-pan", action="store_true", help="Fix 1960s hard-panned stereo mixes before separation")
    args = parser.parse_args()

    generate_chart_package(
        args.audio, args.out, args.title, args.artist,
        use_gpu=args.gpu, vintage_pan_fix=args.vintage_pan
    )