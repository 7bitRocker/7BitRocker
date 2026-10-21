import os
import sys
import json
import time
from dataclasses import dataclass, asdict
from typing import List, Dict, Set
import numpy as np
import librosa
import soundfile as sf
import pygame

# Compatibility patch for modern soundfile
if not hasattr(sf, "SoundFileRuntimeError"):
    sf.SoundFileRuntimeError = RuntimeError

try:
    from basic_pitch.inference import predict
    HAS_BASIC_PITCH = True
except Exception as e:
    print(f"[Warning] Basic Pitch fallback ({e})")
    HAS_BASIC_PITCH = False

# ==========================================
# 1. CONSTANTS & DATA STRUCTURES
# ==========================================
CHART_RESOLUTION = 192
TICKS_PER_16TH = CHART_RESOLUTION // 4        # 48 ticks
TICKS_PER_8TH = CHART_RESOLUTION // 2         # 96 ticks
TICKS_PER_MEASURE = CHART_RESOLUTION * 4      # 768 ticks

LANE_COLORS = [
    (40, 230, 80),    # 0: Green
    (235, 50, 50),    # 1: Red
    (245, 225, 45),   # 2: Yellow
    (50, 140, 250),   # 3: Blue
    (250, 145, 35),   # 4: Orange
]

# Maps controller button ID -> Fret Lane (0=Green, 1=Red, 2=Yellow, 3=Blue, 4=Orange)
JOY_TO_FRET = {0: 0, 1: 1, 3: 2, 2: 3, 4: 4}


@dataclass
class VibeStrumEvent:
    time_sec: float
    lanes: List[int]          # Held fret buttons (0-4) at moment of strum/tap
    is_hopo_tap: bool = False # True if fret tapped without strum bar
    hold_duration: float = 0.1


@dataclass
class VibeTrace:
    song_name: str
    recorded_duration_sec: float
    strums: List[VibeStrumEvent]
    star_power_times: List[float]


@dataclass
class RawMidiNote:
    start_sec: float
    end_sec: float
    pitch: int
    velocity: float
    source_stem: str = "guitar"


@dataclass
class NoteEvent:
    tick: int
    lane: int
    length: int = 0
    is_hopo: bool = False
    is_tap: bool=False


# ==========================================
# 2. STAGE 1: RETRO "7-BIT ROCKER" VIBE RECORDER
# ==========================================
class VibeRecorder:
    """Interactive retro window that plays guitar.wav and records Guitar Controller / Keyboard vibes."""

    @staticmethod
    def record_session(stem_dir: str, song_title: str) -> VibeTrace:
        # Play isolated guitar.wav directly for the jam session
        preview_wav = os.path.join(stem_dir, "guitar.wav")
        if not os.path.exists(preview_wav):
            raise FileNotFoundError(f"Could not find guitar.wav in {stem_dir}")

        pygame.init()
        pygame.joystick.init()
        joysticks = [pygame.joystick.Joystick(i) for i in range(pygame.joystick.get_count())]
        for j in joysticks:
            j.init()
            print(f"[Controller] Detected: {j.get_name()}")

        screen = pygame.display.set_mode((800, 460))
        pygame.display.set_caption(f"7-BIT ROCKER // VIBE CHARTER PROTOTYPE - {song_title}")
        font_lg = pygame.font.SysFont("consolas", 26, bold=True)
        font_sm = pygame.font.SysFont("consolas", 16)

        pygame.mixer.init(frequency=44100, size=-16, channels=2, buffer=1024)
        pygame.mixer.music.load(preview_wav)

        held_frets = set()
        strums: List[VibeStrumEvent] = []
        star_power_times: List[float] = []
        active_strum: VibeStrumEvent = None

        # Keyboard fallback mapping: 1-5 or A,S,D,F,G for Frets 0-4
        key_to_fret = {
            pygame.K_1: 0, pygame.K_2: 1, pygame.K_3: 2, pygame.K_4: 3, pygame.K_5: 4,
            pygame.K_a: 0, pygame.K_s: 1, pygame.K_d: 2, pygame.K_f: 3, pygame.K_g: 4,
        }
        strum_keys = {pygame.K_UP, pygame.K_DOWN, pygame.K_RETURN, pygame.K_RSHIFT}

        print("\n========================================================")
        print("  7-BIT ROCKER: VIBE MODE ACTIVE! (Playing: guitar.wav)")
        print("  - Use your Guitar Controller OR Keyboard:")
        print("    Frets: Green, Red, Yellow, Blue, Orange")
        print("    Star Power: [SPACE] or Controller [SELECT/BACK]")
        print("  - Press [ESC] at any time to finish & build the chart!")
        print("========================================================\n")

        pygame.mixer.music.play()
        start_wall_time = time.perf_counter()
        clock = pygame.time.Clock()
        running = True
        headbang_frame = 0

        while running and pygame.mixer.music.get_busy():
            now_sec = time.perf_counter() - start_wall_time
            if active_strum is not None and held_frets:
                active_strum.hold_duration = max(0.05, now_sec - active_strum.time_sec)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                # --- KEYBOARD INPUT ---
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key in key_to_fret:
                        held_frets.add(key_to_fret[event.key])
                    elif event.key in strum_keys:
                        lanes = sorted(list(held_frets)) if held_frets else [0]
                        active_strum = VibeStrumEvent(time_sec=now_sec, lanes=lanes, is_hopo_tap=False)
                        strums.append(active_strum)
                        headbang_frame = 8
                    elif event.key == pygame.K_SPACE:
                        star_power_times.append(now_sec)

                elif event.type == pygame.KEYUP:
                    if event.key in key_to_fret:
                        held_frets.discard(key_to_fret[event.key])
                        if not held_frets:
                            active_strum = None

                # --- GUITAR CONTROLLER INPUT ---
                elif event.type == pygame.JOYBUTTONDOWN:
                    if event.button in JOY_TO_FRET:
                        held_frets.add(JOY_TO_FRET[event.button])
                    elif event.button in (6, 8):  # Select / Back button
                        star_power_times.append(now_sec)

                elif event.type == pygame.JOYBUTTONUP:
                    if event.button in JOY_TO_FRET:
                        held_frets.discard(JOY_TO_FRET[event.button])
                        if not held_frets:
                            active_strum = None

                elif event.type == pygame.JOYHATMOTION:
                    _, hat_y = event.value
                    if hat_y != 0:
                        lanes = sorted(list(held_frets)) if held_frets else [0]
                        active_strum = VibeStrumEvent(time_sec=now_sec, lanes=lanes, is_hopo_tap=False)
                        strums.append(active_strum)
                        headbang_frame = 8

            # --- RETRO CRT STAGE RENDER ---
            screen.fill((18, 14, 28))
            title_surf = font_lg.render(f"7-BIT ROCKER // VIBE CAPTURE: {song_title}", True, (0, 255, 200))
            screen.blit(title_surf, (30, 25))

            info_surf = font_sm.render(
                f"Time: {now_sec:05.1f}s  |  Captured Strums: {len(strums)}  |  Press [ESC] to Finish & Chart",
                True, (200, 200, 220)
            )
            screen.blit(info_surf, (30, 65))

            # Pixel Stage Feedback Box
            stage_color = (65, 35, 95) if headbang_frame > 0 else (32, 24, 48)
            pygame.draw.rect(screen, stage_color, (30, 105, 740, 180), border_radius=8)
            pygame.draw.rect(screen, (110, 70, 160), (30, 105, 740, 180), width=2, border_radius=8)

            rocker_txt = ">>> SHREDDING! <<<" if headbang_frame > 0 else "[ JAM ALONG TO GUIDE THE AI ]"
            rocker_surf = font_lg.render(rocker_txt, True, (255, 220, 90) if headbang_frame > 0 else (140, 130, 170))
            screen.blit(rocker_surf, (210, 180))
            if headbang_frame > 0:
                headbang_frame -= 1

            # 5 Fret Buttons at bottom
            for lane in range(5):
                x = 95 + lane * 130
                y = 325
                is_pressed = lane in held_frets
                color = LANE_COLORS[lane] if is_pressed else tuple(c // 4 for c in LANE_COLORS[lane])
                pygame.draw.rect(screen, color, (x, y, 100, 80), border_radius=10)
                pygame.draw.rect(screen, (240, 240, 240), (x, y, 100, 80), width=3 if is_pressed else 1, border_radius=10)
                lbl = font_lg.render(str(lane + 1), True, (15, 15, 15) if is_pressed else (180, 180, 180))
                screen.blit(lbl, (x + 42, y + 26))

            pygame.display.flip()
            clock.tick(120)

        recorded_duration = time.perf_counter() - start_wall_time
        pygame.mixer.music.stop()
        pygame.quit()

        trace = VibeTrace(
            song_name=song_title,
            recorded_duration_sec=recorded_duration,
            strums=strums,
            star_power_times=star_power_times
        )
        trace_path = os.path.join(stem_dir, "vibe_trace.json")
        with open(trace_path, "w", encoding="utf-8") as f:
            json.dump(asdict(trace), f, indent=2)
        print(f"[Vibe Recorder] Saved {len(strums)} human strums ({recorded_duration:.1f}s) to {trace_path}")
        return trace


# ==========================================
# 3. STAGE 2: STEM ARBITRATION & VIBE GUIDED CHARTING
# ==========================================
class VibeArbitrator:
    """Uses human strums to arbitrate between stems and build a clean chart."""

    @staticmethod
    def load_stem_envelopes(stem_dir: str, sr: int = 22050, hop_length: int = 512) -> Dict[str, np.ndarray]:
        envelopes = {}
        for name in ["guitar", "bass", "piano", "other"]:
            path = os.path.join(stem_dir, f"{name}.wav")
            if os.path.exists(path):
                y, _ = librosa.load(path, sr=sr, mono=True)
                env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
                if np.max(env) > 0:
                    env = env / np.max(env)
                envelopes[name] = env
        return envelopes

    @staticmethod
    def transcribe_selected_stems(
        stem_dir: str,
        max_sec: float,
        needed_stems: Set[str]
    ) -> Dict[str, List[RawMidiNote]]:
        """Runs Basic Pitch ONLY on the stems that actually won at least 1 measure."""
        candidates: Dict[str, List[RawMidiNote]] = {k: [] for k in needed_stems}
        if not HAS_BASIC_PITCH:
            return candidates

        bounds = {
            "guitar": (40, 88, 0.30),
            "bass":   (28, 64, 0.28),
            "piano":  (40, 96, 0.32),
            "other":  (45, 92, 0.35),
        }

        for stem_name in sorted(list(needed_stems)):
            if stem_name not in bounds:
                continue
            min_m, max_m, min_vel = bounds[stem_name]
            wav_path = os.path.join(stem_dir, f"{stem_name}.wav")
            if not os.path.exists(wav_path):
                continue
            print(f"[AMT] Extracting candidate notes from {stem_name}.wav...")
            _, _, note_events = predict(
                wav_path,
                onset_threshold=0.45,
                frame_threshold=0.32,
                minimum_note_length=65.0,
                minimum_frequency=float(librosa.midi_to_hz(min_m)),
                maximum_frequency=float(librosa.midi_to_hz(max_m))
            )
            for start_s, end_s, pitch, amp, _ in note_events:
                if float(start_s) <= (max_sec + 2.0) and float(amp) >= min_vel:
                    candidates[stem_name].append(RawMidiNote(
                        start_sec=float(start_s),
                        end_sec=float(end_s),
                        pitch=int(pitch),
                        velocity=float(amp),
                        source_stem=stem_name
                    ))
            candidates[stem_name].sort(key=lambda n: (n.start_sec, n.pitch))
        return candidates

    @staticmethod
    def build_vibe_guided_chart(
        stem_dir: str,
        trace: VibeTrace,
        envelopes: Dict[str, np.ndarray],
        bpm: float,
        count_in_ticks: int
    ) -> List[NoteEvent]:
        sec_per_measure = (60.0 / bpm) * 4.0
        total_measures = int(np.ceil(trace.recorded_duration_sec / sec_per_measure))
        chart_events: List[NoteEvent] = []

        stem_win_counts = {"REST": 0, "guitar": 0, "bass": 0, "piano": 0, "other": 0}
        measure_winners: Dict[int, str] = {}
        needed_stems: Set[str] = set()

        print("\n--- MEASURE-BY-MEASURE MACRO-VIBE LOG ---")
        for m in range(total_measures):
            m_start = m * sec_per_measure
            m_end = (m + 1) * sec_per_measure
            m_strums = [s for s in trace.strums if m_start <= s.time_sec < m_end]

            # RULE 1: THE REST LOCKOUT (100% Bleed Gate)
            if not m_strums:
                stem_win_counts["REST"] += 1
                continue

            # RULE 2: STEM ARBITRATION (Default Guitar Lock)
            stem_scores = {}
            for stem_name, env in envelopes.items():
                score = 0.0
                for s in m_strums:
                    f_start = max(0, librosa.time_to_frames(s.time_sec - 0.20, sr=22050, hop_length=512))
                    f_end = min(len(env), librosa.time_to_frames(s.time_sec + 0.08, sr=22050, hop_length=512) + 1)
                    if f_end > f_start:
                        score += float(np.max(env[f_start:f_end]))
                stem_scores[stem_name] = score / len(m_strums)

            avg_human_fret = float(np.mean([lane for s in m_strums for lane in s.lanes]))
            g_score = stem_scores.get("guitar", 0.0)
            b_score = stem_scores.get("bass", 0.0)

            if g_score >= 0.20:
                if avg_human_fret <= 1.2 and b_score > (g_score * 1.15):
                    winning_stem = "bass"
                else:
                    winning_stem = "guitar"
            else:
                winning_stem = max(stem_scores, key=stem_scores.get) if stem_scores else "guitar"
                if stem_scores.get(winning_stem, 0.0) < 0.20:
                    winning_stem = "guitar"

            stem_win_counts[winning_stem] = stem_win_counts.get(winning_stem, 0) + 1
            measure_winners[m] = winning_stem
            needed_stems.add(winning_stem)

        # Transcribe ONLY the stems that won measures
        candidates = VibeArbitrator.transcribe_selected_stems(
            stem_dir, trace.recorded_duration_sec, needed_stems
        )

        # RULE 3: MACRO-VIBE FILTERING (Audio drives timing & melody; Human drives density & zone)
        for m, winning_stem in measure_winners.items():
            m_start = m * sec_per_measure
            m_end = (m + 1) * sec_per_measure
            m_strums = [s for s in trace.strums if m_start <= s.time_sec < m_end]

            # Gather real audio notes in this measure
            stem_notes = [
                n for n in candidates.get(winning_stem, [])
                if m_start <= n.start_sec < m_end
            ]
            if not stem_notes:
                continue

            # Deduplicate simultaneous audio notes (keep strongest note per 8th-note slot)
            by_slot: Dict[int, RawMidiNote] = {}
            for n in stem_notes:
                raw_ticks = n.start_sec * (bpm / 60.0) * CHART_RESOLUTION
                # Quantize to clean 1/8th notes (or 1/16th if human shredded >= 10 strums in the bar)
                grid = TICKS_PER_16TH if len(m_strums) >= 10 else TICKS_PER_8TH
                tick = max(0, int(round(raw_ticks / grid) * grid) + count_in_ticks)
                if tick not in by_slot or n.velocity > by_slot[tick].velocity:
                    by_slot[tick] = n

            # Human Strum Count sets the "Energy Budget" (max notes allowed in this measure)
            energy_budget = max(1, min(len(m_strums), 12))
            top_slots = sorted(
                by_slot.items(), key=lambda item: item[1].velocity, reverse=True
            )[:energy_budget]
            # Re-sort chronologically by tick so we can trace a smooth melody
            top_slots.sort(key=lambda item: item[0])

            # Check player's measure-wide hand zone & chord ratio
            avg_zone = int(round(np.mean([lane for s in m_strums for lane in s.lanes])))
            chord_ratio = sum(1 for s in m_strums if len(s.lanes) >= 2) / len(m_strums)
            avg_hold_sec = float(np.mean([s.hold_duration for s in m_strums]))

            # Trace smooth, playable fret contour from real audio pitches
            current_lane = max(0, min(4, avg_zone))
            prev_pitch = None

            for tick, note in top_slots:
                if prev_pitch is not None:
                    diff = note.pitch - prev_pitch
                    if diff >= 2:
                        current_lane = min(4, current_lane + 1)
                    elif diff <= -2:
                        current_lane = max(0, current_lane - 1)
                    # If pitch stayed within +/- 1 semitone, stay on the exact same fret!
                prev_pitch = note.pitch

                # Only spawn chords if the player held chords for most of the measure
                if chord_ratio >= 0.5:
                    lane_1 = min(3, current_lane)
                    mapped_lanes = [lane_1, lane_1 + 1]
                else:
                    mapped_lanes = [current_lane]

                # Clean sustain only if there is room before the next note
                sustain_len = 0
                if avg_hold_sec >= 0.35 and (note.end_sec - note.start_sec) >= 0.30:
                    sustain_len = TICKS_PER_8TH

                for l in mapped_lanes:
                    chart_events.append(NoteEvent(tick=tick, lane=l, length=sustain_len))

        print("\n--- VIBE ARBITRATION SUMMARY ---")
        for k, v in stem_win_counts.items():
            print(f"  {k.upper():8s}: {v} measures")

        chart_events.sort(key=lambda e: (e.tick, e.lane))
        return chart_events


# ==========================================
# 4. MAIN PROTOTYPE RUNNER
# ==========================================
def run_vibe_prototype(stem_cache_folder: str, output_folder: str, title: str, artist: str):
    if not os.path.exists(stem_cache_folder):
        raise FileNotFoundError(f"Cached stem folder not found: {stem_cache_folder}")

    os.makedirs(output_folder, exist_ok=True)

    # 1. Ask to reuse saved vibe_trace.json or record a fresh Vibe Jam
    trace_path = os.path.join(stem_cache_folder, "vibe_trace.json")
    trace = None
    if os.path.exists(trace_path):
        ans = input(f"\n[Vibe Prototype] Found saved jam in {trace_path}! Reuse it? (y/N): ").strip().lower()
        if ans in ("y", "yes"):
            with open(trace_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            trace = VibeTrace(
                song_name=raw["song_name"],
                recorded_duration_sec=raw["recorded_duration_sec"],
                strums=[VibeStrumEvent(**s) for s in raw["strums"]],
                star_power_times=raw.get("star_power_times", [])
            )
            print(f"[Vibe Prototype] Loaded {len(trace.strums)} saved strums ({trace.recorded_duration_sec:.1f}s)!")

    if trace is None:
        trace = VibeRecorder.record_session(stem_cache_folder, title)

    if not trace.strums:
        print("[Vibe Prototype] No strums recorded! Exiting.")
        return

    # 2. Detect Tempo from cached drums.wav
    from auto_charter import TempoMapper, ChartSerializer
    drum_path = os.path.join(stem_cache_folder, "drums.wav")
    bpm, count_in_sec, count_in_ticks = TempoMapper.analyze_tempo(drum_path)
    print(f"[Tempo] BPM: {bpm} | Count-In: {count_in_sec:.2f}s")

    # 3. Load Stem Envelopes & Build Vibe-Guided Guitar Track
    envelopes = VibeArbitrator.load_stem_envelopes(stem_cache_folder)
    vibe_guitar = VibeArbitrator.build_vibe_guided_chart(
        stem_cache_folder, trace, envelopes, bpm, count_in_ticks
    )

    tracks = {
        "ExpertSingle": vibe_guitar,
        "HardSingle": vibe_guitar,
        "MediumSingle": vibe_guitar,
        "EasySingle": vibe_guitar,
    }

    # 4. Export playable package
    chart_path = os.path.join(output_folder, "notes.chart")
    ChartSerializer.write_chart(
        output_path=chart_path,
        song_name=f"{title} (Vibe Prototype)",
        artist=artist,
        bpm=bpm,
        count_in_ticks=count_in_ticks,
        tracks=tracks,
        music_filename="song.wav"
    )

    stem_mapping = {
        "drums.wav": os.path.join(stem_cache_folder, "drums.wav"),
        "bass.wav": os.path.join(stem_cache_folder, "bass.wav"),
        "guitar.wav": os.path.join(stem_cache_folder, "guitar.wav"),
        "keys.wav": os.path.join(stem_cache_folder, "piano.wav"),
        "vocals.wav": os.path.join(stem_cache_folder, "vocals.wav"),
        "song.wav": os.path.join(stem_cache_folder, "other.wav"),
    }
    for out_name, src_path in stem_mapping.items():
        if os.path.exists(src_path):
            ChartSerializer.pad_and_export_audio(src_path, os.path.join(output_folder, out_name), count_in_sec)

    duration_sec = librosa.get_duration(path=drum_path) + count_in_sec
    ChartSerializer.write_song_ini(output_folder, f"{title} (Vibe Prototype)", artist, int(duration_sec * 1000))
    print(f"\n[Success!] Vibe-guided chart ready in: {os.path.abspath(output_folder)}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="7-Bit Rocker Vibe Charter Prototype")
    parser.add_argument("stem_dir", help="Path to cached 6-stem folder")
    parser.add_argument("-o", "--out", default="C:\\AutoCharter\\Vibe_Test_Out", help="Output chart folder")
    parser.add_argument("--title", default="Vibe Test Song", help="Song title")
    parser.add_argument("--artist", default="Unknown Artist", help="Artist name")
    args = parser.parse_args()

    run_vibe_prototype(args.stem_dir, args.out, args.title, args.artist)