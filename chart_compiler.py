import pytakt
from pytakt import *

# Standard Rhythm Game Expert 5-Fret MIDI Mapping (C7 to E7 = MIDI 96 to 100)
EXPERT_FRETS = [Pitch(96), Pitch(97), Pitch(98), Pitch(99), Pitch(100)]

# Timing constants (Pytakt uses 480 ticks per quarter note)
GRID_16TH = 120          # 16th-note quantization grid (120 ticks)
MIN_SUSTAIN_TICKS = 240  # Eighth-note threshold (240 ticks) to earn a sustain trail
SUSTAIN_GAP_TICKS = 60   # 32nd-note buffer (60 ticks) between sustained notes
TAP_GATE_TICKS = 20      # Fixed short playing duration for non-sustained tap gems


def build_conductor_and_headers(bpm=140, timesig_num=4, timesig_den=4):
    header_mml = f"""
    $title("Automated Rhythm Game Chart")
    $tempo({bpm})
    $timesig({timesig_num}, {timesig_den})
    $marker("Intro")

    $guitar = $newcontext(tk=1, ch=1)
    $bass   = $newcontext(tk=2, ch=2)
    $drums  = $newcontext(tk=3, ch=10)

    [
        $guitar: {{ $trackname("PART GUITAR") }}
        $bass:   {{ $trackname("PART BASS") }}
        $drums:  {{ $trackname("PART DRUMS") }}
    ]
    """
    return mml(header_mml)


def map_pitches_to_5_lanes(pitches):
    unique_pitches = sorted(list(set(pitches)))

    if len(unique_pitches) > 3:
        unique_pitches = [unique_pitches[0], unique_pitches[1], unique_pitches[-1]]

    mapped = {}
    if len(unique_pitches) == 1:
        lane = int(unique_pitches[0]) % 5
        mapped[unique_pitches[0]] = EXPERT_FRETS[lane]
    else:
        base_lane = min(int(unique_pitches[0]) % 3, 5 - len(unique_pitches))
        for idx, p in enumerate(unique_pitches):
            semitone_span = int(p) - int(unique_pitches[0])
            lane_offset = idx if semitone_span <= 4 else min(idx + 1, 4 - base_lane)
            target_lane = min(4, base_lane + lane_offset)
            mapped[p] = EXPERT_FRETS[target_lane]

    return mapped


def compile_instrument_stem(midi_path, track_num, channel_num):
    raw_score = pytakt.readsmf(midi_path).Filter(pytakt.NoteEvent)
    quantized = raw_score.Render().Quantize(GRID_16TH, saveorg=True)

    for span in quantized.chord_iterator():
        active_events = [ev for ev in span if isinstance(ev, pytakt.NoteEvent)]
        if not active_events:
            continue

        raw_pitches = [ev.n for ev in active_events]
        lane_map = map_pitches_to_5_lanes(raw_pitches)

        used_lanes = set()
        for ev in active_events:
            if ev.n in lane_map and lane_map[ev.n] not in used_lanes:
                ev.n = lane_map[ev.n]
                ev.tk = track_num
                ev.ch = channel_num
                used_lanes.add(ev.n)
            else:
                ev.v = 0

    cleaned_score = quantized.Filter('v > 0')
    events = list(cleaned_score.stream())

    for i, ev in enumerate(events):
        if ev.L < MIN_SUSTAIN_TICKS:
            ev.L = TAP_GATE_TICKS
            ev.du = TAP_GATE_TICKS
        else:
            if i + 1 < len(events):
                next_onset = events[i + 1].t
                max_allowed_len = max(TAP_GATE_TICKS, (next_onset - ev.t) - SUSTAIN_GAP_TICKS)
                ev.L = min(ev.L - SUSTAIN_GAP_TICKS, max_allowed_len)
            else:
                ev.L = max(TAP_GATE_TICKS, ev.L - SUSTAIN_GAP_TICKS)
            ev.du = ev.L

    return cleaned_score.Render()


def build_full_chart(guitar_mid, bass_mid, output_mid="notes.mid", bpm=140):
    conductor = build_conductor_and_headers(bpm=bpm)
    guitar_track = compile_instrument_stem(guitar_mid, track_num=1, channel_num=1)
    bass_track = compile_instrument_stem(bass_mid, track_num=2, channel_num=2)

    full_chart = conductor & guitar_track & bass_track
    full_chart.writesmf(output_mid)
    return full_chart


if __name__ == "__main__":
    print("1. Generating synthetic messy guitar and bass stems...")
    messy_guitar = mml("L8 c> d< e [c e g ^c]~ L16 f> g< a b ^c*")
    messy_guitar.writesmf("raw_guitar.mid")

    messy_bass = mml("o=2 L4 c> c< f g*")
    messy_bass.writesmf("raw_bass.mid")

    print("2. Compiling into multi-track 'notes.mid'...")
    compiled_chart = build_full_chart("raw_guitar.mid", "raw_bass.mid", "notes.mid", bpm=140)
    print("3. Success! 'notes.mid' created in C:\\AutoCharter. Opening Piano Roll viewer...")
    compiled_chart.show()