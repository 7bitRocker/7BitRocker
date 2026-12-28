"""Clone Hero / YARG song.ini reader, writer, and RB3 difficulty tier mapping."""

from __future__ import annotations

from seven_bit_rocker.converter.models import SongMetadata

# RB3 rank thresholds -> CH 0..6 tier
_RB3_THRESHOLDS = {
    "band": [0, 165, 215, 243, 267, 292, 345],
    "guitar": [0, 139, 176, 221, 267, 333, 409],
    "bass": [0, 135, 181, 228, 293, 364, 436],
    "drum": [0, 124, 151, 178, 242, 345, 448],
    "vocals": [0, 132, 175, 218, 279, 353, 427],
    "keys": [0, 153, 211, 269, 327, 385, 443],
}

# Representative RB3 rank values for each CH tier (0..6)
_CH_TO_RB3 = {
    "band": [1, 165, 215, 243, 267, 292, 375],
    "guitar": [1, 139, 176, 221, 267, 333, 425],
    "bass": [1, 135, 181, 228, 293, 364, 450],
    "drum": [1, 124, 151, 178, 242, 345, 460],
    "vocals": [1, 132, 175, 218, 279, 353, 440],
    "keys": [1, 153, 211, 269, 327, 385, 460],
}


def rb3_rank_to_ch_diff(instrument: str, rank: int) -> int:
    if rank <= 0:
        return -1
    thresholds = _RB3_THRESHOLDS.get(instrument, _RB3_THRESHOLDS["guitar"])
    tier = 0
    for idx, thresh in enumerate(thresholds):
        if rank >= thresh:
            tier = idx
    return min(6, tier)


def ch_diff_to_rb3_rank(instrument: str, diff: int) -> int:
    if diff < 0:
        return 0
    idx = min(6, max(0, diff))
    table = _CH_TO_RB3.get(instrument, _CH_TO_RB3["guitar"])
    return table[idx]


def parse_song_ini(raw: bytes | str) -> dict[str, str]:
    if isinstance(raw, bytes):
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
    else:
        text = raw.lstrip("\ufeff")

    props: dict[str, str] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("[") or s.startswith(";") or s.startswith("#"):
            continue
        if "=" not in s:
            continue
        k, v = s.split("=", 1)
        props[k.strip().lower()] = v.strip()
    return props


def _int_or(val: str | None, default: int) -> int:
    if val is None or val == "":
        return default
    try:
        return int(float(val))
    except ValueError:
        return default


def song_ini_to_metadata(props: dict[str, str], fallback_name: str = "Unknown Song") -> SongMetadata:
    diff_band = _int_or(props.get("diff_band"), -1)
    diff_guitar = _int_or(props.get("diff_guitar"), -1)
    diff_bass = _int_or(props.get("diff_bass"), -1)
    diff_drums = _int_or(props.get("diff_drums"), -1)
    diff_vocals = _int_or(props.get("diff_vocals"), -1)
    diff_keys = _int_or(props.get("diff_keys"), -1)

    preview_start = _int_or(props.get("preview_start_time"), 30000)
    if preview_start < 0:
        preview_start = 30000
    song_len = max(0, _int_or(props.get("song_length"), 0))
    preview_end = preview_start + 30000

    return SongMetadata(
        name=props.get("name") or fallback_name,
        artist=props.get("artist") or "Unknown Artist",
        album=props.get("album") or "",
        genre=props.get("genre") or "Rock",
        year=_int_or(props.get("year"), 2000),
        track_number=_int_or(props.get("album_track") or props.get("track"), 1),
        charter=props.get("charter") or props.get("frets") or "",
        song_length_ms=song_len,
        preview_start_ms=preview_start,
        preview_end_ms=preview_end,
        hopo_threshold=_int_or(props.get("hopo_frequency"), 170),
        diff_band=diff_band,
        diff_guitar=diff_guitar,
        diff_bass=diff_bass,
        diff_drums=diff_drums,
        diff_vocals=diff_vocals,
        diff_keys=diff_keys,
        diff_guitarghl=_int_or(props.get("diff_guitarghl"), -1),
        diff_bassghl=_int_or(props.get("diff_bassghl"), -1),
        rank_band=ch_diff_to_rb3_rank("band", diff_band),
        rank_guitar=ch_diff_to_rb3_rank("guitar", diff_guitar),
        rank_bass=ch_diff_to_rb3_rank("bass", diff_bass),
        rank_drum=ch_diff_to_rb3_rank("drum", diff_drums),
        rank_vocals=ch_diff_to_rb3_rank("vocals", diff_vocals),
        rank_keys=ch_diff_to_rb3_rank("keys", diff_keys),
    )


def build_song_ini(meta: SongMetadata, active_instruments: list[str] | None = None) -> bytes:
    """Serialize SongMetadata into a clean Clone Hero / YARG song.ini."""
    insts = set(active_instruments or [])

    def tier(field_diff: int, rb_inst: str, rb_rank: int, ch_inst: str) -> int:
        if field_diff >= 0:
            return field_diff
        if rb_rank > 0:
            return rb3_rank_to_ch_diff(rb_inst, rb_rank)
        if ch_inst in insts:
            return 2
        return -1

    d_band = meta.diff_band if meta.diff_band >= 0 else rb3_rank_to_ch_diff("band", meta.rank_band)
    d_guitar = tier(meta.diff_guitar, "guitar", meta.rank_guitar, "guitar")
    d_bass = tier(meta.diff_bass, "bass", meta.rank_bass, "bass")
    d_drums = tier(meta.diff_drums, "drum", meta.rank_drum, "drums")
    d_vocals = tier(meta.diff_vocals, "vocals", meta.rank_vocals, "vocals")
    d_keys = tier(meta.diff_keys, "keys", meta.rank_keys, "keys")

    lines = [
        "[song]",
        f"name = {meta.name}",
        f"artist = {meta.artist}",
        f"album = {meta.album}",
        f"genre = {meta.genre}",
        f"year = {meta.year}",
        f"charter = {meta.charter or 'Harmonix / 7BR Mixer'}",
        f"song_length = {max(0, meta.song_length_ms)}",
        f"preview_start_time = {max(0, meta.preview_start_ms)}",
        f"album_track = {max(1, meta.track_number)}",
        f"diff_band = {d_band}",
        f"diff_guitar = {d_guitar}",
        f"diff_bass = {d_bass}",
        f"diff_drums = {d_drums}",
        f"diff_vocals = {d_vocals}",
        f"diff_keys = {d_keys}",
        f"diff_guitarghl = {meta.diff_guitarghl}",
        f"diff_bassghl = {meta.diff_bassghl}",
        "pro_drums = True",
        "five_lane_drums = False",
        f"loading_phrase = Converted with 7BR Mixer",
    ]
    return ("\n".join(lines) + "\n").encode("utf-8")
