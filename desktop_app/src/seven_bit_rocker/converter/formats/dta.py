"""Harmonix songs.dta S-expression parser, writer, and pack merger."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any

from seven_bit_rocker.converter.models import SongMetadata


@dataclass
class DtaSymbol:
    name: str

    def __repr__(self) -> str:
        return f"DtaSymbol({self.name!r})"


@dataclass
class DtaQuotedSymbol:
    name: str

    def __repr__(self) -> str:
        return f"DtaQuotedSymbol({self.name!r})"


@dataclass
class DtaString:
    value: str

    def __repr__(self) -> str:
        return f"DtaString({self.value!r})"


DtaValue = int | float | DtaSymbol | DtaQuotedSymbol | DtaString | list[Any]


class DtaParseError(Exception):
    pass


def _strip_comments_and_preproc(text: str) -> str:
    """Handle Harmonix #ifdef/#else/#endif directives (Xbox 360 default) and strip ; comments."""
    out_lines: list[str] = []
    # For RB3 Xbox 360 CONs, assume HX_XBOX is defined and HX_PS3 / HX_WII are not
    defined = {"HX_XBOX", "HX_RB3"}
    stack: list[bool] = [True]

    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped.startswith("#ifdef "):
            sym = stripped[7:].strip()
            stack.append(stack[-1] and (sym in defined))
            continue
        if stripped.startswith("#ifndef "):
            sym = stripped[8:].strip()
            stack.append(stack[-1] and (sym not in defined))
            continue
        if stripped.startswith("#else"):
            if len(stack) > 1:
                parent = stack[-2]
                stack[-1] = parent and (not stack[-1])
            continue
        if stripped.startswith("#endif"):
            if len(stack) > 1:
                stack.pop()
            continue
        if stack[-1]:
            out_lines.append(line)
    return "\n".join(out_lines)


def _tokenize_dta(text: str) -> list[tuple[str, str]]:
    text = _strip_comments_and_preproc(text)
    tokens: list[tuple[str, str]] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in " \t\r\n":
            i += 1
            continue
        if ch == ";":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch == "(":
            tokens.append(("LPAREN", "("))
            i += 1
            continue
        if ch == ")":
            tokens.append(("RPAREN", ")"))
            i += 1
            continue
        if ch == '"':
            i += 1
            buf: list[str] = []
            while i < n and text[i] != '"':
                if text[i] == "\\" and i + 1 < n:
                    nxt = text[i + 1]
                    if nxt == "n":
                        buf.append("\n")
                    elif nxt == "t":
                        buf.append("\t")
                    else:
                        buf.append(nxt)
                    i += 2
                else:
                    buf.append(text[i])
                    i += 1
            i += 1  # consume closing quote
            tokens.append(("STRING", "".join(buf)))
            continue
        if ch == "'":
            i += 1
            buf = []
            while i < n and text[i] != "'":
                buf.append(text[i])
                i += 1
            i += 1
            tokens.append(("QSYM", "".join(buf)))
            continue
        # Bare atom (number or symbol)
        start = i
        while i < n and text[i] not in " \t\r\n();\"'":
            i += 1
        atom = text[start:i]
        tokens.append(("ATOM", atom))
    return tokens


_INT_RE = re.compile(r"^[+-]?\d+$")
_HEX_RE = re.compile(r"^0x[0-9a-fA-F]+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+\.?)(?:[eE][+-]?\d+)?$")


def _parse_atom(atom: str) -> Any:
    if _INT_RE.match(atom):
        return int(atom, 10)
    if _HEX_RE.match(atom):
        return int(atom, 16)
    if _FLOAT_RE.match(atom):
        return float(atom)
    return DtaSymbol(atom)


def parse_dta(raw: bytes | str) -> list[list[Any]]:
    """Parse a songs.dta file into a list of top-level S-expression lists."""
    if isinstance(raw, bytes):
        # Try UTF-8 first, then Latin-1 fallback for older RB1/RB2 customs
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
    else:
        text = raw

    tokens = _tokenize_dta(text)
    pos = 0
    n = len(tokens)

    def parse_expr() -> Any:
        nonlocal pos
        if pos >= n:
            raise DtaParseError("Unexpected end of DTA")
        kind, val = tokens[pos]
        if kind == "LPAREN":
            pos += 1
            items: list[Any] = []
            while pos < n and tokens[pos][0] != "RPAREN":
                items.append(parse_expr())
            if pos >= n:
                raise DtaParseError("Unclosed '(' in DTA")
            pos += 1  # consume RPAREN
            return items
        if kind == "RPAREN":
            raise DtaParseError("Unexpected ')' in DTA")
        pos += 1
        if kind == "STRING":
            return DtaString(val)
        if kind == "QSYM":
            return DtaQuotedSymbol(val)
        return _parse_atom(val)

    roots: list[list[Any]] = []
    while pos < n:
        expr = parse_expr()
        if isinstance(expr, list):
            roots.append(expr)
    return roots


def _sym_name(node: Any) -> str | None:
    if isinstance(node, (DtaSymbol, DtaQuotedSymbol)):
        return node.name
    if isinstance(node, DtaString):
        return node.value
    if isinstance(node, str):
        return node
    return None


def _as_str(node: Any, default: str = "") -> str:
    if isinstance(node, DtaString):
        return node.value
    if isinstance(node, (DtaSymbol, DtaQuotedSymbol)):
        return node.name
    if isinstance(node, (int, float)):
        return str(node)
    return default


def find_prop(entry: list[Any], key: str) -> list[Any] | None:
    for item in entry:
        if isinstance(item, list) and item and _sym_name(item[0]) == key:
            return item
    return None


def set_prop(entry: list[Any], key: str, values: list[Any]) -> None:
    for idx, item in enumerate(entry):
        if isinstance(item, list) and item and _sym_name(item[0]) == key:
            entry[idx] = [DtaSymbol(key), *values]
            return
    entry.append([DtaSymbol(key), *values])


def serialize_dta_node(node: Any, indent: int = 0) -> str:
    if isinstance(node, DtaString):
        escaped = node.value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
        return f'"{escaped}"'
    if isinstance(node, DtaQuotedSymbol):
        return f"'{node.name}'"
    if isinstance(node, DtaSymbol):
        return node.name
    if isinstance(node, bool):
        return "1" if node else "0"
    if isinstance(node, int):
        return str(node)
    if isinstance(node, float):
        # Preserve clean floats like 0.0, -1.0
        s = f"{node:.4f}".rstrip("0").rstrip(".")
        return s if "." in s else f"{s}.0"
    if isinstance(node, list):
        if not node:
            return "()"
        # Compact single-line for leaf lists with no nested lists
        if all(not isinstance(x, list) for x in node):
            inner = " ".join(serialize_dta_node(x) for x in node)
            if len(inner) < 90:
                return f"({inner})"
        pad = "   " * indent
        child_pad = "   " * (indent + 1)
        lines = [f"({serialize_dta_node(node[0], indent + 1)}"]
        for child in node[1:]:
            lines.append(f"{child_pad}{serialize_dta_node(child, indent + 1)}")
        lines.append(f"{pad})")
        return "\n".join(lines)
    return str(node)


def serialize_dta(entries: list[list[Any]]) -> bytes:
    body = "\n\n".join(serialize_dta_node(e, 0) for e in entries) + "\n"
    return body.encode("utf-8")


def sanitize_shortname(text: str, fallback: str = "custom_song") -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]", "", text.lower().replace(" ", "_").replace("-", "_"))
    cleaned = cleaned.strip("_")
    if not cleaned:
        cleaned = fallback
    if cleaned[0].isdigit():
        cleaned = "s_" + cleaned
    return cleaned[:28]


def generate_numeric_song_id(shortname: str, artist: str = "", title: str = "") -> int:
    digest = hashlib.sha1(f"{shortname}|{artist}|{title}".encode("utf-8")).digest()
    val = int.from_bytes(digest[:4], "big") & 0x3FFFFFFF
    # Keep in safe custom ID range 1_000_000_000 .. 1_999_999_999
    return 1_000_000_000 + (val % 999_999_999)


def dta_entry_to_metadata(entry: list[Any]) -> tuple[SongMetadata, dict[str, Any]]:
    """Extract SongMetadata and audio track mapping from a parsed songs.dta entry."""
    shortname = _sym_name(entry[0]) or "custom_song"
    name_prop = find_prop(entry, "name")
    artist_prop = find_prop(entry, "artist")
    album_prop = find_prop(entry, "album_name")
    genre_prop = find_prop(entry, "genre")
    sub_genre_prop = find_prop(entry, "sub_genre")
    year_prop = find_prop(entry, "year_released")
    track_num_prop = find_prop(entry, "album_track_number")
    author_prop = find_prop(entry, "author")
    song_id_prop = find_prop(entry, "song_id")
    length_prop = find_prop(entry, "song_length")
    preview_prop = find_prop(entry, "preview")
    vocal_parts_prop = find_prop(entry, "vocal_parts")
    vocal_gender_prop = find_prop(entry, "vocal_gender")
    rating_prop = find_prop(entry, "rating")
    encoding_prop = find_prop(entry, "encoding")

    rank_prop = find_prop(entry, "rank")
    ranks: dict[str, int] = {}
    if rank_prop:
        for item in rank_prop[1:]:
            if isinstance(item, list) and len(item) >= 2:
                k = _sym_name(item[0])
                if k and isinstance(item[1], (int, float)):
                    ranks[k] = int(item[1])

    song_block = find_prop(entry, "song") or []
    song_path_prop = find_prop(song_block, "name")
    tracks_prop = find_prop(song_block, "tracks")
    pans_prop = find_prop(song_block, "pans")
    vols_prop = find_prop(song_block, "vols")
    cores_prop = find_prop(song_block, "cores")
    hopo_prop = find_prop(song_block, "hopo_threshold")
    mute_prop = find_prop(song_block, "mute_volume")
    drum_bank_prop = find_prop(song_block, "drum_bank")

    track_map: dict[str, list[int]] = {}
    if tracks_prop and len(tracks_prop) >= 2 and isinstance(tracks_prop[1], list):
        for t in tracks_prop[1]:
            if isinstance(t, list) and len(t) >= 2:
                role = _sym_name(t[0])
                if not role:
                    continue
                if isinstance(t[1], list):
                    track_map[role] = [int(x) for x in t[1] if isinstance(x, (int, float))]
                elif isinstance(t[1], (int, float)):
                    track_map[role] = [int(t[1])]

    pans = [float(x) for x in pans_prop[1]] if pans_prop and len(pans_prop) > 1 and isinstance(pans_prop[1], list) else []
    vols = [float(x) for x in vols_prop[1]] if vols_prop and len(vols_prop) > 1 and isinstance(vols_prop[1], list) else []
    cores = [int(x) for x in cores_prop[1]] if cores_prop and len(cores_prop) > 1 and isinstance(cores_prop[1], list) else []

    sid = 0
    if song_id_prop and len(song_id_prop) > 1 and isinstance(song_id_prop[1], int):
        sid = song_id_prop[1]

    meta = SongMetadata(
        name=_as_str(name_prop[1], shortname) if name_prop and len(name_prop) > 1 else shortname,
        artist=_as_str(artist_prop[1], "Unknown Artist") if artist_prop and len(artist_prop) > 1 else "Unknown Artist",
        album=_as_str(album_prop[1], "") if album_prop and len(album_prop) > 1 else "",
        genre=_as_str(genre_prop[1], "Rock") if genre_prop and len(genre_prop) > 1 else "Rock",
        sub_genre=_as_str(sub_genre_prop[1], "") if sub_genre_prop and len(sub_genre_prop) > 1 else "",
        year=int(year_prop[1]) if year_prop and len(year_prop) > 1 and isinstance(year_prop[1], (int, float)) else 2000,
        track_number=int(track_num_prop[1]) if track_num_prop and len(track_num_prop) > 1 and isinstance(track_num_prop[1], (int, float)) else 1,
        charter=_as_str(author_prop[1], "") if author_prop and len(author_prop) > 1 else "",
        shortname=shortname,
        song_id=sid,
        song_length_ms=int(length_prop[1]) if length_prop and len(length_prop) > 1 and isinstance(length_prop[1], (int, float)) else 0,
        preview_start_ms=int(preview_prop[1]) if preview_prop and len(preview_prop) > 1 and isinstance(preview_prop[1], (int, float)) else 30000,
        preview_end_ms=int(preview_prop[2]) if preview_prop and len(preview_prop) > 2 and isinstance(preview_prop[2], (int, float)) else 60000,
        vocal_parts=int(vocal_parts_prop[1]) if vocal_parts_prop and len(vocal_parts_prop) > 1 and isinstance(vocal_parts_prop[1], (int, float)) else 1,
        vocal_gender=_as_str(vocal_gender_prop[1], "male") if vocal_gender_prop and len(vocal_gender_prop) > 1 else "male",
        drum_bank=_as_str(drum_bank_prop[1], "sfx/kit01_bank.milo") if drum_bank_prop and len(drum_bank_prop) > 1 else "sfx/kit01_bank.milo",
        hopo_threshold=int(hopo_prop[1]) if hopo_prop and len(hopo_prop) > 1 and isinstance(hopo_prop[1], (int, float)) else 170,
        mute_volume=float(mute_prop[1]) if mute_prop and len(mute_prop) > 1 and isinstance(mute_prop[1], (int, float)) else -96.0,
        rank_band=ranks.get("band", 0),
        rank_guitar=ranks.get("guitar", 0),
        rank_bass=ranks.get("bass", 0),
        rank_drum=ranks.get("drum", 0),
        rank_vocals=ranks.get("vocals", 0),
        rank_keys=ranks.get("keys", 0),
        rank_real_keys=ranks.get("real_keys", 0),
        rank_real_guitar=ranks.get("real_guitar", 0),
        rank_real_bass=ranks.get("real_bass", 0),
        rating=int(rating_prop[1]) if rating_prop and len(rating_prop) > 1 and isinstance(rating_prop[1], (int, float)) else 2,
        encoding=_as_str(encoding_prop[1], "utf8") if encoding_prop and len(encoding_prop) > 1 else "utf8",
    )

    audio_info = {
        "song_base_path": _as_str(song_path_prop[1], f"songs/{shortname}/{shortname}") if song_path_prop and len(song_path_prop) > 1 else f"songs/{shortname}/{shortname}",
        "tracks": track_map,
        "pans": pans,
        "vols": vols,
        "cores": cores,
    }
    return meta, audio_info


_RB3_GENRE_MAP: list[tuple[tuple[str, ...], tuple[str, str]]] = [
    (("alternative", "alt rock", "alt-rock", "grunge", "post-rock", "shoegaze"), ("alternative", "subgenre_alternative")),
    (("classic rock", "classic_rock", "70s rock", "60s rock"), ("classicrock", "subgenre_classicrock")),
    (("indie",), ("indierock", "subgenre_indierock")),
    (("metal", "heavy metal", "thrash", "death", "hardcore", "djent"), ("metal", "subgenre_metal")),
    (("punk", "pop punk", "ska"), ("punk", "subgenre_punk")),
    (("pop rock", "pop", "synthpop", "christmas", "holiday"), ("poprock", "subgenre_pop")),
    (("country", "folk", "americana", "bluegrass"), ("country", "subgenre_country")),
    (("blues", "r&b", "soul", "funk"), ("blues", "subgenre_blues")),
    (("electronic", "edm", "techno", "house", "synth", "dance", "trance"), ("popdanceelectronic", "subgenre_electronic")),
    (("jazz", "fusion", "swing"), ("jazz", "subgenre_jazz")),
    (("hip-hop", "hip hop", "rap"), ("hiphoprap", "subgenre_hiphoprap")),
    (("prog", "progressive"), ("prog", "subgenre_prog")),
    (("emo",), ("emo", "subgenre_emo")),
    (("reggae",), ("reggaeska", "subgenre_reggae")),
    (("southern",), ("southernrock", "subgenre_southernrock")),
    (("hard rock",), ("rock", "subgenre_hardrock")),
]


def _map_rb3_genre(genre: str, explicit_sub_genre: str = "") -> tuple[str, str]:
    low = (genre or "").strip().lower()
    g_sym, sg_sym = ("rock", "subgenre_rock")
    for needles, pair in _RB3_GENRE_MAP:
        if any(n in low for n in needles):
            g_sym, sg_sym = pair
            break
    if explicit_sub_genre:
        sg_sym = sanitize_shortname(explicit_sub_genre, sg_sym)
    return g_sym, sg_sym


def build_dta_entry(
    meta: SongMetadata,
    shortname: str,
    tracks_mapping: list[tuple[str, list[int]]],
    pans: list[float],
    vols: list[float],
    cores: list[int],
    crowd_channels: list[int] | None = None,
) -> list[Any]:
    """Build a complete RB3-compliant songs.dta entry from SongMetadata and audio stems."""
    sid = meta.song_id or generate_numeric_song_id(shortname, meta.artist, meta.name)
    song_len = max(meta.song_length_ms, 1000)
    prev_start = max(0, min(meta.preview_start_ms, max(0, song_len - 5000)))
    prev_end = max(prev_start + 5000, min(meta.preview_end_ms, song_len))
    if prev_end > song_len:
        prev_end = song_len
        prev_start = max(0, prev_end - 30000)

    tracks_dict = {role: list(chs) for role, chs in tracks_mapping}
    tracks_sexpr = [[DtaSymbol(role), list(chs)] for role, chs in tracks_mapping]

    c_drum = len(tracks_dict.get("drum", []))
    c_bass = len(tracks_dict.get("bass", []))
    c_guitar = len(tracks_dict.get("guitar", []))
    c_vocals = len(tracks_dict.get("vocals", []))
    c_keys = len(tracks_dict.get("keys", []))
    c_backing = max(0, len(pans) - (c_drum + c_bass + c_guitar + c_vocals + c_keys))
    tracks_count = [c_drum, c_bass, c_guitar, c_vocals, c_keys, c_backing]

    vocal_parts = meta.vocal_parts if (c_vocals > 0 or meta.rank_vocals > 0) else 0

    song_sub: list[Any] = [
        DtaSymbol("song"),
        [DtaSymbol("name"), DtaString(f"songs/{shortname}/{shortname}")],
        [DtaSymbol("tracks_count"), tracks_count],
        [DtaSymbol("tracks"), tracks_sexpr],
        [DtaSymbol("pans"), pans],
        [DtaSymbol("vols"), vols],
        [DtaSymbol("cores"), cores],
        [DtaSymbol("vocal_parts"), vocal_parts],
        [DtaSymbol("drum_solo"), [DtaSymbol("seqs"), [DtaSymbol("kick.cue"), DtaSymbol("snare.cue"), DtaSymbol("tom1.cue"), DtaSymbol("tom2.cue"), DtaSymbol("crash.cue")]]],
        [DtaSymbol("drum_freestyle"), [DtaSymbol("seqs"), [DtaSymbol("kick.cue"), DtaSymbol("snare.cue"), DtaSymbol("hat.cue"), DtaSymbol("ride.cue"), DtaSymbol("crash.cue")]]],
        [DtaSymbol("hopo_threshold"), meta.hopo_threshold],
        [DtaSymbol("mute_volume"), meta.mute_volume],
        [DtaSymbol("mute_volume_vocals"), -12],
    ]
    if crowd_channels:
        song_sub.append([DtaSymbol("crowd_channels"), *crowd_channels])

    ranks = [
        [DtaSymbol("drum"), meta.rank_drum],
        [DtaSymbol("guitar"), meta.rank_guitar],
        [DtaSymbol("bass"), meta.rank_bass],
        [DtaSymbol("vocals"), meta.rank_vocals],
        [DtaSymbol("keys"), meta.rank_keys],
        [DtaSymbol("real_keys"), meta.rank_real_keys],
        [DtaSymbol("real_guitar"), meta.rank_real_guitar],
        [DtaSymbol("real_bass"), meta.rank_real_bass],
        [DtaSymbol("band"), meta.rank_band or 165],
    ]

    genre_sym, sub_genre_sym = _map_rb3_genre(meta.genre, meta.sub_genre)
    drum_bank_sym = DtaSymbol((meta.drum_bank or "sfx/kit01_bank.milo").strip('"'))

    entry: list[Any] = [
        DtaSymbol(shortname),
        [DtaSymbol("name"), DtaString(meta.name)],
        [DtaSymbol("artist"), DtaString(meta.artist or "Unknown Artist")],
        [DtaSymbol("master"), 1],
        [DtaSymbol("song_id"), sid],
        song_sub,
        [DtaSymbol("bank"), DtaString("sfx/tambourine_bank.milo")],
        [DtaSymbol("drum_bank"), drum_bank_sym],
        [DtaSymbol("anim_tempo"), 32],
        [DtaSymbol("song_scroll_speed"), 2300],
        [DtaSymbol("preview"), prev_start, prev_end],
        [DtaSymbol("song_length"), song_len],
        [DtaSymbol("rank"), *ranks],
        [DtaSymbol("solo"), [DtaSymbol("guitar"), DtaSymbol("vocal_percussion")]],
        [DtaSymbol("format"), 10],
        [DtaSymbol("version"), 30],
        [DtaSymbol("game_origin"), DtaSymbol("ugc_plus")],
        [DtaSymbol("rating"), meta.rating],
        [DtaSymbol("genre"), DtaSymbol(genre_sym)],
        [DtaSymbol("sub_genre"), DtaSymbol(sub_genre_sym)],
        [DtaSymbol("vocal_gender"), DtaSymbol(meta.vocal_gender or "male")],
        [DtaSymbol("year_released"), max(1900, min(2099, meta.year or 2000))],
        [DtaSymbol("album_art"), 1],
        [DtaSymbol("album_name"), DtaString(meta.album or "")],
        [DtaSymbol("album_track_number"), max(1, meta.track_number or 1)],
        [DtaSymbol("tuning_offset_cents"), 0],
        [DtaSymbol("guide_pitch_volume"), -3.0],
        [DtaSymbol("encoding"), DtaSymbol("utf8")],
    ]
    if meta.charter:
        entry.append([DtaSymbol("author"), DtaString(meta.charter)])
    return entry


def deduplicate_dta_entry(
    entry: list[Any],
    desired_shortname: str,
    used_shortnames: set[str],
    used_song_ids: set[int],
) -> tuple[list[Any], str, int]:
    """Return a deep-ish patched copy of a songs.dta entry with unique shortname and song_id."""
    import copy

    patched = copy.deepcopy(entry)
    base = sanitize_shortname(desired_shortname)
    short = base
    suffix = 2
    while short in used_shortnames:
        tail = f"_{suffix}"
        short = f"{base[: 28 - len(tail)]}{tail}"
        suffix += 1
    used_shortnames.add(short)

    patched[0] = DtaSymbol(short)
    song_block = find_prop(patched, "song")
    if song_block is not None:
        set_prop(song_block, "name", [DtaString(f"songs/{short}/{short}")])

    sid_prop = find_prop(patched, "song_id")
    sid = sid_prop[1] if sid_prop and len(sid_prop) > 1 and isinstance(sid_prop[1], int) else 0
    if sid <= 0 or sid in used_song_ids:
        sid = generate_numeric_song_id(short)
        while sid in used_song_ids:
            sid += 1
        set_prop(patched, "song_id", [sid])
    used_song_ids.add(sid)

    return patched, short, sid
