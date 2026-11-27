# AI Song Advisor Add-On (`addons/ai_song_advisor`)

Optional, self-contained pre-flight advisor for **7-Bit Rocker / AutoCharter (`v6.0.0`)**.

It combines **verified song references** (MusicBrainz, iTunes, Wikipedia, ID3/album tags) with AutoCharter's **Demucs 6-stem acoustic fingerprints** and recommends conservative `chart_hints.json` routing & `album_metadata.json` tags — strictly bounded by audio-evidence veto rails so no LLM can override real stems or manual rules.

## Backends (`--backend`)

| Backend | Requirements | Grounding & Schema |
|---|---|---|
| **`auto`** (default) | Tries `gemini` → `openai` → local `ollama` → `heuristic` | Best available |
| **`gemini`** | `GEMINI_API_KEY` or `GOOGLE_API_KEY` (uses `google-genai` >= 3.x or Interactions REST; default `gemini-4-hydrogen`, or `--model auto` for smart `hydrogen` ↔ `neon` routing) | Built-in `google_search` + strict JSON Schema |
| **`openai`** | `OPENAI_API_KEY` (optional `OPENAI_BASE_URL` / `OPENAI_MODEL`, default `gpt-4o-mini`) | JSON object mode |
| **`ollama`** | Local/remote Ollama (`OLLAMA_HOST`, default `http://localhost:11434`, `OLLAMA_MODEL`, default `llama3.2`) | Local JSON chat |
| **`heuristic`** | **Zero API keys required** (free, deterministic) | Wikipedia + MusicBrainz + iTunes + stem fingerprint |

Optional Gemini SDK install (falls back cleanly to `requests` REST if omitted):

```powershell
pip install -U google-genai
$env:GEMINI_API_KEY = "your-api-key"
```

## Usage

Preview advice without modifying any files:

```powershell
python 7br.py advise "02 Run, Rudolph, Run"
python 7br.py advise --input-dir "G:\My Drive\AutoCharter_Bridge\Stems_Output\Jingle Bell Rock"
```

Write tagged AI hints (`"_source": "ai_song_advisor"`) into an album folder (manual entries are **never** overwritten):

```powershell
python 7br.py advise --input-dir "G:\My Drive\AutoCharter_Bridge\Stems_Output\Album" --apply
```

Remove all AI-written entries from an album folder while preserving manual entries:

```powershell
python 7br.py advise --input-dir "G:\My Drive\AutoCharter_Bridge\Stems_Output\Album" --clear-ai
```

Run an interactive opt-in compile pass on one song (`--ai-advise`):

```powershell
python 7br.py chart "02 Run, Rudolph, Run" --ai-advise
```

## Guardrails & Precedence

Precedence is strictly:

`Explicit CLI flags` > `Manual chart_hints.json` > `Audio-Evidence Veto Rails` > `AI Song Advisor` > `Core AutoCharter DSP`

- Dials suggested by AI are bounded to **`[4, 7]`**.
- Suggestions below `min_confidence` (`0.60`) clear `chart_hints` cleanly while keeping verified metadata.
- Full-band tracks with active drums (`drums_rms >= 0.015`) automatically veto acoustic `bass="rhythm_split"` and `drums=false`.

## Clean 1-Step Removal

To uninstall completely (core DSP & all other `7br.py` commands remain 100% intact):

```powershell
Remove-Item -Recurse -Force C:\AutoCharter\addons\ai_song_advisor
```
