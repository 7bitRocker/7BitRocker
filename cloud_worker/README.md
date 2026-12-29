# 7-Bit Rocker (`v8.0.0`) — Optional Cloud & LAN GPU Stem Separation

**7-Bit Rocker is 100% local and offline by default.** Once stems exist, the pure-DSP charting compilers (`tempo_and_drums`, `guitar_charter`, `bass_charter`, `keys_and_synths`, `human_feel_coach`) finish in seconds on any modern CPU.

If your laptop does **not** have a discrete NVIDIA GPU, Stage 1 6-stem separation (`htdemucs_6s` / `BS-Roformer-SW`) is the only heavy step. You have **two `$0` opt-in ways** to run Stage 1 on a fast GPU while keeping charting, dial tweaks, and format exports 100% local:

---

## Option A: Free Google Colab T4 GPU Notebook (No Credit Card, Browser-Based)

Best for casual players or album batches when you don't want to set up a cloud developer account:

1. Click **FREE COLAB GPU STEMMER** inside 7-Bit Rocker (or upload [`7Bit_Rocker_Colab_GPU_Stemmer.ipynb`](7Bit_Rocker_Colab_GPU_Stemmer.ipynb) to [Google Colab](https://colab.research.google.com/)).
2. In Colab, choose **`Runtime` → `Change runtime type` → `T4 GPU` → `Save`**.
3. Run **Step 1** (~45s setup) and **Step 2** (upload your `.mp3`/`.flac`/`.wav`).
4. Colab separates all 6 lossless FLAC stems in ~30–60s and downloads **`<Song>_7BR_Stems.zip`**.
5. Drag **`<Song>_7BR_Stems.zip`** (no need to unzip!) straight onto **Step 1** in 7-Bit Rocker and click **ROCK!**.

---

## Option B: Seamless In-App "Click ROCK!" Cloud GPU (Bring-Your-Own Modal L4 GPU)

Best for power charters who want **1-click stem separation right inside 7-Bit Rocker**. Modal's Starter plan includes **`$30/month` in renewing free GPU credits** (~3,000+ songs/month on an NVIDIA L4 GPU, scaling to `$0.00` the instant each song finishes).

### One-Time 5-Minute Setup (Your Own Personal Modal Account)

1. **Create a Modal Account & Set a `$30` Spend Cap:**
   * Sign up at <https://modal.com>.
   * **Important first step:** Open **Settings → Billing** and set your **Monthly Workspace Spend Limit to `$30`** so your card can never be charged over the free monthly credit allowance.
2. **Create a Proxy Auth Token (Keeps Your Endpoint Private):**
   * Open **Settings → Proxy Auth Tokens → New Token**.
   * Copy the **Token ID** (`wk-...`) and **Token Secret** (`ws-...`). Combine them with a colon (or period):
     ```text
     wk-yourtokenid:ws-yourtokensecret
     ```
   * *(If your Modal workspace uses environment-scoped tokens, grant it access to `main` via `modal workspace proxy-tokens allow wk-yourtokenid main`.)*
3. **Deploy Your Personal Worker:**
   ```powershell
   pip install modal
   modal setup
   modal deploy cloud_worker/modal_stem_worker.py
   ```
   Modal will print two URLs ending in `--7br-stem-separate.<region>.modal.run` and `--7br-stem-health.<region>.modal.run`.
4. **Connect Inside 7-Bit Rocker:**
   * Open **7-Bit Rocker → `4. SETTINGS` → `CLOUD & REMOTE GPU STEMMER (OPT-IN)`**.
   * Enable **Use Custom Remote GPU Stem Endpoint for Full-Mix Songs**.
   * Paste your **`https://<workspace>--7br-stem-separate.<region>.modal.run`** URL and your **`wk-...:ws-...`** token, then click **TEST CONNECTION**.
   * Now whenever you drop an `.mp3`/`.flac` in **1. AUTO-CHARTER** and click **ROCK!**, 7-Bit Rocker separates the 6 lossless stems on your L4 GPU in ~20–30s, caches them locally, and runs all DSP charting & future difficulty dial tweaks locally!
   * **Optional 12-Stem Orchestral Mode (`Meta DeFormer`):** Select **Meta DeFormer 12-Stem (`deformer_m`)** as your Remote Model in Settings to unlock isolated brass/wind, orchestral strings, acoustic vs electric guitar, acoustic piano vs synth, and pitched percussion stems. 7-Bit Rocker automatically routes your Modal `7br-stem-separate` URL to the dedicated H100 `7br-deformer-separate` worker deployed by `modal_stem_worker.py` (no URL edit required). Pair it with **Orchestral / Non-Traditional Ensemble Mode** in Step 3 (or `--ensemble-mode --deformer` on CLI) to chart holiday, orchestral, jazz, and film-score tracks across the full band.

---

## Option C: Self-Hosted Home Gaming PC Over Wi-Fi (`--serve-local`)

Have a gaming desktop with an NVIDIA RTX GPU in another room and want to chart from a thin laptop over your home LAN?

1. On your gaming PC (with CUDA PyTorch + `audio-separator[gpu]`, `fastapi`, `uvicorn`, `python-multipart` installed):
   ```powershell
   python cloud_worker/modal_stem_worker.py --serve-local --host 0.0.0.0 --port 8765 --token my-home-lan-secret-123
   ```
2. On your laptop in **7-Bit Rocker → `4. SETTINGS`**:
   * Endpoint URL: `http://<GAMING-PC-LAN-IP>:8765/separate`
   * Auth Token: `my-home-lan-secret-123`

---

## Option D: Any Cloud GPU via Docker (RunPod, Vast.ai, Lambda, Cloud Run GPU, HF Spaces)

Deploy [`Dockerfile`](Dockerfile) on any GPU host that runs Docker and exposes an HTTP port:

```bash
# Build with optional Meta DeFormer 12-stem support (CC-BY-NC 4.0, personal use):
docker build -t 7br-gpu-stemmer cloud_worker/

# Or build 6-stem only (no DeFormer):
docker build --build-arg INSTALL_DEFORMER=0 -t 7br-gpu-stemmer cloud_worker/

# Run (inject your own secret token >= 8 chars; respects $PORT automatically):
docker run --gpus all -p 8765:8765 \
  -e SEVENBR_WORKER_TOKEN="your-secret-token-here" \
  -v 7br_models:/models \
  7br-gpu-stemmer
```

Then paste **`https://<your-gpu-host>/separate`** and your token into **7-Bit Rocker → `4. SETTINGS`**.

---

## 7-Bit Rocker Remote Stemmer HTTP Protocol (`v1`)

Any custom server or adapter implementing these **2 endpoints** works directly with 7-Bit Rocker:

* **Auth Headers:** `Authorization: Bearer <token>` (generic) or `Modal-Key` + `Modal-Secret` (`wk-...:ws-...`).
* **`GET /health`** → `200 OK` JSON: `{ "ok": true, "device": "NVIDIA RTX 4090", "service": "..." }`.
* **`POST /separate`** (`multipart/form-data`: `file=<audio>`, `model=<bs_roformer_sw|deformer_m|htdemucs_6s>`, `stem_format=flac`, `hybrid_bass_rescue=1|0`):
  * **Synchronous:** Returns `200 OK` with `Content-Type: application/zip` containing lossless `.flac`/`.wav` stems (`drums`, `bass`, `vocals`, `guitar`, `piano`, `other`, plus optional granular DeFormer stems), with optional `X-7BR-Device` and `X-7BR-Elapsed` headers.
  * **Optional Async (`202 Accepted`):** For serverless gateways with short HTTP timeouts, return `202` JSON `{ "status": "queued", "status_url": "/jobs/<id>", "retry_after": 2 }`. 7-Bit Rocker polls `GET status_url` until it either receives a `200 application/zip` response or JSON `{ "status": "completed", "download_url": "https://...", "device": "...", "elapsed_seconds": 19.5 }`. Auth headers are sent **only** to same-origin URLs (never leaked to presigned cross-origin storage URLs).

---

## Licensing & Privacy Summary

* **Zero Company Servers:** Second Chance Audio LLC operates zero cloud audio servers and collects zero telemetry. Your audio only travels to an endpoint *you* explicitly configure and control.
* **Ephemeral Audio:** `modal_stem_worker.py` processes uploaded audio strictly in ephemeral container `/tmp` storage and deletes all audio files immediately before returning the response.
* **Unbundled Third-Party Weights:** No neural checkpoints are distributed with 7-Bit Rocker. Community checkpoints (`BS-Roformer-SW.ckpt`, `htdemucs_6s.yaml`) and Meta DeFormer 12-stem checkpoints (`deformer_m.pt`, `deformer_paper_adv.pt`, `CC-BY-NC 4.0`) downloaded by a hobbyist's personal container are for **personal, non-commercial use only**. Commercial Edition licensees must point the remote stem connector at commercially licensed stem-separation models or APIs.
