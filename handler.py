"""
RunPod Serverless Handler — Chatterbox TTS with Voice Cloning + Network Volume

Cold start optimizasyonu: Network Volume mount edilmişse model dosyaları
ilk download sonrası volume'da kalır, sonraki worker'lar HF'ten indirmek
yerine volume'dan instant okur (~60s cold → ~10-15s).

API Contract:
  POST /run (async) veya /runsync
  body: { "input": { "text": "...", "voice_url": "...", ... } }
  response: { "output": { "audio_base64": "...", "mime": "audio/wav" } }
"""
import os
import io
import base64
import tempfile
import traceback

# Network Volume mount kontrolü — varsa HF cache'ini volume'a yönlendir.
# Cold start'ı dramatik ölçüde kısaltır (model her seferinde HF'ten indirilmez).
VOLUME_PATH = "/runpod-volume"
if os.path.isdir(VOLUME_PATH):
    HF_CACHE_DIR = os.path.join(VOLUME_PATH, "huggingface")
    os.makedirs(HF_CACHE_DIR, exist_ok=True)
    os.environ["HF_HOME"] = HF_CACHE_DIR
    os.environ["TRANSFORMERS_CACHE"] = HF_CACHE_DIR
    os.environ["HF_HUB_CACHE"] = HF_CACHE_DIR
    print(f"[handler] Volume detected, HF cache → {HF_CACHE_DIR}")
else:
    print("[handler] No volume mounted, using ephemeral cache (slow cold start)")

import requests
import runpod
import torch
import torchaudio
from chatterbox.tts import ChatterboxTTS


print("[handler] Loading Chatterbox model...")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL = ChatterboxTTS.from_pretrained(device=DEVICE)
print(f"[handler] Model loaded on {DEVICE}, sample rate {MODEL.sr}")


def download_voice(url: str) -> str:
    """Reference voice URL'sini geçici dosyaya indir. Path döner."""
    resp = requests.get(url, timeout=30)
    resp.raise_for_status()
    suffix = ".mp3" if url.lower().split("?")[0].endswith(".mp3") else ".wav"
    fd, path = tempfile.mkstemp(suffix=suffix)
    with os.fdopen(fd, "wb") as f:
        f.write(resp.content)
    return path


def handler(event):
    inp = event.get("input", {}) or {}
    text = (inp.get("text") or inp.get("prompt") or "").strip()
    voice_url = inp.get("voice_url") or inp.get("audio_prompt_url")
    exaggeration = float(inp.get("exaggeration", 0.5))
    cfg_weight = float(inp.get("cfg_weight", 0.5))

    if not text:
        return {"error": "text is required"}

    voice_path = None
    try:
        if voice_url:
            voice_path = download_voice(voice_url)
            print(f"[handler] Cloning from voice_url: {voice_url}")
            wav = MODEL.generate(
                text,
                audio_prompt_path=voice_path,
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
            )
        else:
            print("[handler] No voice_url, using default voice")
            wav = MODEL.generate(
                text,
                exaggeration=exaggeration,
                cfg_weight=cfg_weight,
            )

        buf = io.BytesIO()
        torchaudio.save(buf, wav, MODEL.sr, format="wav")
        audio_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        print(f"[handler] Generated {len(audio_b64)} chars base64 wav audio")
        return {"audio_base64": audio_b64, "mime": "audio/wav"}

    except Exception as e:
        print(f"[handler] ERROR: {e}\n{traceback.format_exc()}")
        return {"error": str(e)}

    finally:
        if voice_path and os.path.exists(voice_path):
            try:
                os.remove(voice_path)
            except Exception:
                pass


runpod.serverless.start({"handler": handler})
