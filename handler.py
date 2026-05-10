"""
RunPod Serverless Handler — Chatterbox TTS with Voice Cloning

API Contract:
  POST /runsync
  body: {
    "input": {
      "text": "...",                        // required
      "voice_url": "https://.../host_a.wav", // optional — reference voice
      "exaggeration": 0.5,                  // optional, default 0.5
      "cfg_weight": 0.5                     // optional, default 0.5
    }
  }

  response: {
    "output": {
      "audio_base64": "<base64 wav>",
      "mime": "audio/wav"
    }
  }

Voice cloning: voice_url URL'sinden referans ses indirilir, Chatterbox
modelinin audio_prompt_path parametresine geçilir. URL desteklenmezse
default voice kullanılır.
"""
import os
import io
import base64
import tempfile
import traceback

import requests
import runpod
import torch
import torchaudio
from chatterbox.tts import ChatterboxTTS


# Cold start'ta modeli yükle — handler her invocation'da reload yapmasın.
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

        # Tensor → WAV bytes → base64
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
