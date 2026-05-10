# wesolve-chatterbox-runpod

Voice cloning destekli RunPod serverless handler — Resemble AI Chatterbox TTS.

## API

POST `/runsync`:
```json
{
  "input": {
    "text": "Merhaba dünya",
    "voice_url": "https://.../host_a.wav",
    "exaggeration": 0.5,
    "cfg_weight": 0.5
  }
}
```

Response:
```json
{
  "output": {
    "audio_base64": "<base64-encoded WAV>",
    "mime": "audio/wav"
  }
}
```

## Deploy (RunPod GitHub integration)

1. Bu repo'yu GitHub'a public push et
2. RunPod console → Serverless → New Endpoint
3. **GitHub Repo** seç → bu repo URL'i ver
4. Branch: `main`, Dockerfile path: `Dockerfile`
5. GPU: 24GB (RTX A5000 veya benzeri)
6. Deploy → 15-25 dk Docker build

## Notlar

- Cold start ~30-60 sn (model yüklenmesi)
- Warm execution: 5-15 sn (sampling 1000 step)
- `voice_url` opsiyonel — yoksa default Chatterbox voice
- WAV output (24kHz mono)
