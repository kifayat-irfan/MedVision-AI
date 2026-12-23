# MedVision AI — Pro (browser inference)

Professional rebuild of MedVision AI: four trained CNNs (brain MRI, skin,
breast ultrasound, chest X-ray) exported to int8 ONNX and running entirely
in the browser via ONNX Runtime Web. No server, no uploads, no sleep screen.

Educational demo — not a medical device, not a diagnosis.
Original project: https://github.com/kifayat-irfan/MedVision-AI

## Run with Docker

```bash
docker compose up --build
```

Then open http://localhost:8081 — the four int8 ONNX models run in your browser; no server-side inference, no uploads.
The public live demo is hosted separately (see portfolio); this image is the
same static site packaged for any Docker host.
