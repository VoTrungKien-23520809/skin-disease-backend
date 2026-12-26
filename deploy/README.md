# Hosting the API

The image runs both models on CPU. Measured on a laptop limited to two threads: about 1.5 s per clinical image, 2.9 s per dermoscopic image with Grad-CAM, and 2.2 GB of RAM. A shared cloud vCPU can be slower. Choose at least 2 vCPU and 4 GB of RAM.

Set these on the host. Store the last two as secrets.

| Variable | Value |
| --- | --- |
| `SKIN_MODEL_REPO` | Private Hugging Face model repository with the contents of `checkpoints/` |
| `HF_TOKEN` | Read-only token limited to that repository |
| `SKIN_API_KEY` | Random access key, at least 24 characters |

Create a key in PowerShell:

```powershell
-join ((1..40) | ForEach-Object { '{0:x}' -f (Get-Random -Maximum 16) })
```

The app sends the key in the `X-API-Key` header. In the debug build, long-press the `Derma` title and enter the HTTPS address and the key. A key stored in an app can be extracted, so it only keeps strangers from using the server casually. Replace it after the demonstration.

The image refuses to start without `SKIN_API_KEY`. Only `/` and `/health` answer without the key, and the key is checked before an upload is read.

## Hugging Face Space

Create a Docker Space and push this repository without `checkpoints/`. The Space needs this block at the top of its own `README.md`:

```yaml
---
title: Derma API
sdk: docker
app_port: 7860
---
```

## Any other host

```bash
docker build -t derma-api .
docker run -p 7860:7860 -e SKIN_API_KEY -e SKIN_MODEL_REPO -e HF_TOKEN derma-api
```

Put an HTTPS proxy in front. The release build of the app does not allow plain HTTP.
