# Hosting the API

The image runs both models on CPU. Measured on a laptop limited to two threads: about 1.5 s per clinical image, 2.9 s per dermoscopic image with Grad-CAM, and 2.2 GB of RAM. A shared cloud vCPU can be slower. Choose at least 2 vCPU and 4 GB of RAM.

`SKIN_API_KEY` is required: a random access key of at least 24 ASCII characters, stored as a secret on the host. Create one in PowerShell:

```powershell
-join ((1..40) | ForEach-Object { '{0:x}' -f (Get-Random -Maximum 16) })
```

The app sends the key in the `X-API-Key` header. In the debug build, long-press the `Derma` title and enter the HTTPS address and the key. A key stored in an app can be extracted, so it only keeps strangers from using the server casually. Replace it after the demonstration.

The image refuses to start without `SKIN_API_KEY`. Only `/` and `/health` answer without the key, and the key is checked before an upload is read.

The weights are not in this repository. Either add them to a private image, as below, or set `SKIN_MODEL_REPO` (a private Hugging Face model repository with the contents of `checkpoints/`) and `HF_TOKEN` (read-only, limited to that repository) to download them at startup.

## Azure Container Apps

This is the deployment used for the demonstration. Check first that the active subscription belongs to you: `az account show` also lists subscriptions other people shared with you.

1. Create a resource group and a Basic container registry. Leave the admin user and anonymous pull off.
2. Build this repository as `derma-api:0.6.0`, then a second private image that adds the weights:

   ```dockerfile
   FROM <registry>.azurecr.io/derma-api:0.6.0
   COPY --chown=app checkpoints checkpoints
   RUN python scripts/verify_models.py
   ```

   `az acr build` is refused on some student subscriptions. Build with Docker and push instead.
3. Create a Container Apps environment in `WorkloadProfiles` mode. `Express` mode cannot pull from the registry with a system-assigned identity.
4. Create the app from the second image:

   ```bash
   az containerapp create -g <group> -n derma --environment <environment> \
     --image <registry>.azurecr.io/derma-api:0.6.0-models \
     --registry-server <registry>.azurecr.io --registry-identity system \
     --cpu 2 --memory 4Gi --min-replicas 0 --max-replicas 1 \
     --ingress external --target-port 7860 \
     --secrets api-key=<key> --env-vars SKIN_API_KEY=secretref:api-key
   ```

Azure supplies the HTTPS address. `--max-replicas 1` caps the cost and `--min-replicas 0` stops the container when nobody uses it, so the first request after a pause waits for the models to load. Open `/health` a few minutes before a demonstration. The registry has a small fixed daily cost.

## Any other host

```bash
docker build -t derma-api .
docker run -p 7860:7860 -e SKIN_API_KEY -e SKIN_MODEL_REPO -e HF_TOKEN derma-api
```

Put an HTTPS proxy in front. The release build of the app does not allow plain HTTP.
