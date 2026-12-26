# CPU image for hosting the API. Local GPU use does not need Docker, see README.md.
FROM python:3.12-slim

RUN useradd --create-home --uid 1000 app
WORKDIR /home/app/derma

COPY deploy/requirements-cpu.txt deploy/requirements-cpu.txt
RUN pip install --no-cache-dir -r deploy/requirements-cpu.txt

COPY --chown=app src src
COPY --chown=app scripts scripts
COPY --chown=app model_manifest.json ./
RUN chown app /home/app/derma
USER app

ENV SKIN_DEVICE=cpu SKIN_REQUIRE_API_KEY=1 PYTHONUNBUFFERED=1
EXPOSE 7860

# The hash check stops the server if a downloaded checkpoint is incomplete or different.
CMD ["sh", "-c", "python scripts/fetch_models.py && python scripts/verify_models.py && exec uvicorn skin_disease.api.main:app --app-dir src --host 0.0.0.0 --port ${PORT:-7860}"]
