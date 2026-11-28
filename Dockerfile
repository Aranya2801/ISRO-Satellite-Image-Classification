# CPU-only image for running the tests / inference.
#   docker build -t satclass .
#   docker run --rm satclass                        # runs the test suite
#   docker run --rm -v $PWD/runs:/app/runs -v $PWD/imgs:/imgs satclass \
#       python -m satclass.predict --ckpt runs/main_resnet-se_d4plus/best.pt /imgs/tile.jpg
FROM python:3.11-slim

WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt requirements-dev.txt pyproject.toml ./
RUN pip install --no-cache-dir -r requirements-dev.txt

COPY satclass/ satclass/
COPY configs/ configs/
COPY scripts/ scripts/
COPY tests/ tests/

CMD ["pytest", "-q"]
