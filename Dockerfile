FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0

RUN pip install uv

WORKDIR /app

COPY pyproject.toml uv.lock ./

RUN uv sync --frozen --no-default-groups --no-install-project --no-install-package torch --no-install-package torchvision

RUN uv pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cpu

ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONPATH="/app"

COPY config.json ./
COPY .streamlit ./.streamlit
COPY data/demo_samples ./data/demo_samples
COPY reports/figures ./reports/figures
COPY src ./src
COPY streamlit_app ./streamlit_app
