FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
	&& rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt \
	&& pip install --no-cache-dir torch==2.11.0 torchvision==0.26.0 \
		--index-url https://download.pytorch.org/whl/cpu

ENV PYTHONPATH="/app"

COPY config.json ./
COPY .streamlit ./.streamlit
COPY data/demo_samples ./data/demo_samples
COPY reports/figures ./reports/figures
COPY src ./src
COPY streamlit_app ./streamlit_app
