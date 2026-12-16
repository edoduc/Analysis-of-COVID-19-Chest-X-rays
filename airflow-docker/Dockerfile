# Airflow image + a separate Python 3.12 venv for the project's own code.
# Airflow 3.4.1 runs on Python 3.13; the project pins Python 3.12 and its own
# library versions, so tasks call /opt/project-venv/bin/python instead of
# sharing Airflow's interpreter (no dependency conflicts between the two).
FROM apache/airflow:3.4.1

USER root
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/project-venv /opt/uv-python && chown airflow:root /opt/project-venv /opt/uv-python
USER airflow

ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python \
    UV_LINK_MODE=copy

COPY --from=project --chown=airflow:root requirements-api.txt /tmp/requirements-api.txt
RUN uv venv --python 3.12 /opt/project-venv \
    && VIRTUAL_ENV=/opt/project-venv uv pip install --no-cache \
        -r /tmp/requirements-api.txt \
        "matplotlib==3.10.9" \
        "dvc[s3]>=3.67.1" \
    && VIRTUAL_ENV=/opt/project-venv uv pip install --no-cache \
        torch==2.11.0 torchvision==0.26.0 \
        --index-url https://download.pytorch.org/whl/cpu
