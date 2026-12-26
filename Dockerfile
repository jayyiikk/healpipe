FROM apache/airflow:3.0.0-python3.12

USER root
WORKDIR /opt/healpipe
COPY pyproject.toml README.md ./
COPY src ./src

USER airflow
RUN pip install --no-cache-dir -e /opt/healpipe
