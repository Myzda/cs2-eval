# The website, for running it on a server. One match needs up to about 3 GB of memory.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src src
RUN pip install --no-cache-dir . && useradd -m web
USER web
EXPOSE 8000
CMD ["cs2eval", "serve", "--host", "0.0.0.0", "--port", "8000", "--no-browser"]
