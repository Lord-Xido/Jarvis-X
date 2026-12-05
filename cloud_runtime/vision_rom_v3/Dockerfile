FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends g++ make pkg-config libpoppler-cpp-dev libpoppler-dev libssl-dev zlib1g-dev ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN make && useradd --uid 10001 --create-home jx && mkdir /data && chown jx:jx /data
USER jx
ENV JX_STORE=/data PYTHONDONTWRITEBYTECODE=1
EXPOSE 8000
CMD ["uvicorn","app:app","--host","0.0.0.0","--port","8000","--limit-concurrency","12"]
