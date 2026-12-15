FROM debian:bookworm-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ libssl-dev libsqlite3-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
RUN ./build.sh
FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends python3 libssl3 libsqlite3-0 ca-certificates && rm -rf /var/lib/apt/lists/* && useradd -u 10001 -m vm
WORKDIR /app
COPY --from=build /src/production /src/shard /src/gateway.py /src/dispatch.py /src/shard_worker.py ./
USER 10001:10001
ENTRYPOINT ["python3","/app/gateway.py"]
CMD ["/config/tenants.json","8765"]
