FROM python:3.12-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY runtime/jx10/engine.cpp .
RUN g++ -std=c++17 -O2 -fopenmp -Wall -Wextra engine.cpp -o /jx10
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY --from=build /jx10 /opt/jx10
COPY runtime/jx10/api.py /opt/api.py
ENV PORT=10000 OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
EXPOSE 10000
CMD ["python","/opt/api.py"]
