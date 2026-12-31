# g++ and the shipped libstdc++ come from the same Debian release.
FROM python:3.12-slim-bookworm AS base
RUN apt-get update && apt-get install -y --no-install-recommends \
    libstdc++6 zlib1g libssl3 ca-certificates && rm -rf /var/lib/apt/lists/*

FROM base AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ libssl-dev zlib1g-dev && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY runtime/jxcloud/main.cpp runtime/jxcloud/bridge.cpp runtime/jxcloud/codec.hpp ./
RUN g++ -std=c++17 -O2 -Wall -Wextra -Werror main.cpp -o jxcloud && ./jxcloud --selftest \
    && g++ -std=c++17 -O2 -Wall -Wextra -Werror -fPIC -shared main.cpp bridge.cpp \
       -o native.so -lz -lcrypto -Wl,-z,defs,-z,relro,-z,now
COPY runtime/jxcloud/generate.py runtime/jxcloud/oracle.py runtime/jxcloud/integrated.cpp ./
RUN python generate.py \
    && g++ -std=c++17 -O2 -Wall -Wextra -Werror integrated.cpp -o integrated -lz -lcrypto \
    && python oracle.py

FROM base
RUN pip install --no-cache-dir --disable-pip-version-check \
    uvicorn==0.52.1 h11==0.16.0 click==8.4.2
WORKDIR /opt
COPY --from=build /src/jxcloud /src/native.so /src/integrated ./
COPY runtime/jxcloud/server.py runtime/jxcloud/probe.py ./
ENV PORT=10000 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
USER 65534:65534
# Check the final loader, the native extension and fixed VM before publishing.
RUN ./jxcloud --selftest && python -c "import server, uvicorn; print('API import PASS')"
EXPOSE 10000
CMD ["python","/opt/server.py"]
