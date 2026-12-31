# Keep g++ and the C++ runtime on the same distribution release.
FROM debian:bookworm-slim AS base
RUN apt-get update && apt-get install -y --no-install-recommends libstdc++6 \
    && rm -rf /var/lib/apt/lists/*

FROM base AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY runtime/jxcloud/main.cpp .
RUN g++ -std=c++17 -O2 -Wall -Wextra main.cpp -o /jxcloud && /jxcloud --selftest

FROM base
COPY --from=build /jxcloud /opt/jxcloud
USER 65534:65534
# Verify the actual shipped loader and libraries before Render accepts the image.
RUN /opt/jxcloud --selftest
ENV PORT=10000
EXPOSE 10000
CMD ["/opt/jxcloud"]
