FROM gcc:13 AS build
WORKDIR /src
COPY runtime/jxcloud/main.cpp .
RUN g++ -std=c++17 -O2 -Wall -Wextra main.cpp -o /jxcloud && /jxcloud --selftest
FROM debian:bookworm-slim
COPY --from=build /jxcloud /opt/jxcloud
ENV PORT=10000
EXPOSE 10000
CMD ["/opt/jxcloud"]
