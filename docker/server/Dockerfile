# Build period_search_BOINC for the asteroids@home compute server.
# Targets Ubuntu 26.04 + BOINC 8.2.9 (libboinc.so.8) to match the server.
# Links against the real BOINC shared libraries (libboinc-app-dev).
FROM ubuntu:26.04

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential libboinc-app-dev time file \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY period_search/ ./period_search/
WORKDIR /app/period_search

# Link BOINC statically (real .a on Ubuntu) and statically link the C++ runtime,
# so the binary depends only on libc/libm/libpthread like the production app.
RUN make -f Makefile_linux_boinc clean && \
    make -f Makefile_linux_boinc \
      BOINC_LINK="/usr/lib/x86_64-linux-gnu/libboinc_api.a /usr/lib/x86_64-linux-gnu/libboinc.a" \
      LDFLAGS="-static-libstdc++ -static-libgcc -pthread -lm -ldl"

# Correctness check (single period) + show linkage.
CMD ["bash", "-c", \
     "echo '=== linkage ===' && ldd period_search_BOINC && \
      echo '=== correctness (1 period) ===' && \
      T=$(mktemp -d) && cp period_search_in $T/ && \
      sed -i '1s/.*/90 0.5 90 1 period_start period_step period_end fixed\\/free/' $T/period_search_in && \
      (cd $T && /app/period_search/period_search_BOINC >/dev/null 2>&1) && \
      echo \"output: $(cat $T/period_search_out)\" && rm -rf $T"]
