# Linux build of period_search_BOINC linked against the REAL BOINC libraries
# (Debian package libboinc-app-dev), not the boinc_compat shim.
#
# Build context must contain period_search/ (the source tree).
# See docker/linux-boinc/run.sh for staging and running.
FROM gcc:13

RUN apt-get update && apt-get install -y --no-install-recommends \
        libboinc-app-dev time \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY period_search/ ./period_search/
WORKDIR /app/period_search

RUN make -f Makefile_linux_boinc clean && make -f Makefile_linux_boinc

# Show linkage, run a single-period correctness check, then benchmark.
CMD ["bash", "-c", \
     "echo '=== linkage ===' && (ldd period_search_BOINC || true) && \
      echo '=== correctness (1 period) ===' && \
      T=$(mktemp -d) && cp period_search_in $T/ && \
      sed -i '1s/.*/90 0.5 90 1 period_start period_step period_end fixed\\/free/' $T/period_search_in && \
      (cd $T && /app/period_search/period_search_BOINC) && \
      echo \"output: $(cat $T/period_search_out)\" && rm -rf $T && \
      echo '=== benchmark ===' && ./benchmark.sh -r 3"]
