# Linux benchmark image for period_search_BOINC.
#
# Build context must contain two source trees:
#   optimized/  - the optimized period_search (current working tree)
#   baseline/   - the original period_search (git main) + boinc_compat shim
#
# See docker/linux/run.sh for staging and running.
FROM gcc:13

# /usr/bin/time is used by benchmark.sh for timing.
RUN apt-get update && apt-get install -y --no-install-recommends time \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /bench
COPY optimized/ ./optimized/
COPY baseline/ ./baseline/

RUN make -C optimized -f Makefile_linux && make -C baseline -f Makefile_linux

CMD ["bash", "-c", \
     "echo '===== OPTIMIZED (Linux) =====' && (cd optimized && ./benchmark.sh -r 3) && \
      echo && echo '===== BASELINE (Linux) =====' && (cd baseline && ./benchmark.sh -r 3)"]
