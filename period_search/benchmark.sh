#!/usr/bin/env bash
#
# Benchmark script for period_search_BOINC (macOS standalone build).
#
# Runs the solver on a controlled period range and reports wall-clock and
# CPU timings. The workload is controlled by the period range: the number of
# periods scanned is roughly
#     (1/start - 1/end) / (0.5 / (jd_max - jd_min) / 24 * step) + 1
# so a narrow range (start == end) scans a single period.
#
# Examples:
#   ./benchmark.sh                       # 1 run, 1 period (~10s)
#   ./benchmark.sh -r 3                  # 3 runs, 1 period each
#   ./benchmark.sh -s 90 -e 90.1 -r 2    # 2 runs, ~6 periods each
#   ./benchmark.sh --build -r 3          # rebuild first, then benchmark
#   ./benchmark.sh -o results.csv        # also write CSV results
#
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

BINARY="$SCRIPT_DIR/period_search_BOINC"
INPUT="$SCRIPT_DIR/period_search_in"
RUNS=1
WARMUP=0
START=90
END=90
STEP=0.5
FREE=1
OUTPUT=""
BUILD=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Options:
  -b, --binary PATH   Path to period_search_BOINC (default: $BINARY)
  -i, --input PATH    Path to input file (default: $INPUT)
  -r, --runs N        Number of timed runs (default: $RUNS)
  -w, --warmup N      Number of warmup runs, not timed (default: $WARMUP)
  -s, --start P       Period start in hours (default: $START)
  -e, --end P         Period end in hours (default: $END)
  -p, --step C        Period step coefficient (default: $STEP)
  -f, --free N        Fixed/free flag, 0 or 1 (default: $FREE)
  -o, --output FILE   Write per-run results to a CSV file
      --build         Build with 'make -f Makefile_macos' before running
  -h, --help          Show this help

Note: start == end scans a single period (~10s on a typical machine).
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        -b|--binary) BINARY="$2"; shift 2 ;;
        -i|--input)  INPUT="$2"; shift 2 ;;
        -r|--runs)   RUNS="$2"; shift 2 ;;
        -w|--warmup) WARMUP="$2"; shift 2 ;;
        -s|--start)  START="$2"; shift 2 ;;
        -e|--end)    END="$2"; shift 2 ;;
        -p|--step)   STEP="$2"; shift 2 ;;
        -f|--free)   FREE="$2"; shift 2 ;;
        -o|--output) OUTPUT="$2"; shift 2 ;;
        --build)     BUILD=1; shift ;;
        -h|--help)   usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

if [ "$BUILD" -eq 1 ]; then
    echo "Building period_search_BOINC..."
    ( cd "$SCRIPT_DIR" && make -f Makefile_macos ) || { echo "Build failed." >&2; exit 1; }
fi

if [ ! -x "$BINARY" ]; then
    echo "Error: binary not found or not executable: $BINARY" >&2
    echo "Build it first with: (cd \"$SCRIPT_DIR\" && make -f Makefile_macos)" >&2
    exit 1
fi

if [ ! -f "$INPUT" ]; then
    echo "Error: input file not found: $INPUT" >&2
    exit 1
fi

if ! command -v /usr/bin/time >/dev/null 2>&1; then
    echo "Error: /usr/bin/time is required for timing." >&2
    exit 1
fi

WORKDIR="$(mktemp -d "${TMPDIR:-/tmp}/ps_bench.XXXXXX")"
cleanup() { rm -rf "$WORKDIR"; }
trap cleanup EXIT

# Prepare a benchmark input with the requested period range.
awk -v s="$START" -v st="$STEP" -v e="$END" -v f="$FREE" \
    'NR==1 { $1=s; $2=st; $3=e; $4=f } { print }' \
    "$INPUT" > "$WORKDIR/period_search_in"

echo "Benchmark configuration"
echo "  binary : $BINARY"
echo "  input  : $INPUT"
echo "  period : start=$START  end=$END  step=$STEP  free=$FREE"
echo "  runs   : $RUNS (warmup: $WARMUP)"
echo

run_once() {
    # Runs the binary in WORKDIR; writes timing to $WORKDIR/time.txt.
    # Returns the binary's exit code.
    ( cd "$WORKDIR" && /usr/bin/time -p -o "$WORKDIR/time.txt" \
        "$BINARY" >/dev/null 2>"$WORKDIR/stderr.txt" )
}

# Warmup runs (not timed).
i=1
while [ "$i" -le "$WARMUP" ]; do
    echo "Warmup $i/$WARMUP..."
    run_once || { echo "Warmup run failed (exit $?)." >&2; cat "$WORKDIR/stderr.txt" >&2; exit 1; }
    i=$((i + 1))
done

REAL_FILE="$WORKDIR/real.txt"
USER_FILE="$WORKDIR/user.txt"
SYS_FILE="$WORKDIR/sys.txt"
: > "$REAL_FILE"
: > "$USER_FILE"
: > "$SYS_FILE"

if [ -n "$OUTPUT" ]; then
    echo "run,real_s,user_s,sys_s" > "$OUTPUT"
fi

echo "Timed runs"
printf "  %-4s %10s %10s %10s\n" "run" "real(s)" "user(s)" "sys(s)"
printf "  %-4s %10s %10s %10s\n" "----" "--------" "--------" "--------"

i=1
while [ "$i" -le "$RUNS" ]; do
    if ! run_once; then
        rc=$?
        echo "Run $i failed (exit $rc)." >&2
        cat "$WORKDIR/stderr.txt" >&2
        exit 1
    fi
    real=$(awk '$1=="real"{print $2}' "$WORKDIR/time.txt")
    user=$(awk '$1=="user"{print $2}' "$WORKDIR/time.txt")
    sys=$(awk '$1=="sys"{print $2}' "$WORKDIR/time.txt")
    printf "  %-4s %10s %10s %10s\n" "$i" "$real" "$user" "$sys"
    echo "$real" >> "$REAL_FILE"
    echo "$user" >> "$USER_FILE"
    echo "$sys" >> "$SYS_FILE"
    if [ -n "$OUTPUT" ]; then
        echo "$i,$real,$user,$sys" >> "$OUTPUT"
    fi
    i=$((i + 1))
done

echo
echo "Summary (real seconds)"
awk '
    { a[NR]=$1; sum+=$1; if (NR==1 || $1<min) min=$1; if (NR==1 || $1>max) max=$1 }
    END {
        n=NR;
        mean=sum/n;
        for (i=1;i<=n;i++) { d=a[i]-mean; ss+=d*d }
        var = (n>1) ? ss/(n-1) : 0;
        # median
        for (i=1;i<=n;i++) b[i]=a[i];
        for (i=1;i<=n;i++) for (j=i+1;j<=n;j++) if (b[j]<b[i]) { t=b[i]; b[i]=b[j]; b[j]=t }
        med = (n%2==1) ? b[(n+1)/2] : (b[n/2]+b[n/2+1])/2;
        printf "  runs   : %d\n", n;
        printf "  min    : %.3f\n", min;
        printf "  median : %.3f\n", med;
        printf "  mean   : %.3f\n", mean;
        printf "  max    : %.3f\n", max;
        printf "  stddev : %.3f\n", sqrt(var);
    }
' "$REAL_FILE"

if [ -n "$OUTPUT" ]; then
    echo
    echo "CSV written to: $OUTPUT"
fi
