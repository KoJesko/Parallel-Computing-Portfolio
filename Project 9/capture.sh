#!/usr/bin/env bash
# ---------------------------------------------------------------------------
#  capture.sh - render the result logs as terminal-style PNG screen captures,
#  so the submission carries images of the runs (as in Projects 5-8).
#  Lines beginning "### command:" are redrawn as a shell prompt.
# ---------------------------------------------------------------------------
set -u
cd "$(dirname "$0")" || exit 1
command -v magick >/dev/null 2>&1 || { echo "capture.sh: ImageMagick not found" >&2; exit 1; }

FONT="${FONT:-DejaVu-Sans-Mono}"
BG="#11131a"; FG="#d6dae4"; PT="${PT:-15}"
OUT=results/captures
mkdir -p "$OUT"

render() {                       # render <outfile> <title> <infile...>
  local out=$OUT/$1 title=$2 tmp; shift 2
  tmp=$(mktemp)
  { printf '  %s\n\n' "$title"
    for in in "$@"; do
      [ -f "$in" ] || { echo "  (skipped, no $in)" >&2; continue; }
      sed -e 's/^### command: /  $ /' -e 's/^### /  # /' "$in"; printf '\n'
    done
  } | expand > "$tmp"
  magick -background "$BG" -fill "$FG" -font "$FONT" -pointsize "$PT" \
         -interline-spacing 2 label:@"$tmp" \
         -bordercolor "$BG" -border 18 \
         -bordercolor "#2a2f3d" -border 1 -colors 32 "PNG8:$out"
  rm -f "$tmp"
  printf '  %-40s %s\n' "$(basename "$out")" "$(magick identify -format '%wx%h' "$out")"
}

echo "Rendering screen captures into $OUT/ ..."
R=results; T=textbook/results; E=textbook/exercises/results; C=textbook/cstar_exercises/results
render capture-00-lab0.png  "Lab 0 - Meet your GPU (RTX 5070 Ti)"                 $R/lab00.txt
render capture-01-lab1.png  "Lab 1 - vector addition: default, block sizes, sizes" $R/lab01.txt $R/lab01_bs32.txt $R/lab01_bs1024.txt $R/lab01_n16.txt $R/lab01_n20.txt
render capture-02-lab2.png  "Lab 2 - matrix multiplication, N = 1024 / 2048 / 4096" $R/lab02_1024.txt $R/lab02_2048.txt $R/lab02_4096.txt
render capture-03-lab3.png  "Lab 3 - strided copies and transpose"                $R/lab03.txt $R/lab03_24_8192.txt
render capture-04-lab4.png  "Lab 4 - parallel reduction, 2^24 and 2^26"           $R/lab04.txt $R/lab04_26.txt
render capture-05-lab5.png  "Lab 5 - histogram (with the Q5 extension kernels)"   $R/lab05.txt
render capture-06-lab6.png  "Lab 6 - Jacobi relaxation (with the Q6 red-black extension)" $R/lab06.txt $R/lab06_2048.txt
render capture-07-lab7.png  "Lab 7 - pinned memory and streams, work = 40 / 5 / 200" $R/lab07.txt $R/lab07_w5.txt $R/lab07_w200.txt
render capture-08-lab8.png  "Lab 8 - dense layer: fusion and Tensor Cores"         $R/lab08.txt $R/lab08_m256.txt $R/lab08_m8192.txt
render capture-09-lab9.png  "Lab 9 - PyTorch: custom fused kernels and where ML speed comes from" $R/lab09a.txt $R/lab09b.txt
render capture-10-ncu.png   "Profilers - ptxas registers and ncu bank conflicts"   $R/lab02_ptxas.txt $R/lab03_ncu.txt
render capture-11-textbook-a.png "Textbook programs on CUDA (1/2)" $T/tb01_rank_sort.txt $T/tb02_bitonic_sort.txt $T/tb03_integration.txt
render capture-12-textbook-b.png "Textbook programs on CUDA (2/2)" $T/tb04_nbody.txt $T/tb05_monte_carlo.txt $T/tb06_spatial_filter.txt
render capture-13-textbook-csizes.png "Labs 2, 5, 6 at the C* problem sizes" $T/lab02_matmul_16.txt $T/lab02_matmul_30.txt $T/lab05_histogram_12.txt $T/lab06_jacobi_32.txt
render capture-14-exercises-a.png "Textbook Exercises 1, 2, 4 (CUDA)" $E/ex1_rank_sort_grouped.txt $E/ex2_bitonic_sizes.txt $E/ex4_nbody_cpu_fairness.txt
render capture-15-exercises-b.png "Textbook Exercises 6, 7, 8 (CUDA)" $E/ex6_monte_carlo_seed_rank.txt $E/ex7_filter_pipeline.txt $E/ex8_sieve.txt
render capture-16-cstar.png "C* simulator: textbook programs, Exercises 3 and 5" $C/cstar_programs.txt $C/ex3_integration.txt $C/ex5_nbody_ring.txt
echo "done."
