#!/usr/bin/env bash
# run_cstar_exercises.sh - the textbook's C* programs and Exercises 3 and 5 on Lester's C* simulator.
#   Exercise 3: NumericalIntegration.c with numproc = 40..1000 (numpoints = 30), processors
#               busy at once (UTILIZATION), then forall ... grouping G to fix the granularity.
#   Exercise 5: NBodyRing.c on RING(p) for every p dividing n = 100 (partsize = 100/p), and a
#               least-squares fit of the textbook's model T(p) = S n^2/p + V n + F p.
# Needs cstar.exe (+ Wine): put it in the repository's parallel/ folder or set CSTAR=/path/to/cstar.exe.
# The course headers (math.h, stdlib.h) come from the repository's parallel/ folder.
set -u
cd "$(dirname "$0")"
PARALLEL=$(cd ../../../parallel 2>/dev/null && pwd)
if [ -z "${CSTAR:-}" ]; then
  for cand in "$PARALLEL/cstar.exe" "$HOME/Downloads/parallel/parallel/cstar.exe"; do
    [ -f "$cand" ] && CSTAR=$cand && break
  done
fi
export CSTAR=${CSTAR:-}
[ -f "$CSTAR" ] || { echo "cstar.exe not found: put it in parallel/ or set CSTAR=/path/to/cstar.exe" >&2; exit 1; }
SRC=../cstar
mkdir -p work results
cp "$PARALLEL"/{math.h,stdlib.h} work/ 2>/dev/null || cp "$(dirname "$CSTAR")"/{math.h,stdlib.h} work/

summary() {  # summary <run output>: parallel time, sequential time, speedup, processors used
  awk '/SECTION parallel time/ {for(i=1;i<=NF;i++){if($i=="time"&&$(i-1)=="parallel")pt=$(i+2); if($i=="time"&&$(i-1)=="sequential")st=$(i+2); if($i=="speedup")sp=$(i+2)}}
       /NUMBER OF PROCESSORS USED/ {pu=$NF}
       /integral =/ {for(i=1;i<=NF;i++) if($i=="integral") ig=$(i+2)}
       /sum of x forces/ {for(i=1;i<=NF;i++) if($i=="~0)") fx=$(i+2)}
       END {printf "%.0f %.0f %.2f %s %s\n", pt, st, sp, pu, (ig!="" ? sprintf("%.8f", ig) : sprintf("%.2e", fx))}' "$1"
}

# ---------------- the seven C* reference programs (tutorial sections 4-12) ----------------
out0=results/cstar_programs.txt
{
echo "The textbook's C* programs (../cstar/*.c) on the C* simulator. Times in simulator units (~1 ns)."
printf "%-24s %12s %14s %9s %11s %s\n" "program" "par. time" "seq. time" "speedup" "processors" "  result line"
} > $out0
for prog in RankSort MatrixMultiply Histogram NumericalIntegration Jacobi NBody NBodyRing; do
  cp "$SRC/$prog.c" work/$prog.c
  ./runcstar.sh work/$prog.c > work/$prog.out 2>&1
  read pt st sp pu x < <(summary work/$prog.out)
  res=$(grep -v -E "SECTION|^$|Compiled|LISTFILE|EXECUTION TIME|SPEEDUP|PROCESSORS" work/$prog.out | head -1 | tr -d '*' | cut -c1-70)
  printf "%-24s %12s %14s %9s %11s   %s\n" "$prog.c" "$pt" "$st" "$sp" "$pu" "$res" >> $out0
done
cat $out0

# ---------------- Exercise 3 ----------------
out3=results/ex3_integration.txt
{
echo "Exercise 3: NumericalIntegration.c on the C* simulator, numpoints = 30"
echo "Times in simulator units (~1 ns). 'busy' = mean utilization of processors 0..P-1 over the run."
printf "%-24s %8s %10s %12s %9s %11s %8s %12s\n" "version" "numproc" "points" "par. time" "speedup" "processors" "busy%" "integral"
} > $out3
run3() {  # run3 <label> <numproc> <grouping or 0>
  local label=$1 np=$2 g=$3
  local f=work/ni_${np}_g$g.c
  sed -e "s/#define numproc 40/#define numproc $np/" "$SRC/NumericalIntegration.c" > $f
  if [ "$g" != 0 ]; then sed -i "s/forall i = 0 to numproc - 1 do/forall i = 0 to numproc - 1 grouping $g do/" $f; fi
  ./runcstar.sh $f "UTILIZATION 0:$(( np < 1023 ? np : 1023 ))" > work/ni_${np}_g$g.out 2>&1
  read pt st sp pu ig < <(summary work/ni_${np}_g$g.out)
  busy=$(awk -v P="$pu" '/PERCENT UTILIZATION/{f=1;next} f&&$1~/^[0-9]+$/&&$1<P{s+=$2;n++} END{if(n) printf "%d", s/n}' work/ni_${np}_g$g.out)
  printf "%-24s %8d %10d %12s %9s %11s %8s %12s\n" "$label" $np $((np*30)) "$pt" "$sp" "$pu" "$busy" "$ig" >> $out3
}
for np in 40 100 200 400 1000; do run3 "forall (Fig. 5.8)" $np 0; done
for g in 2 5 10 20 50; do run3 "forall ... grouping $g" 1000 $g; done
cat $out3

# ---------------- Exercise 5 ----------------
out5=results/ex5_nbody_ring.txt
{
echo "Exercise 5: NBodyRing.c (n = 100) on RING(p), partitions of n/p bodies"
printf "%6s %9s %14s %14s %9s %11s %14s\n" "p" "partsize" "par. time" "seq. time" "speedup" "efficiency" "sum of fx"
} > $out5
for p in 1 2 4 5 10 20 25 50 100; do
  ps=$((100 / p)) f=work/ring_$p.c
  sed -e "s/ARCHITECTURE RING(25);/ARCHITECTURE RING($p);/" -e "s/#define numproc 25/#define numproc $p/" \
      -e "s/#define partsize 4/#define partsize $ps/" "$SRC/NBodyRing.c" > $f
  ./runcstar.sh $f > work/ring_$p.out 2>&1
  read pt st sp pu fx < <(summary work/ring_$p.out)
  eff=$(awk -v s="$sp" -v p=$p 'BEGIN{printf "%.3f", s/p}')
  printf "%6d %9d %14s %14s %9s %11s %14s\n" $p $ps "$pt" "$st" "$sp" "$eff" "$fx" >> $out5
done
python3 -I fit_ring_model.py $out5 >> $out5
cat $out5
