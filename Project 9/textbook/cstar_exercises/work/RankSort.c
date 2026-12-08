/* PROGRAM RankSort -- textbook Figure 2.3, timed with clock() and seqtime() */
#include <stdlib.h>
#define n 256
int values[n+1], final[n+1];
int i, ok;
float parstart, seqstart, partime, seqwork;

void PutinPlace(int src) {
  int testval, j, rank;
  testval = values[src];
  j = src;
  rank = 1;
  do {
    j = j % n + 1;
    if (testval > values[j] || (testval == values[j] && src > j))
      rank = rank + 1;
  } while (j != src);
  final[rank] = testval;
}

main() {
  for (i = 1; i <= n; i++)
    values[i] = rand() % 1000;
  parstart = clock();
  seqstart = seqtime();
  forall i = 1 to n do
    PutinPlace(i);
  partime = clock() - parstart;
  seqwork = seqtime() - seqstart;
  ok = 1;
  for (i = 2; i <= n; i++)
    if (final[i-1] > final[i]) ok = 0;
  cout << "n = " << n << "  sorted = " << ok << endl;
  cout << "SECTION parallel time = " << partime << "  sequential time = " << seqwork
       << "  speedup = " << seqwork / partime << endl;
}
