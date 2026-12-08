/* PROGRAM Histogram -- textbook Figure 5.4: one process per row, one spinlock per bin */
#include <stdlib.h>
#define n 60
#define max 15
int image[n+1][n+1];
int hist[max+1];
spinlock L[max+1];
int i, j, total;
float parstart, seqstart, partime, seqwork;

void DoRow(int i) {
  int j, intensity;
  for (j = 1; j <= n; j++) {
    intensity = image[i][j];
    Lock(L[intensity]);
      hist[intensity] = hist[intensity] + 1;
    Unlock(L[intensity]);
  }
}

main() {
  for (i = 1; i <= n; i++)
    for (j = 1; j <= n; j++)
      image[i][j] = rand() % (max + 1);
  for (i = 0; i <= max; i++) hist[i] = 0;
  parstart = clock();
  seqstart = seqtime();
  forall i = 1 to n do
    DoRow(i);
  partime = clock() - parstart;
  seqwork = seqtime() - seqstart;
  total = 0;
  for (i = 0; i <= max; i++) total = total + hist[i];
  cout << "n = " << n << " max = " << max << "  total count = " << total << endl;
  cout << "SECTION parallel time = " << partime << "  sequential time = " << seqwork
       << "  speedup = " << seqwork / partime << endl;
}
