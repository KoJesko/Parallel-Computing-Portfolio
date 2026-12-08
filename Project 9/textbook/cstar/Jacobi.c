/* PROGRAM ParallelJacobi -- textbook Figure 6.4 (fixed number of iterations, one process per row) */
#include <stdlib.h>
#define n 32
#define numiter 10
float A[n+2][n+2], B[n+2][n+2];
int i, j, k;
float parstart, seqstart, partime, seqwork, check;

void NewRow(int i) {       /* Phase I for one row (j declared at function level for macOS) */
  int j;
  for (j = 1; j <= n; j++)
    B[i][j] = (A[i-1][j] + A[i+1][j] + A[i][j-1] + A[i][j+1]) / 4;
}

main() {
  for (i = 0; i <= n + 1; i++)
    for (j = 0; j <= n + 1; j++)
      A[i][j] = 0;
  for (j = 0; j <= n + 1; j++) A[0][j] = 100;   /* hot top edge */
  B = A;
  parstart = clock();
  seqstart = seqtime();
  for (k = 1; k <= numiter; k++) {
    forall i = 1 to n do
      NewRow(i);
    forall i = 1 to n do
      A[i] = B[i];
  }
  partime = clock() - parstart;
  seqwork = seqtime() - seqstart;
  check = 0;
  for (j = 1; j <= n; j++) check = check + A[1][j];
  cout << "n = " << n << " iterations = " << numiter << "  row-1 sum = " << check << endl;
  cout << "SECTION parallel time = " << partime << "  sequential time = " << seqwork
       << "  speedup = " << seqwork / partime << endl;
}
