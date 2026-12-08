/* PROGRAM MatrixMultiply -- textbook Section 2.4, nested forall (one process per C[i][j]) */
#include <stdlib.h>
#define n 16
float A[n+1][n+1], B[n+1][n+1], C[n+1][n+1];
int i, j;
float parstart, seqstart, partime, seqwork, check;

void VectorProduct(int i, int j) {
  float sum;
  int k;
  sum = 0;
  for (k = 1; k <= n; k++)
    sum = sum + A[i][k] * B[k][j];
  C[i][j] = sum;
}

main() {
  for (i = 1; i <= n; i++)
    for (j = 1; j <= n; j++) {
      A[i][j] = (rand() % 100) / 10.0;
      B[i][j] = (rand() % 100) / 10.0;
    }
  parstart = clock();
  seqstart = seqtime();
  forall i = 1 to n do
    forall j = 1 to n do
      VectorProduct(i, j);
  partime = clock() - parstart;
  seqwork = seqtime() - seqstart;
  check = 0;
  for (i = 1; i <= n; i++) check = check + C[i][i];
  cout << "n = " << n << "  trace(C) = " << check << endl;
  cout << "SECTION parallel time = " << partime << "  sequential time = " << seqwork
       << "  speedup = " << seqwork / partime << endl;
}
