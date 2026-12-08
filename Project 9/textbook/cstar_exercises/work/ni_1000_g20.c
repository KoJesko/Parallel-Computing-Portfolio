/* PROGRAM NumericalIntegration -- textbook Figure 5.8, f(t) = 4/(1+t*t) on [0,1] (answer = pi) */
#include <stdlib.h>
#define numproc 1000
#define numpoints 30
float a, b, w, globalsum, answer;
int i;
spinlock L;
float parstart, seqstart, partime, seqwork;

float f(float t) {
  return 4.0 / (1.0 + t * t);
}

void Integrate(int myindex) {
  float localsum, t;
  int j;
  localsum = 0;
  t = a + myindex * (b - a) / numproc;
  for (j = 1; j <= numpoints; j++) {
    localsum = localsum + f(t);
    t = t + w;
  }
  localsum = w * localsum;
  Lock(L);
    globalsum = globalsum + localsum;
  Unlock(L);
}

main() {
  a = 0.0;
  b = 1.0;
  globalsum = 0;
  w = (b - a) / (numproc * numpoints);
  parstart = clock();
  seqstart = seqtime();
  forall i = 0 to numproc - 1 grouping 20 do
    Integrate(i);
  answer = globalsum + w / 2 * (f(b) - f(a));
  partime = clock() - parstart;
  seqwork = seqtime() - seqstart;
  cout << "points = " << numproc * numpoints << "  integral = " << answer << endl;
  cout << "SECTION parallel time = " << partime << "  sequential time = " << seqwork
       << "  speedup = " << seqwork / partime << endl;
}
