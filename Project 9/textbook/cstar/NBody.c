/* PROGRAM NBody -- textbook Figure 9.3: shared-memory multiprocessor, one process per body */
#include <stdlib.h>
#include <math.h>
#define n 100
#define G 1.0
struct bodytype { float mass, x, y; };
struct forcetype { float x, y; };
struct bodytype body[n+1];
struct forcetype force[n+1];
int i;
float parstart, seqstart, partime, seqwork, fx;

void FindForce(int me) {
  int j;
  float xdist, ydist, dist, distsq, pull;
  force[me].x = 0; force[me].y = 0;
  for (j = 1; j <= n; j++)
    if (j != me) {
      xdist = body[j].x - body[me].x;
      ydist = body[j].y - body[me].y;
      distsq = xdist * xdist + ydist * ydist;
      dist = sqrt(distsq);
      pull = G * body[me].mass * body[j].mass / distsq;
      force[me].x = force[me].x + pull * xdist / dist;
      force[me].y = force[me].y + pull * ydist / dist;
    }
}

main() {
  for (i = 1; i <= n; i++) {
    body[i].mass = 1 + rand() % 10;
    body[i].x = (rand() % 10000) / 100.0;
    body[i].y = (rand() % 10000) / 100.0;
  }
  parstart = clock();
  seqstart = seqtime();
  forall i = 1 to n do
    FindForce(i);
  partime = clock() - parstart;
  seqwork = seqtime() - seqstart;
  fx = 0;
  for (i = 1; i <= n; i++) fx = fx + force[i].x;
  cout << "n = " << n << "  sum of x forces (should be ~0) = " << fx << "  force[1].x = " << force[1].x << endl;
  cout << "SECTION parallel time = " << partime << "  sequential time = " << seqwork
       << "  speedup = " << seqwork / partime << endl;
}
