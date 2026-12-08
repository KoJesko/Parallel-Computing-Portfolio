/* PROGRAM NBodyRing -- textbook Figure 9.4: RING multicomputer, circulating partitions */
ARCHITECTURE RING(100);
#include <stdlib.h>
#include <math.h>
#define n 100
#define numproc 100
#define partsize 1
#define G 1.0
struct body { float m, x, y; };
struct force { float x, y; };
typedef struct body parttype[partsize+1];
typedef struct force resulttype[partsize+1];
parttype bodies[numproc+1];
resulttype finalforce[numproc+1];
int i, j;
parttype stream inchan[numproc+1];
float parstart, seqstart, partime, seqwork, fx;

void FindForce(int me, value parttype body, resulttype *result) {
  int i, j, k;
  parttype circ;
  resulttype force;
  float xdist, ydist, dist, distsq, pull;
  circ = body;
  for (i = 1; i <= partsize; i++) { force[i].x = 0; force[i].y = 0; }
  for (k = 1; k <= numproc; k++) {
    for (i = 1; i <= partsize; i++)
      for (j = 1; j <= partsize; j++) {
        xdist = circ[j].x - body[i].x;
        ydist = circ[j].y - body[i].y;
        distsq = xdist * xdist + ydist * ydist;
        dist = sqrt(distsq);
        if (dist != 0) {
          pull = G * body[i].m * circ[j].m / distsq;
          force[i].x = force[i].x + pull * xdist / dist;
          force[i].y = force[i].y + pull * ydist / dist;
        }
      }
    send(inchan[me % numproc + 1], circ);
    recv(inchan[me], circ);
  }
  *result = force;
}

main() {
  for (i = 1; i <= numproc; i++)
    for (j = 1; j <= partsize; j++) {
      bodies[i][j].m = 1 + rand() % 10;
      bodies[i][j].x = (rand() % 10000) / 100.0;
      bodies[i][j].y = (rand() % 10000) / 100.0;
    }
  parstart = clock();
  seqstart = seqtime();
  forall i = 1 to numproc @i-1 do
    FindForce(i, bodies[i], &finalforce[i]);
  partime = clock() - parstart;
  seqwork = seqtime() - seqstart;
  fx = 0;
  for (i = 1; i <= numproc; i++)
    for (j = 1; j <= partsize; j++) fx = fx + finalforce[i][j].x;
  cout << "n = " << n << "  sum of x forces (should be ~0) = " << fx << "  force[1].x = " << finalforce[1][1].x << endl;
  cout << "SECTION parallel time = " << partime << "  sequential time = " << seqwork
       << "  speedup = " << seqwork / partime << endl;
}
