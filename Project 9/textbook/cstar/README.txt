C* versions of the textbook programs used in Tutorial 3 (Textbook Parallel Programs on a GPU).

Copy a file into your C* simulator folder (the folder with cstar.exe and the .h files), start the
simulator and type:   OPEN RankSort.c   then   RUN
Each program times only its parallel section with clock() and seqtime() and prints
"SECTION parallel time = ...  sequential time = ...  speedup = ...".

RankSort.c              Figure 2.3, n = 256
MatrixMultiply.c        Section 2.4, nested forall, n = 16
Histogram.c             Figure 5.4, 60 x 60 image, one spinlock per bin
NumericalIntegration.c  Figure 5.8, f(t) = 4/(1+t*t) on [0,1]
Jacobi.c                Figure 6.4, n = 32, 10 iterations
NBody.c                 Figure 9.3, 100 bodies, one process per body
NBodyRing.c             Figure 9.4, 100 bodies on RING(25)

C* notes: identifiers are not case sensitive; integer constants must fit in 16 bits; declare
variables at the top of a function (never inside a nested { } block) so programs run on macOS.
