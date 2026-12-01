#include "normal.h"
#include <math.h>

#define PI 3.14159265358979323846

/* Convert two uniform (0,1) values to two standard normals. */
void box_muller(double u1, double u2, double *z1, double *z2) {
    double r = sqrt(-2.0 * log(u1));
    double theta = 2.0 * PI * u2;
    *z1 = r * cos(theta);
    *z2 = r * sin(theta);
}