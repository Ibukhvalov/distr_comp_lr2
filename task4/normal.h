#ifndef NORMAL_H
#define NORMAL_H

/*
 * Box-Muller transform: two independent uniforms u1,u2 in (0,1)
 * produce two independent standard normals z1,z2.
 *
 * Both u1 and u2 must be > 0 for log(u1); this is guaranteed
 * by all our generators.
 */

void box_muller(double u1, double u2, double *z1, double *z2);

#endif