#include <stddef.h>
#include <math.h>
#include <float.h>

/* Fixed cell, same label convention for all periodic copies. Pair distance
   changes by at most |(x_i-r_i) - (x_j-r_j)|. The last branch is exact for
   that displacement bound, and only runs if simpler bounds fail. */
int covered(size_t n, const double *x, const double *r, double cutoff,
            double skin, double halfheight) {
    double first = 0.0, second = 0.0, magnitude = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double q = 0.0;
        for (size_t k = 3*i; k < 3*i+3; ++k) {
            double a=x[k], b=r[k], d=a-b;
            if (!isfinite(a) || !isfinite(b)) return 0;
            magnitude = fmax(magnitude, fabs(a));
            q += d*d;
        }
        if(q >= first) { second=first; first=q; }
        else if (q > second) second=q;
    }
    double margin = 64.0 * DBL_EPSILON * (1.0 + cutoff + magnitude);
    if (sqrt(first)+margin >= halfheight) return 0;
    double limit=skin-margin;
    if (limit<=0) return 0;
    if (2*sqrt(first)<limit) return 1;
    if (sqrt(first)+sqrt(second)<limit) return 1;

    double lo[3]={INFINITY,INFINITY,INFINITY},hi[3]={-INFINITY,-INFINITY,-INFINITY};
    for(size_t i=0;i<n;++i) for(int k=0;k<3;++k) {
        double d=x[3*i+k]-r[3*i+k];
        lo[k]=fmin(lo[k],d); hi[k]=fmax(hi[k],d);
    }
    double box2=0.;
    for(int k=0;k<3;++k) {double span=hi[k]-lo[k];box2+=span*span;}
    if(box2<limit*limit) return 1;
    /* At least one endpoint of a violating pair must move by >= limit/2. */
    for(size_t i=0;i<n;++i) {
        double d[3]={x[3*i]-r[3*i],x[3*i+1]-r[3*i+1],x[3*i+2]-r[3*i+2]};
        if(d[0]*d[0]+d[1]*d[1]+d[2]*d[2]<.25*limit*limit)continue;
        for(size_t j=0;j<n;++j) {
            double a=d[0]-(x[3*j]-r[3*j]);
            double b=d[1]-(x[3*j+1]-r[3*j+1]);
            double c=d[2]-(x[3*j+2]-r[3*j+2]);
            if(a*a+b*b+c*c>=limit*limit)return 0;
        }
    }
    return 1;
}
