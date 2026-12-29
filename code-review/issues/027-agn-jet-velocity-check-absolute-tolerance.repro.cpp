#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
#include <limits>
#define SQR(x) ((x)*(x))
int main(){ double cgs=2.99792458e10; const double tol=10*std::numeric_limits<double>::epsilon();
 struct U{const char*n;double v;} us[]={{"Mpc/Gyr (inputs/cluster)",3.085677580962325e+24/3.15576e+16},{"kpc/Myr",3.085677580962325e+21/3.15576e+13},{"km/s",1e5},{"cm/s",1}};
 for(auto&u:us) for(double eps:{1e-3,1e-1}){ srand48(1); double c=cgs/u.v; int N=100000,fv=0,fT=0,fb=0; double vm=c*sqrt(2*eps);
  for(int i=0;i<N;i++){ double v=drand48()*vm; double e=(eps*SQR(c)-0.5*SQR(v))/(1-eps); fv+=!(fabs(v-sqrt(2*(eps*SQR(c)-(1-eps)*e)))<tol);
   char b[64]; snprintf(b,64,"%.12g",v); double vb=atof(b); fb+=!(fabs(vb-sqrt(2*(eps*SQR(c)-(1-eps)*e)))<tol);}
  printf("%-26s eps=%-5g vmax=%-10.5g velocity-only rejected %.1f%%; both given (v to 12 digits) rejected %.1f%%\n",u.n,eps,vm,100.*fv/N,100.*fb/N);}
}
