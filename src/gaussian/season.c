/* User-supplied prior for R-INLA. The same model supports both bases. */
#include <stdlib.h>
#include "cgeneric.h"
#define V(k) data->doubles[0]->doubles[k]
double *inla_cgeneric_season(inla_cgeneric_cmd_tp cmd,double *theta,inla_cgeneric_data_tp *data){
  int N=data->ints[0]->ints[0], n=N/12;
  inla_cgeneric_mat_tp *edges=data->mats[0];
  int m=edges->nrow;
  double *ans=NULL, r=0, k2=0, t2=0, a[12], c=0;
  const double pi=acos(-1.0);
  if(theta){
    r=tanh(theta[2]); k2=exp(2*theta[0]); t2=exp(2*theta[1]);
    for(int j=0;j<12;j++){
      a[j]=(1-r)*(1-r)+4*r*pow(sin(pi*j/12.),2);
      c+=1./(12*a[j]);
    }
  }
  switch(cmd){
  case INLA_CGENERIC_GRAPH:
    ans=calloc(2+2*m,sizeof(double)); ans[0]=N; ans[1]=m;
    for(int i=0;i<m;i++){ans[2+i]=edges->x[i*6]; ans[2+m+i]=edges->x[i*6+1];}
    break;
  case INLA_CGENERIC_Q:
    ans=calloc(2+m,sizeof(double)); ans[0]=-1; ans[1]=m;
    for(int i=0;i<m;i++){
      const double *u=edges->x+i*6;
      int j=(int)u[2];
      double t=(j==-2)?-r:(j==-1?1+r*r:a[j]);
      ans[2+i]=c*t*(u[3]/k2+u[4]+u[5]*k2)/(4*pi*t2);
    }
    break;
  case INLA_CGENERIC_INITIAL:
    ans=calloc(4,sizeof(double)); ans[0]=3;
    for(int i=0;i<3;i++) ans[i+1]=V(i);
    break;
  case INLA_CGENERIC_MU: ans=calloc(1,sizeof(double)); break;
  case INLA_CGENERIC_LOG_PRIOR:
    ans=calloc(1,sizeof(double));
    for(int i=0;i<3;i++)
      ans[0]-=0.5*(log(2*pi)+pow((theta[i]-V(i+3))/V(i+6),2))+log(V(i+6));
    break;
  case INLA_CGENERIC_LOG_NORM_CONST: {
    double s=V(9)-n*log(4*pi*k2*t2), t=0;
    for(int i=0;i<n;i++) s+=2*log(V(i+10)+k2);
    for(int j=0;j<12;j++) t+=log(a[j]*c);
    ans=calloc(1,sizeof(double)); ans[0]=.5*(12*s+n*t-N*log(2*pi));
    break;
  }
  default: break;
  }
  return ans;
}

/* Conditional change of origin for the Gumbel location. y[0] indexes
   the row constants. This function is a log likelihood ratio in x.
   It is not an observation density for computing predictive scores. */
double *inla_cloglike_tilt(inla_cloglike_cmd_tp cmd,double *theta,
 inla_cgeneric_data_tp *data,int ny,double *y,int nx,double *x,double *result) {
  if(cmd==INLA_CLOGLIKE_INITIAL || cmd==INLA_CLOGLIKE_LOG_PRIOR)
    return calloc(1,sizeof(double));
  if(cmd==INLA_CLOGLIKE_LOGLIKE){
    int j=(int)y[0]-1;
    double w=V(2+2*j), linear=V(3+2*j);
    for(int i=0;i<nx;i++) result[i]=linear*x[i]-w*expm1(V(0)*x[i]);
  }
  return NULL;
}
