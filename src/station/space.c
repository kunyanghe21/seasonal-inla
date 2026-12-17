/* R-INLA cgeneric spatial precision in an orthonormal basis of the row
   space of the monitors' projector. SPDE range and sigma are both on
   a natural-log scale. INLA supplies the unchanged cyclic AR(1) group
   model and both copy models. */
#include <stdlib.h>
#include <math.h>
#include <assert.h>
#include "cgeneric.h"
extern void dsyrk_(char*,char*,const int*,const int*,const double*,double*,const int*,const double*,double*,const int*);
extern void dpotrf_(char*,const int*,double*,const int*,int*);
extern void dpotri_(char*,const int*,double*,const int*,int*);
static double spatial(int r,int n,const double* d,const double* theta,double **Q) {
    const double k2=8*exp(-2*theta[0]);
    const double a=sqrt(4*acos(-1.)*k2)*exp(theta[1]);
    const double one=1.,zero=0.;
    const double *ev=d,*V=d+n;
    double *L=malloc((size_t)n*r*sizeof(double));
    double *A=malloc((size_t)r*r*sizeof(double));
    for(int j=0;j<n;j++){
        double c=a/(k2+ev[j]);
        for(int i=0;i<r;i++) L[i+r*j]=c*V[i+r*j];
    }
    dsyrk_("U","N",&r,&n,&one,L,&r,&zero,A,&r);
    free(L);
    int info=0;
    dpotrf_("U",&r,A,&r,&info);assert(!info);
    double ld=0;
    for(int j=0;j<r;j++) ld-=2*log(A[j+r*j]);
    if(Q) {
        dpotri_("U",&r,A,&r,&info);assert(!info);
        *Q=A;
    } else free(A);
    return ld;
}
static double pc(const double *th){
    const double lr=-10*log(.9),ls=-2*log(.1);
    return log(lr)+log(ls)-th[0]+th[1]-lr*exp(-th[0])-ls*exp(th[1]);
}
double *inla_cgeneric_reduced(inla_cgeneric_cmd_tp cmd,double *theta,inla_cgeneric_data_tp *data) {
    const double *d=data->doubles[0]->doubles;
    const int r=data->ints[0]->ints[0],n=abs((int)d[0]),m=(r*(r+1))/2;
    /* A negative size flag identifies a fully specified Gaussian field.
       Returning zero hyperparameters prevents creation of artificial
       marginals for the fixed log range and log standard deviation. */
    const int known=(d[0]<0);
    if(known)theta=(double *)(d+1);
    double *ans=NULL,*Q=NULL;
    int k=0;
    switch(cmd){
    case INLA_CGENERIC_GRAPH:
        ans=calloc(2+2*m,sizeof(double));ans[0]=r;ans[1]=m;
        for(int i=0;i<r;i++)for(int j=i;j<r;j++){
            ans[2+k]=i;ans[2+m+k]=j;k++;
        }
        break;
    case INLA_CGENERIC_Q:
        spatial(r,n,d+3,theta,&Q);
        ans=calloc(2+m,sizeof(double));ans[0]=-1;ans[1]=m;
        for(int i=0;i<r;i++)for(int j=i;j<r;j++)ans[2+k++]=Q[i+r*j];
        free(Q);break;
    case INLA_CGENERIC_INITIAL:
        if(known){ans=calloc(1,sizeof(double));break;}
        ans=calloc(3,sizeof(double));ans[0]=2;ans[1]=d[1];ans[2]=d[2];break;
    case INLA_CGENERIC_MU: ans=calloc(1,sizeof(double));break;
    case INLA_CGENERIC_LOG_PRIOR:
        ans=calloc(1,sizeof(double));if(!known)ans[0]=pc(theta);break;
    case INLA_CGENERIC_LOG_NORM_CONST:
        ans=calloc(1,sizeof(double));ans[0]=.5*(spatial(r,n,d+3,theta,NULL)-r*log(2*acos(-1.)));break;
    default: break;
    }
    return ans;
}
/* Standalone entry point used only by the R verification. */
void check_space(int *r,int *n,double *d,double *th,double *Q,double *out){
    double *A=NULL;out[0]=spatial(*r,*n,d,th,&A);out[1]=pc(th);
    for(int i=0;i<*r;i++)for(int j=i;j<*r;j++)
        Q[i+*r*j]=Q[j+*r*i]=A[i+*r*j];
    free(A);
}
