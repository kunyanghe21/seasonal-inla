/* Full empirical Bayes model in unmodified R-INLA. The spatial and
   annual loadings enter a triangular change of variables of unit
   determinant. The observation matrix is independent of theta. */
#include <math.h>
#include <stdlib.h>
#include <assert.h>
/* Centered likelihood for two unknown observation precisions. The reference
   density is evaluated at a FIXED parameter pair, so no term depending on
   theta is dropped. The fixed prior contributes the linear tilt -v*d. */
#include "cgeneric.h"
#define V(k) data->doubles[0]->doubles[k]

static double pm_log(double t, double t0, double prec, double r, double v, double d) {
  const double a=1./(exp(-t)+1./prec);
  const double a0=1./(exp(-t0)+1./prec);
  return .5*(log(a/a0)-(a-a0)*r*r)+(a*r-v)*d-.5*a*d*d;
}

static double oz_log(double t, double t0, double r, double v, double d) {
  const double u=exp(.5*t), u0=exp(.5*t0);
  const double z=exp(-r*u);
  return .5*(t-t0)-r*(u-u0)-(z-exp(-r*u0))+(u-v)*d-z*expm1(u*d);
}

static double prior(double t) {return log(.00005)+t-.00005*exp(t);}

extern void dsyrk_(const char *,const char *,const int *,const int *, const double *,
                   const double *,const int *,const double *,double *,const int *);
extern void dpotrf_(const char *,const int *,double *,const int *,int *);
extern void dpotri_(const char *,const int *,double *,const int *,int *);

typedef struct {
    int site, nw, nv, ne, n, m, active, edges, dim, b;
    double logmass,rate,logscale;
    const double *init,*scale,*counts,*years,*origin,*eigen,*sizes,*edgespec,*basis;
} setup;

static setup parse(const double *d) {
    setup s;
    s.site=d[0];s.nw=d[1];s.nv=d[2];s.ne=d[3];s.n=d[4];s.m=d[5];s.active=d[6];
    s.logmass=d[7];s.rate=d[8];s.edges=d[9];s.logscale=d[10];
    s.b=s.nw+s.nv;s.dim=12*s.b+23+s.ne;
    s.init=d+11;s.scale=s.init+11;s.counts=s.scale+11;
    s.years=s.counts+5;s.origin=s.years+s.ne;s.eigen=s.origin+s.dim;
    s.sizes=s.eigen+s.n;s.edgespec=s.sizes+s.nw;s.basis=s.edgespec+5*s.m;
    return s;
}

/* Build the projected covariance using every eigenvector. Only the
   leading triangle is needed for the Cholesky factor and its inverse. */
static double spatial(const setup *s,int r,double range,double sigma,double **Q){
    const double k2=8/(range*range), c=4*acos(-1.)*k2*sigma*sigma;
    if(!s->site){
        double ld=s->logmass-s->n*log(c);
        for(int k=0;k<s->n;k++) ld+=2*log(s->eigen[k]+k2);
        return ld;
    }
    const int n=s->n;
    const double one=1.,zero=0.;
    double *L=malloc((size_t)n*r*sizeof(double));
    double *A=malloc((size_t)r*r*sizeof(double));
    for(int j=0;j<n;j++){
        const double scale=sqrt(c)/(s->eigen[j]+k2);
        for(int i=0;i<r;i++) L[i+r*j]=scale*s->basis[i+j*s->nw];
    }
    dsyrk_("U","N",&r,&n,&one,L,&r,&zero,A,&r);
    free(L);
    int info=0;
    dpotrf_("U",&r,A,&r,&info);
    assert(info==0);
    double ld=0.;
    for(int j=0;j<r;j++) ld-=2*log(A[j+r*j]);
    if(Q) {
        dpotri_("U",&r,A,&r,&info);
        assert(info==0);
        *Q=A;
    } else free(A);
    return ld;
}

static double time_det(double a){
    double ld=0.;
    for(int j=0;j<12;j++)
        ld+=log((1+a*a-2*a*cos(acos(-1.)*j/6.))/(1-a*a));
    return ld;
}

static void parameters(const setup *s,const double *th,double *h,double *u) {
    for(int i=0;i<11;i++){
        u[i]=s->init[i]+(s->active && th?s->scale[i]*th[i]:0.);
        h[i]=(i==2||i==5||i==7)?tanh(u[i]):(i==8||i==9)?u[i]:exp(u[i]);
    }
}

static double logprior(const setup *s,const double *h,const double *u) {
    double v=0;
    for(int i=0;i<11;i++){
        if(i==0||i==3) v+=10*log(.9)/h[i]-u[i];
        if(i==1||i==4) v+=2*log(.1)*h[i]+u[i];
        if(i==2||i==5||i==7) v+=-s->rate*sqrt(1-h[i])-.5*log1p(-h[i])+log1p(-h[i]*h[i]);
        if(i==6||i==10) v+=prior(u[i]);
        if(i==8||i==9) v-=5*(h[i]-1)*(h[i]-1);
    }
    return v;
}

static double lognormal(const setup *s,const double *h) {
    double sw=spatial(s,s->nw,h[0],h[1],NULL);
    double sv=spatial(s,s->nv,h[3],h[4],NULL);
    double det=12*(sw+sv)-24*s->logscale+s->nw*time_det(h[2])+s->nv*time_det(h[5]);
    det+=5*log(h[6])-4*log1p(-h[7]*h[7])+18*log(.001)+s->ne*log(h[10]);
    return .5*(det-s->dim*log(2*acos(-1.)));
}

static double sp_entry(const setup *s,const double *A,int dim,int i,int j,
                       double range,double sigma,const double *e){
    if(i>=dim||j>=dim) return 0;
    if(s->site) return i<j?A[i+dim*j]:A[j+dim*i];
    double k2=8/(range*range);
    return (e[2]/k2+2*e[3]+e[4]*k2)/(4*acos(-1.)*sigma*sigma);
}

/* Sorted row-major upper triangle. Each spatial edge appears within
   each month and between neighboring months, including December--January. */
static double *assemble(const setup *s,const double *h,int graph){
    int last=0;
    double *out=calloc(2+(graph?2:1)*s->edges,sizeof(double));
    out[0]=graph?s->dim:-1;
    out[1]=s->edges;
    double *ii=out+2,*jj=graph?ii+s->edges:NULL;
    int *offset=calloc(s->b+1,sizeof(int));
    double *diag=NULL,*edge=NULL;
    double *W=NULL,*Vv=NULL;
    if(!graph){
        spatial(s,s->nw,h[0],h[1],&W);
        spatial(s,s->nv,h[3],h[4],&Vv);
        diag=malloc(2*(size_t)s->m*sizeof(double));edge=diag+s->m;
    }
    for(int k=0;k<s->m;k++){
        const double *e=s->edgespec+5*k;
        const int i=(int)e[0],j=(int)e[1];
        offset[i+1]++;
        if(!graph){
            const int a=i%s->nw,b=j%s->nw;
            const double ca=(i<s->nw?-h[9]:1.),cb=(j<s->nw?-h[9]:1.);
            const double w=(i<s->nw && j<s->nw)?
                    sp_entry(s,W,s->nw,a,b,h[0],h[1],e)/(1-h[2]*h[2]):0;
            const double v=ca*cb*sp_entry(s,Vv,s->nv,a,b,h[3],h[4],e)/(1-h[5]*h[5]);
            const double f=1/(s->sizes[a]*s->sizes[b]);
            diag[k]=f*((1+h[2]*h[2])*w+(1+h[5]*h[5])*v);
            edge[k]=-f*(h[2]*w+h[5]*v);
        }
    }
    free(W);free(Vv);
    for(int i=1;i<=s->b;i++) offset[i]+=offset[i-1];
#define ADD(x,y,q) do {assert(last<s->edges); if(graph){ii[last]=(x);jj[last]=(y);}else ii[last]=(q); last++;} while(0)
    for(int m=0;m<12;m++){
        for(int i=0;i<s->b;i++){
            int r=m*s->b+i;
            for(int jump=0;jump<1+(m<11)+(m==0);jump++){
                int l=jump==0?m:jump==1?m+1:11;
                for(int k=offset[i];k<offset[i+1];k++){
                    int j=(int)s->edgespec[k*5+1];
                    if(!jump && j<i) continue;
                    ADD(r,l*s->b+j,jump?edge[k]:diag[k]);
                }
            }
        }
    }
    int y0=12*s->b;
    double tau=h[6]/(1-h[7]*h[7]);
    for(int j=0;j<5;j++){
        ADD(y0+j,y0+j,tau*(1+((j>0&&j<4)?h[7]*h[7]:0))+h[8]*h[8]*h[10]*s->counts[j]);
        if(j<4) ADD(y0+j,y0+j+1,-tau*h[7]);
        for(int k=0;k<s->ne;k++) if(s->years[k]==j) ADD(y0+j,y0+23+k,-h[8]*h[10]);
    }
    for(int j=0;j<18;j++) ADD(y0+5+j,y0+5+j,.001);
    for(int k=0;k<s->ne;k++) ADD(y0+23+k,y0+23+k,h[10]);
#undef ADD
    assert(last==s->edges);
    free(offset);free(diag);
    return out;
}

double *inla_cgeneric_pollutants(inla_cgeneric_cmd_tp cmd, double *theta,inla_cgeneric_data_tp *data){
    setup s=parse(data->doubles[0]->doubles);
    double h[11],u[11],*ans=NULL;
    switch(cmd) {
      case INLA_CGENERIC_INITIAL:
        ans=calloc(s.active?12:1,sizeof(double));ans[0]=s.active?11:0;break;
      case INLA_CGENERIC_GRAPH:
        parameters(&s,NULL,h,u);ans=assemble(&s,h,1);break;
      case INLA_CGENERIC_MU:
        ans=calloc(s.dim+1,sizeof(double));ans[0]=s.dim;
        for(int i=0;i<s.dim;i++) ans[i+1]=-s.origin[i];
        break;
      case INLA_CGENERIC_Q:
        parameters(&s,theta,h,u);ans=assemble(&s,h,0);break;
      case INLA_CGENERIC_LOG_NORM_CONST:
        parameters(&s,theta,h,u);ans=malloc(sizeof(double));ans[0]=lognormal(&s,h);
        break;
      case INLA_CGENERIC_LOG_PRIOR:
        parameters(&s,theta,h,u);ans=malloc(sizeof(double));ans[0]=logprior(&s,h,u);break;
      default:break;
    }
    return ans;
}

double *inla_cloglike_eb13(inla_cloglike_cmd_tp cmd,double *theta,
 inla_cgeneric_data_tp *data,int ny,double *y,int nx,double *x,double *result) {
    int active=(int)V(0);
    if(cmd==INLA_CLOGLIKE_INITIAL){
        double *a=calloc(active?3:1,sizeof(double));a[0]=active?2:0;return a;
    }
    if(cmd!=INLA_CLOGLIKE_LOG_PRIOR && cmd!=INLA_CLOGLIKE_LOGLIKE) return NULL;
    double p=V(1)+(active && theta?V(3)*theta[0]:0.);
    double o=V(2)+(active && theta?V(4)*theta[1]:0.);
    if(cmd==INLA_CLOGLIKE_LOG_PRIOR){
        double *a=malloc(sizeof(double));a[0]=prior(p)+prior(o);return a;
    }
    int j=(int)y[0]-1;
    double r=V(7+j);
    if(j<(int)V(6)){
        for(int i=0;i<nx;i++) result[i]=pm_log(p,V(1),V(5),r,0.,x[i]);
    } else {
        for(int i=0;i<nx;i++) result[i]=oz_log(o,V(2),r,0.,x[i]);
    }
    return NULL;
}
