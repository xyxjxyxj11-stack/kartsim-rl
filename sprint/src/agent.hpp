#include "path.hpp"
#ifdef __APPLE__
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#else
#include <cblas.h>
inline void vvtanhf(float*y,const float*x,const int*length){
  for(int i=0;i<*length;i++)y[i]=std::tanh(x[i]);
}
#endif
struct Network {
 float mu[82],var[82],w1[256*82],b1[256],w2[256*256],b2[256],w3[13*256],b3[13],cw1[256*82],cb1[256],cw2[256*256],cb2[256],cw3[256],cb3[1];
 void load(string file){
    ifstream f(file,ios::binary);f.read((char*)this,sizeof(*this)); if(!f)abort();
    for(auto&v:var)v=1.f/(sqrtf(v)+1e-6f);
 }
 void norm(float* dst,const float*x){for(int j=0;j<82;j++)dst[j]=clamp((x[j]-mu[j])*var[j],-8.f,8.f);}
 void layer(float*x,int n,int c,float*w,float*b,float*y,int m,bool act=true){
    cblas_sgemm(CblasRowMajor,CblasNoTrans,CblasTrans,n,m,c,1.f,x,c,w,c,0.f,y,m);
    for(int i=0;i<n;i++)for(int j=0;j<m;j++)y[i*m+j]+=b[j];
    if(act){int len=n*m;vvtanhf(y,y,&len);}
 }
 void run(float*x,int n,float*logits,bool critic=false){
    static vector<float> a,b;
    a.resize(n*256);b.resize(n*256);
    layer(x,n,82,critic?cw1:w1,critic?cb1:b1,a.data(),256);
    layer(a.data(),n,256,critic?cw2:w2,critic?cb2:b2,b.data(),256);
    layer(b.data(),n,256,critic?cw3:w3,critic?cb3:b3,logits,critic?1:13,false);
 }
}net;
Rng rng;
mt19937 gen;
inline float uniform(){return (gen()+.5)*2.3283064365386963e-10;}
inline int choose(float*logits,double t,int mode,const Env&e){
 int c[5],M[]={4,3,2,2,2};int k=0;
 for(int i=0;i<5;i++){
    float best=-1e30f;c[i]=0;
    for(int j=0;j<M[i];j++,k++){
      float x=logits[k];
      if(t>0)x-=t*logf(-logf(uniform()));
      if(x>best){best=x;c[i]=j;}
    }
 }
 if(mode&&e.now>e.startAt+120){
   auto&r=e.v.runtime;
   if(!r.driftLifecycleB50&&e.held.up)c[1]=1;
   if(!r.physicsState&&e.v.state.nitro>0&&!e.held.boost)c[3]=1;
   if(r.physicsState==3||r.physicsState==10)c[3]=0;
   if(mode==2&&r.driftLifecycleB50>0&&!r.physicsState&&e.held.up)c[1]=0;
 }
 return encodeAction(c);
}
struct N{
 RlEnv r;Pose p;
 double score=0,align=0,bonus=0,hits=0,physical=0,neural=0,react=0,stock=0,cost=0,prev=0;int plan=0,stop=0,mode=0,action=0;
 int h=-1;int group=0;
 array<int,32>keys{};int used=0;
};
struct Pt{array<int,32> keys;int n,h;};
vector<Pt>hist;
int rep;
void init(N&b){
 RlOptions o;o.repeat=rep;o.maxSteps=16000;o.officialProb=1;o.rng=&rng;o.finishDriftGuard=false;
 b.r.attach(sc,o);b.r.env.dualBoost=DualBoost::Assist;b.r.reset(1); b.p.measure(b.r.env,0);
}
#ifdef KART_ORDERED
#include "pulse.hpp"
#else
inline void simulateKey(RlEnv&r,int a,int*done){r.step(a,done);}
#endif
void save(string file,const N&b){
 vector<int>a;
 for(int h=b.h;h>=0;h=hist[h].h){auto&f=hist[h];for(int j=f.n-1;j>=0;j--)a.push_back(f.keys[j]);}
 reverse(a.begin(),a.end());N z;init(z);
 ofstream out(file+".tmp");ofstream tr(file+".dat");ofstream ob(file+".obs",ios::binary);
 int done=0;
 for(int x:a){
   if(done)abort();ob.write((char*)z.r.obs,82*4);simulateKey(z.r,x,&done);
   out<<x<<"\n";row(tr,z.r.env,x);
 }
 if(z.r.raceMs!=b.r.raceMs||z.r.env.v.state.x!=b.r.env.v.state.x)abort();
 out.close();filesystem::rename(file+".tmp",file);
}
