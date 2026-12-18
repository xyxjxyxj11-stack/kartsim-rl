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
 double score=0,align=0,bonus=0,hits=0;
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
void save(string file,const N&b){
 vector<int>a;
 for(int h=b.h;h>=0;h=hist[h].h){auto&f=hist[h];for(int j=f.n-1;j>=0;j--)a.push_back(f.keys[j]);}
 reverse(a.begin(),a.end());N z;init(z);
 ofstream out(file+".tmp");ofstream tr(file+".dat");ofstream ob(file+".obs",ios::binary);
 int done=0;
 for(int x:a){
   if(done)abort();ob.write((char*)z.r.obs,82*4);z.r.step(x,&done);
   out<<x<<"\n";row(tr,z.r.env,x);
 }
 if(z.r.raceMs!=b.r.raceMs||z.r.env.v.state.x!=b.r.env.v.state.x)abort();
 out.close();filesystem::rename(file+".tmp",file);
}
double speedK,bonusK,alignK,criticK;
double scoreN(N&n,float critic){
 auto&e=n.r.env;
 auto&s=e.v.state;
 auto&r=e.v.runtime;
 auto&p=n.p;
 auto&g=get(round(p.s));double v=p.v,d=p.d,ang=p.heading;
 double rem=max(endS-p.s,0.),gate=clamp(rem/65.,0.,1.);
 auto&g1=get(round(p.s+v*.36));
 double turn=atan2(g1.fz*g.fx-g1.fx*g.fz,g1.fx*g.fx+g1.fz*g.fz);
 double err=ang+.155*p.slip+.04*p.yaw-.38*turn;
 double angleCost=18*sq(ang+clip(d*.022,.25))+16*sq(err+clip(d*.024,.25));
 double trackCost=(.01*d*d+.035*abs(d));
 double stock=s.nitro+s.boostGauge;
 double mini=(r.driftLifecycleB50>0?.35:0)+(r.physicsState==2?r.driftLifecycleB44:0);
 double avail=stock*2.9+s.boostTime+mini;
 double bonus=min(2.9,avail)*1.65+min(6.,avail)*.7+min(1.,s.boostTime)*1.6+min(1.,mini)*4+min(.75,r.instantGauge/1000.)*3.1;
 double speed=v-74;
 n.bonus=bonus;n.align=angleCost+trackCost;
 double q=gate*(speedK*speed-alignK*n.align)+bonusK*bonus*min(1.,rem/180.);
 if(criticK!=0)q=(1-criticK)*q+criticK*(n.r.progress-p.s+critic*301.);
 if(e.rescues||abs(d)>27||n.r.outcome>1)return -1e8;
 if(e.done==Done::Finished)return 1e6-e.raceMs+p.s*.0001;
 return p.s+q-n.hits*.2;
}
int main(int argc,char**argv){
 if(argc<14)return 1;
 setup("sim/0.kns",16);readCourse(argv[1]);net.load(argv[2]);string out=argv[3];
 rep=atoi(argv[4]); int width=atoi(argv[5]),branches=atoi(argv[6]),steps=atoi(argv[7]);gen.seed(atoi(argv[8]));
 double temp=atof(argv[9]);speedK=atof(argv[10]);bonusK=atof(argv[11]);alignK=atof(argv[12]);criticK=atof(argv[13]);
 int smart=argc>=15?atoi(argv[14]):0;
 if(steps<1||steps>32||width<1||width*branches>4096)abort();
 auto begin=chrono::steady_clock::now();
 vector<N> beam(1),pool(width*branches);init(beam[0]);
 vector<float>x(pool.size()*82),pred(pool.size()*13),critic(pool.size());
 int check=0;
 for(int tick=0;tick<140000;tick+=steps*rep*16){
    int n=min(width*branches,(int)beam.size()*branches);
    for(int i=0;i<n;i++){N&z=pool[i];z=beam[i/branches];z.used=0;}
    for(int j=0;j<steps;j++){
       for(int i=0;i<n;i++)net.norm(&x[i*82],pool[i].r.obs);
       net.run(x.data(),n,pred.data());
       for(int i=0;i<n;i++){
          N&b=pool[i];if(b.r.outcome)continue;
          int k=i%branches;
          int a=choose(&pred[i*13],k==0?0:temp*(.65+.7*k/(branches-1)),smart&&k>0?1+(i%2):0,b.r.env);
          int done=0;b.keys[b.used++]=a;b.r.step(a,&done);
          b.hits+=b.r.obs[15];
       }
    }
    if(criticK){for(int i=0;i<n;i++)net.norm(&x[i*82],pool[i].r.obs);net.run(x.data(),n,critic.data(),true);}
    for(int i=0;i<n;i++){
       auto&b=pool[i];b.p.measure(b.r.env,b.p.s+b.used*rep*.016*b.p.v);b.score=scoreN(b,critic[i]);
    }
    vector<int> idx(n);iota(idx.begin(),idx.end(),0);
    sort(idx.begin(),idx.end(),[&](int x,int y){return pool[x].score>pool[y].score;});
    beam.clear(); unordered_set<unsigned long long> seen;
    for(int i:idx){
        N&b=pool[i];if(b.score< -1e7)break;
        unsigned long long h=0;
        auto add=[&](double v,double res){h=h*1000003+(int)floor(v/res+.5)+55000;};
        add(b.p.d,.25);add(b.p.heading,.014);add(b.p.slip,.05);add(b.p.yaw,.32);add(b.p.v,.65);add(b.p.s,.65);
        add(b.r.obs[11],.1);add(b.r.obs[12],.25);add(b.r.obs[13],.06);
        if(!seen.insert(h).second&&n>=width)continue;
        hist.push_back({b.keys,b.used,b.h});b.h=hist.size()-1;beam.push_back(b);
        if(beam.size()>=size_t(width))break;
    }
    if(beam.empty()){cerr<<"failure\n";return 1;}
    N&b=beam[0];
    if(b.p.s>=check||b.r.outcome){
      check+=250;
      cerr<<fixed<<setprecision(3)<<b.r.env.now-b.r.env.startAt<<" s "<<b.p.s<<" d "<<b.p.d<<" v "<<b.p.v<<" boost "<<b.bonus<<" hits "<<b.hits<<" n "<<beam.size()<<" elapsed "<<chrono::duration<double>(chrono::steady_clock::now()-begin).count()<<"\n";
    }
    if(b.r.outcome){save(out,b);cerr<<"FINAL "<<b.r.env.raceMs<<"\n";return 0;}
 }
}
