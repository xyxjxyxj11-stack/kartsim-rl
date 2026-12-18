#define KART_SECTOR
#include "hybrid.cpp"
#include "pace.hpp"
struct Sample{float x[NF],meta[16];};
struct Rollout {
 N parent;
 double s0=0,t0=0,temp=0;
 int burn=0,hold=0,mode=0;
 Sample data={};
};
double fee(N&b){
 auto&s=b.r.env.v.state;auto&r=b.r.env.v.runtime;
 auto&p=b.p;auto z=baseline(p.s);
 double ready=(r.driftLifecycleB50>0?.38:0)+(r.physicsState==2?r.driftLifecycleB44:0);
 double delta=(min(4.0,2.9*(s.nitro+s.boostGauge)+s.boostTime+ready)-min(4.,2.9*z.stock))*.78;
 double value=(p.v-z.v)*.78+delta+min(1.,s.boostTime)*1.0+3.0*ready;
 value-=.016*sq(p.d)+17*sq(p.heading+clip(.023*p.d,.32))+1.4*sq(p.slip-z.r+.11*(p.yaw-z.ya));
 return clip(value,25.);
}
int main(int argc,char**argv){
 if(argc<6)return 1;
 setup("sim/0.kns",16);readCourse("runs/line");net.load("runs/orig.bin");rep=2;
 benchmark(argv[1]);guideData=bench;
 ofstream file(argv[2],ios::binary);gen.seed(atoi(argv[3]));int rounds=atoi(argv[4]);
 vector<N>bank;
 for(int k=5;k<argc;k++){
   ifstream input(argv[k]);if(!input){cerr<<"Missing reference "<<argv[k]<<"\n";return 2;}int a,z=0;N b;init(b);
   while(input>>a&&!z){if(b.r.env.now-b.r.env.startAt>180&&b.p.s<endS-115&&gen()%3==0)bank.push_back(b);
     b.r.step(a,&z);b.p.measure(b.r.env,b.p.s+.032*b.p.v);
   }
   if(!z||b.r.outcome!=1){cerr<<"Failed to reproduce "<<argv[k]<<"\n";return 3;}
 }
 if(bank.empty())abort();
 int n=384;
 vector<N> batch(n);
 vector<Rollout> runs(n);
 vector<float> x(n*82),logit(n*13);
 auto begin=chrono::steady_clock::now();
 int total=0;
 for(int k=0;k<rounds;k++){
    for(int i=0;i<n;i++){
       auto&r=runs[i];
       r.data={};auto&b=batch[i];
       if(i%6==0)b=bank[gen()%bank.size()];else b=batch[i-i%6];
       r.burn=2+gen()%14;r.hold=1+gen()%r.burn;r.mode=gen()%6;
       r.temp=.17+1.3*uniform();
       b.stop=r.hold;b.action=gen()%3;b.mode=1+gen()%5;b.plan=i%6==0?0:1+gen()%4;
       if(b.plan==3&&!b.action)b.action=1+gen()%2;
    }
    for(int j=0;j<96;j++){
       for(int i=0;i<n;i++)net.norm(&x[i*82],batch[i].r.obs);
       net.run(x.data(),n,logit.data());

       for(int i=0;i<n;i++){
          auto&b=batch[i];auto&r=runs[i];auto&data=r.data;auto&m=data.meta;
          int q=j-r.burn;
          if(q==0){
             if(b.r.outcome||b.hits||abs(b.p.d)>27||abs(b.p.heading)>.75){r.burn=999;continue;}
             r.s0=b.p.s;r.t0=clockAt(b.p.s);
             descriptors(data.x,b);
             m[0]=r.s0;m[1]=fee(b);m[2]=b.p.v;m[3]=b.p.d;
             m[4]=b.p.heading;m[5]=b.p.slip;m[6]=b.r.env.v.state.nitro;
             m[7]=b.r.env.v.state.boostTime;
          }
          if(q==16||q==32||q==56||q==80){
             int ix=(q==16?0:q==32?1:q==56?2:3);
             int duration=min(q,(int)b.used);
             double progress=clockAt(b.p.s)-r.t0-73*.032*duration;
             if(b.r.outcome==1)progress=clockAt(endS)-r.t0-73*.032*duration;
             else if(b.r.outcome||abs(b.p.d)>28||b.r.env.rescues)progress=-48;
             m[8+ix]=clip(progress,52.);
             m[12+ix]=b.r.outcome?0:fee(b);
             if(q==80){file.write((char*)&data,sizeof(data));total++;r.burn=-999;continue;}
          }
          if(q>80||b.r.outcome||r.burn>100){continue;}
          int a=choose(&logit[i*13],q<0?3.0+uniform()*2.8:r.temp,0,b.r.env);
          if(q<0)a=control(b,j,a);
          else if(r.mode<2){b.plan=0;b.mode=r.mode==0?1:4;a=control(b,j,a);}
          if(q==0)b.used=0;
          int done=0;b.r.step(a,&done);b.used++;
          b.p.measure(b.r.env,b.p.s+.032*b.p.v);b.hits+=b.r.obs[15];
       }
    }
    if(k%15==0)cerr<<k<<" generated "<<total<<" time "<<chrono::duration<double>(chrono::steady_clock::now()-begin).count()<<"\n";
 }
}
