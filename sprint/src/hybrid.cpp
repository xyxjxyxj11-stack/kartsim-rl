#include "agent.hpp"
double speedK,bonusK,alignK,criticK,varK,coarse,expertK;
double interp(double a,double b,double x){return a+(b-a)*x;}
struct Target{double d=0,h=0,v=0,r=0,ya=0,stock=0,ms=0;};
vector<Target> guideData;
void loadref(string path){
 ifstream f(path+".dat");string line; double hint=0,s0=-1;Target last;
 guideData.resize(endS+2);
 Env e=start();
 while(getline(f,line)){
   istringstream ss(line);double a[30];for(auto&v:a)ss>>v;
   auto&st=e.v.state;st.x=a[1];st.z=a[3];st.vx=a[5];st.vz=a[6];st.slipAngle=a[15];st.yawRate=a[16];Pose p;p.measure(e,hint);
   hint=p.s+p.v*.022;
   Target t={p.d,p.heading,p.v,p.slip,p.yaw,a[9]+a[10]+a[12]/2900.,a[0]};
   for(int i=max(0,(int)ceil(s0));i<=min<double>(endS+1,p.s);i++){
      double w=clamp((i-s0)/(p.s-s0+.0000001),0.,1.);
      guideData[i]={interp(last.d,t.d,w),interp(last.h,t.h,w),interp(last.v,t.v,w),interp(last.r,t.r,w),interp(last.ya,t.ya,w),interp(last.stock,t.stock,w),interp(last.ms,t.ms,w)};
   }
   s0=p.s;last=t;
 }
 if(s0<endS-12)abort();for(int i=ceil(s0);i<=endS+1;i++)guideData[i]=last;
}
inline double sqpos(double x){return sq(max(0.,x));}
void grade(N&n,float critic){
 auto&e=n.r.env;auto&s=e.v.state;auto&r=e.v.runtime;auto&p=n.p;
 if(e.rescues||abs(p.d)>29||n.r.outcome>1||abs(p.heading)>1.5){n.score=-1e8;return;}
 if(e.done==Done::Finished){n.score=1e6-e.raceMs+p.s*.0001;return;}
 int pos=clamp((int)round(p.s),0,endS);
 auto&g=get(pos);auto&b=guideData[pos];double v=p.v,d=p.d,ang=p.heading,sl=p.slip;
 double rem=max(endS-p.s,0.),gate=clamp(rem/66.,0.,1.);
 auto&g1=get(round(p.s+v*.38));auto&g2=get(round(p.s+v*.74));
 double turn=atan2(g1.fz*g.fx-g1.fx*g.fz,g1.fx*g.fx+g1.fz*g.fz);
 double turn2=atan2(g2.fz*g.fx-g2.fx*g.fz,g2.fx*g.fx+g2.fz*g.fz);
 double ds=(d-.12*b.d);
 double x=ang+clip(ds*.024,.29);
 double err=ang+.189*sl+.044*p.yaw-.47*turn+clip(ds*.026,.35);
 double err2=ang+.40*sl+.11*p.yaw-.46*turn2+clip(ds*.024,.39);
 double angleCost=17*sq(x)+27*sq(err)+8*sq(err2);
 double trackCost=.016*ds*ds+.03*abs(ds)+.85*sqpos(1.04-min(g.r-d,d-g.l));
 double match=.028*sq(d-b.d)+19*sq(ang-b.h)+4*sq(sl-b.r+.125*(p.yaw-b.ya))+1.25*sq(sl-b.r);
 double stock=s.nitro+s.boostGauge;
 double mini=(r.driftLifecycleB50>0?.48:0)+(r.physicsState==2?r.driftLifecycleB44:0);
 double avail=stock*2.9+s.boostTime+mini;
 double boost=min(1.,s.boostTime)+mini;
 double need=clamp(b.stock*2.9+1.,1.65,6.3);
 double bonus=min(need,avail)*.72+min(2.9,avail)*.67+min(1.,boost)*1.8+min(1.,mini)*3.85+min(.8,r.instantGauge/1000.)*2.;
 double near=clamp((1.20-abs(sl))/.20,0.,1.)*(r.oneSubstepDrift?1.0:0.0);
 double decel=max(0.,abs(sl+.118*p.yaw)-1.02);
 double atRisk=.6*clamp(1.-abs(abs(sl)-.78)/.12,0.,1.)*clamp(1.-r.driftDecay/.12,0.,1.);
 double realSpeed=v-73+near*.66-2.2*decel-1.2*atRisk;
 n.bonus=bonus;n.stock=avail;n.align=angleCost+trackCost;
 double pri=gate*(speedK*realSpeed-alignK*((1-expertK)*n.align+expertK*match))+bonusK*bonus*min(1.,rem/180.);
 n.physical=p.s+pri;
 n.neural=n.r.progress+critic*301.;
 n.react=(min(need,avail)*2.1+min(2.8,avail)*1.5+near*1.3)*min(1.,rem/140.);
 n.score=interp(n.physical,n.neural,criticK*min(1.,rem/65.))-n.hits*.65;
}
uint64_t hashN(const N&b,double shift){
   auto&p=b.p;auto&r=b.r.env.v.runtime;
   uint64_t h=0;
   auto add=[&](D val,D range){h=h*1000003+(int)floor(val/(coarse*range)+shift)+50000;};
   add(p.d,.83);add(p.heading,.035);add(p.slip,.108);add(p.yaw,.59);add(r.driftDecay+max(0.,r.triggerTimer),.16);
   add(p.v,1.5);add(b.r.env.v.state.boostGauge+b.r.env.v.state.nitro,.28);add(r.stateRemainingMs,560);
   h=h*257+(int)r.physicsState+(r.activeDrift?64:0)+(r.driftLifecycleB50>0?32:0)+(b.r.env.held.up?128:0);
   return h;
}
void selectPlan(N&b,int k,int j,int manual,int steps){
 auto&r=b.r.env.v.runtime;
 b.used=0;b.mode=0;b.plan=0;
 if(k<manual&&j==0)return;
 b.mode=1+gen()%5;
 b.action=gen()%3;
 b.stop=1+gen()%steps;
 if(k>=manual){
    b.plan=1+gen()%4;
    if(k<manual+3){b.plan=2;b.action=k-manual;}
    if(k>=manual+3&&k<manual+5){b.plan=3;b.action=k-manual-2;}
    if(b.plan==3&&b.action==0)b.action=1+gen()%2;
    if(r.driftDecay>.15&&b.plan==3)b.plan=2;
 }else if(j>1){
    b.plan=gen()%4;
    b.stop=1+gen()%(max(1,steps/2));
 }
}
int control(N&b,int j,int a){
 auto&e=b.r.env;auto&r=e.v.runtime;int c[5];decodeAction(a,c);
 if(b.plan&&j<b.stop){
   if(b.plan<=3){
      c[0]=b.action;
      if(b.plan==2)c[2]=0;
      if(b.plan==3)c[2]=(j==0||b.mode==1);
   }else if(b.plan==4)c[2]=(j==0);
 }
 if(b.mode>0){
  bool mini=r.driftLifecycleB50>.016*rep;
  bool tap=mini&&(r.physicsState==0||(r.physicsState==2&&r.driftLifecycleB44<.022*rep)||
     (r.physicsState>2&&(e.v.state.boostTime<.055||b.mode==2||(b.mode==4&&e.v.state.boostTime<.95))));
  if(b.mode!=5||!mini)c[1]=(tap&&e.held.up)?0:1;
  if(b.mode!=3||e.held.boost||r.physicsState>2){
    c[3]=(!e.held.boost&&c[1]==1&&e.v.state.nitro>0&&r.physicsState==0&&!(mini&&!e.held.up));
  }
  if(b.mode<=3)c[4]=(!e.held.exceed&&!r.instantAccelerationActive&&r.instantGauge>=e.v.tuning.instAccelGaugeMinUsable);
 }
 return encodeAction(c);
}
#ifndef KART_SECTOR
int main(int argc,char**argv){
 if(argc<15)return 1;
 setup("sim/0.kns",16);readCourse("runs/line");net.load("runs/orig.bin");string out=argv[1];
 rep=atoi(argv[2]);int width=atoi(argv[3]),branches=atoi(argv[4]),steps=atoi(argv[5]);gen.seed(atoi(argv[6]));
 double temp=atof(argv[7]);speedK=atof(argv[8]);bonusK=atof(argv[9]);alignK=atof(argv[10]);criticK=atof(argv[11]);
 varK=atof(argv[12]);coarse=atof(argv[13]);expertK=atof(argv[14]);
 string guide=argc>15?argv[15]:"runs/incumbent"; loadref(guide);
 int startAt=argc>16?atoi(argv[16]):0;double stopAt=argc>17?atof(argv[17]):endS+100.;
 int manual=argc>18?atoi(argv[18]):max(3,branches/2);
 if(steps<1||steps>32||width<1||width*branches>18900||rep<1||rep>2)abort();
 auto begin=chrono::steady_clock::now();
 vector<N> beam(1),pool(width*branches);init(beam[0]);
 if(startAt>0){
   auto&b=beam[0];ifstream f(guide);int a,done=0;
   ifstream dat(guide+".dat");int frame;dat>>frame;
   for(int tick=0;tick<startAt&&f>>a;tick+=frame){
     b.used=0;
     for(int j=0;j<frame/(rep*16);j++){b.r.step(a,&done);b.keys[b.used++]=a;}
     if(!b.used||done)abort();b.p.measure(b.r.env,b.p.s+frame*b.p.v*.001);
     hist.push_back({b.keys,b.used,b.h});b.h=hist.size()-1;
   }
 }
 vector<float>x(pool.size()*82),pred(pool.size()*13),critic(pool.size());
 int check=(int)beam[0].p.s;
 for(int tick=0;tick<140000;tick+=steps*rep*16){
    int n=beam.size()*branches;
    for(int i=0;i<n;i++){N&z=pool[i];z=beam[i/branches];selectPlan(z,i%branches,i%branches,manual,steps);}
    for(int j=0;j<steps;j++){
       for(int i=0;i<n;i++)net.norm(&x[i*82],pool[i].r.obs);
       net.run(x.data(),n,pred.data());
       for(int i=0;i<n;i++){
          N&b=pool[i];if(b.r.outcome)continue;
          int k=i%branches;
          int a=choose(&pred[i*13],k==0?0:temp*(.64+.78*k/(branches-1)),0,b.r.env);
          a=control(b,j,a);
          int done=0;b.keys[b.used++]=a;b.r.step(a,&done);b.hits+=b.r.obs[15];
       }
    }
    if(criticK||varK){for(int i=0;i<n;i++)net.norm(&x[i*82],pool[i].r.obs);net.run(x.data(),n,critic.data(),true);}
    for(int i=0;i<n;i++){
       auto&b=pool[i];b.p.measure(b.r.env,b.p.s+b.used*rep*.016*b.p.v);grade(b,critic[i]);
    }
    vector<int>idx(n);iota(idx.begin(),idx.end(),0);beam.clear();unordered_set<uint64_t> seen;
    double shift=uniform();
    auto take=[&](auto fn,int to){
      if((int)beam.size()>=to)return;
      sort(idx.begin(),idx.end(),[&](int i,int j){return fn(pool[i])>fn(pool[j]);});
      for(int i:idx){
        N&b=pool[i];if(b.score< -1e7)continue;
        uint64_t h=hashN(b,shift);
        if(!seen.insert(h).second&&n>=width)continue;
        hist.push_back({b.keys,b.used,b.h});beam.push_back(b);beam.back().h=hist.size()-1;
        if((int)beam.size()>=to)break;
      }
    };
    take([](auto&b){return b.score;},max(1,int(width*(1-varK))));
    take([](auto&b){return b.score+.85*(b.physical-b.score);},int(width*(1-varK*.63)));
    take([](auto&b){return b.score+.84*(b.neural-b.score);},int(width*(1-varK*.31)));
    take([](auto&b){return b.score+.65*b.react;},width);
    if(beam.empty()){cerr<<"failure\n";return 1;}
    N&b=beam[0];
    if(b.p.s>=check||b.r.outcome||b.p.s>=stopAt){
      check+=200;
      cerr<<fixed<<setprecision(3)<<b.r.env.now-b.r.env.startAt<<" s "<<b.p.s<<" d "<<b.p.d<<" v "<<b.p.v<<" energy "<<b.stock<<" hits "<<b.hits<<" n "<<beam.size()<<" elapsed "<<chrono::duration<double>(chrono::steady_clock::now()-begin).count()<<"\n";
    }
    if(b.r.outcome||b.p.s>=stopAt){save(out,b);cerr<<"FINAL "<<b.r.env.raceMs<<"\n";return 0;}
 }
}

#endif
