// Diversified receding-horizon search. A prefix is always replayed from tick zero.
// Intermediate results contain every RL input at the unmodified 16 ms tick.
#define KART_SECTOR
#include "hybrid.cpp"
#include "pace.hpp"

using Seq=vector<int>;
struct Guide {
 struct Key{Pose p;int a;double decay;};
 vector<Key> frame;
 vector<int> nearest;
 void read(const string& file){
    ifstream f(file+".dat");string line;
    if(!f)abort();
    double hint=0; Env e=start();
    while(getline(f,line)){
       istringstream ss(line);double a[30];for(auto&x:a)ss>>x;
       auto&s=e.v.state;s.x=a[1];s.z=a[3];s.vx=a[5];s.vz=a[6];s.slipAngle=a[15];s.yawRate=a[16];
       Pose p;p.measure(e,hint);hint=p.s+p.v*.025;
       while(frame.size()*16<a[0])frame.push_back({p,(int)a[24],a[20]+a[21]});
    }
    if(frame.empty())abort();
    nearest.assign(endS+2,0);
    int i=0;
    for(int s=0;s<=endS+1;s++){
       while(i+1<(int)frame.size()&&frame[i].p.s<s)i++;
       nearest[s]=i;
    }
 }
 int match(const N&b,double noise=0)const{
    auto&p=b.p;int u=nearest[clamp((int)round(p.s),0,endS)];
    auto&r=b.r.env.v.runtime;
    double best=1e9;int chosen=u;
    int lo=max(0,u-24),hi=min((int)frame.size(),u+25);
    for(int i=lo;i<hi;i+=2){
      auto&f=frame[i];auto&q=f.p;
      double dist=.0028*sq(p.s-q.s)+2.25*sq(p.heading-q.heading)+1.75*sq(p.slip-q.slip)+.18*sq(p.yaw-q.yaw)+sq(f.decay-max(0.,r.triggerTimer)-r.driftDecay)*.65;
      if(dist<best){best=dist;chosen=i;}
    }
    return clamp(chosen+1+(int)round(noise),0,(int)frame.size()-1);
 }
 int key(int i)const{return frame[clamp(i,0,(int)frame.size()-1)].a;}
} guide;

bool hasModel=false;
struct Plan{
 int source=0,match=0,period=2,hold=0,gap=-1,a=3,extra=0;
};
struct Config{
 int width,branches,steps,seed,strategy;
 double temp,finishOffset;
} cfg;

int kit(N&b,Plan&plan,int k,int j,float*lg){
 auto&e=b.r.env;
 if(j==0){
    int manual=(cfg.branches+1)/2;
    selectPlan(b,k,k,manual,cfg.steps);
    plan={};
    plan.period=cfg.strategy==0?2:((k==0||uniform()<.63)?2:1);
    if(k==0){b.mode=0;}
    if(k==1){b.mode=1+gen()%4;b.plan=0;}
    if(k==2&&cfg.strategy>=2){plan.source=1;plan.match=guide.match(b);b.plan=0;}
    if(k==3&&cfg.strategy>=2){plan.source=1;plan.match=guide.match(b,uniform()*10.-5.);b.plan=0;b.mode=1+gen()%4;}
    if(k==4&&cfg.strategy>=2){b.plan=0;b.mode=4;}
    if(k&&cfg.strategy>0&&uniform()<.32)plan.gap=gen()%cfg.steps;
    if(k&&cfg.strategy>0&&uniform()<.28)plan.extra=1+gen()%3;
 }
 if(plan.source==1)plan.a=guide.key(plan.match+j);
 else if(!(j%plan.period))plan.a=choose(lg,k==0?0:cfg.temp*(.58+.78*k/(cfg.branches-1)),0,e);
 int act=control(b,j,plan.a);
 auto&r=e.v.runtime;
 int c[5];decodeAction(act,c);
 if(cfg.strategy&&k>0){
    if(plan.gap==j){c[0]=gen()%3;if(uniform()<.25)c[2]=1-c[2];}
    if(plan.extra){
      if(plan.extra==1&&r.driftDecay<=.0001&&abs(e.v.state.slipAngle)<.45&&j<3)c[2]=1;
      if(plan.extra==2&&r.driftDecay>.01)c[2]=0;
      if(plan.extra==3&&r.oneSubstepDrift&&abs(e.v.state.slipAngle)>.922&&abs(e.v.state.yawRate)>.78)c[0]=e.v.state.slipAngle>0?1:2;
    }
    if(!e.held.up&&e.now>e.startAt)c[1]=1;
    if(c[1]!=1&&e.held.up&&!r.driftLifecycleB50&&b.mode)c[1]=1;
    if(r.physicsState>2&&k>1)c[3]=0;
 }
 return encodeAction(c);
}

#ifdef KART_ORDERED
#include "curves.hpp"
// The planner may reserve Exceed for selected corners. The final policy still sees only
// the 82 Gym observations and emits every command itself, including Exceed.
struct EnergyWindows {
 int first=0,firstHairpin=0,second=0,secondHairpin=0;
 int select(const N&branch,int action,int frames)const{
    if(!first)return action;
    const auto&e=branch.r.env;
    const auto&r=e.v.runtime;
    const double s=branch.p.s+frames*.016*branch.p.v;
    const double cut=s<1450?first:s<3440?firstHairpin:s<4860?second:secondHairpin;
    int keys[5];decodeAction(action,keys);
    keys[4]=s>=cut&&!e.held.exceed&&r.instantGauge>=e.v.tuning.instAccelGaugeMinUsable&&!r.instantAccelerationActive;
    return encodeAction(keys);
 }
} windows;
// The settings below apply only to the offline planner. A protected branch
// replays one complete guide from the grid and may seed alternatives at any tick.
#include "corner.hpp"
int refineKeys(N& b, int action, int k) {
    if (k == 0 && b.group) return guide.key(b.r.steps);
    b.group = 0;
    if (k != 6 && k != 8 && k != 9 && k != 11) return action;
    auto& car = b.r.env.v;
    auto& r = car.runtime;
    auto& t = car.state;
    const double z = abs(t.slipAngle);
    int c[5];
    decodeAction(action, c);
    if ((k == 6 || k == 8) && z > .69 && !r.activeDrift && r.triggerTimer < .060) {
        // Aim on either side of atan(1.2), the slip threshold in the stock tire model.
        const double sign = copysign(1., t.slipAngle);
        const double ds = -sign * t.yawRate - (r.oneSubstepDrift ? 74. : 57.) / max(42., r.bodySpeed);
        const double expect = z + .088 * ds - .005;
        double desire = k == 6 ? .893 : .871;
        if (k == 8 && !r.oneSubstepDrift && z < .83 && ds < 0) desire = .45;
        double steer = (desire - expect) * sign;
        c[0] = abs(steer) > .013 ? (steer > 0 ? 2 : 1) : 0;
        c[2] = 0;
    }
    if (k >= 9 && r.driftLifecycleB50 > 0.) {
        bool fire = r.physicsState == 0 || r.physicsState == 2;
        if (r.physicsState == 2 && r.driftLifecycleB44 > .017 && r.driftLifecycleB50 > .017) fire = false;
        if (r.physicsState > 2 && (r.driftLifecycleB50 <= .017 || r.oneSubstepDrift || k == 11)) fire = true;
        if (fire) { c[1] = 0; c[3] = 0; }
    }
    return encodeAction(c);
}

double miniPotential(const N& b, double weight, double remaining) {
    auto& e = b.r.env;
    auto& r = e.v.runtime;
    double phase = max(0., r.driftLifecycleB44) + min(.5, r.driftLifecycleB50 * 2.);
    double value = weight * (.48 * phase + min(.32, max(0., r.driftLifecycleB50)) * 1.12);
    if (r.physicsState == 0 && e.v.state.nitro == 0 && phase < .01) value -= weight * .92;
    if (r.oneSubstepDrift && abs(b.p.slip) < .957) value += weight * .42;
    return value * clamp(remaining / 160., 0., 1.);
}

#endif
Seq sequence(const N&b){
 Seq a;
 for(int h=b.h;h>=0;h=hist[h].h){auto&f=hist[h];for(int j=f.n-1;j>=0;j--)a.push_back(f.keys[j]);}
 reverse(a.begin(),a.end());return a;
}
void advance(N&b,int x){
 int done=0;
 if(b.r.outcome)abort();
 simulateKey(b.r,x,&done);b.p.measure(b.r.env,b.p.s+.016*b.p.v);
 b.hits+=b.r.obs[15];
}
void loadPrefix(N&b,const string&file,int count=-1){
 init(b);
 if(file=="-")return;
 ifstream f(file); if(!f)abort();
 int x;
 b.used=0;
 for(int i=0;(count<0||i<count)&&f>>x;i++){
   if(x<0||x>=96)abort();
   advance(b,x);b.keys[b.used++]=x;
   if(b.used==32){hist.push_back({b.keys,b.used,b.h});b.h=hist.size()-1;b.used=0;}
 }
 if(b.used){hist.push_back({b.keys,b.used,b.h});b.h=hist.size()-1;b.used=0;}
}

void publish(const string&name,const N&b,int full){
 auto a=sequence(b);
 N z;init(z);
 for(int x:a)advance(z,x);
 if(z.r.env.v.state.x!=b.r.env.v.state.x||z.r.env.v.state.z!=b.r.env.v.state.z||b.r.env.now!=z.r.env.now||z.r.outcome!=b.r.outcome)abort();
 if(full)save(name,b);
 else{
     ofstream f(name+".tmp");
     for(auto x:a)f<<x<<"\n";
     f.close();filesystem::rename(name+".tmp",name);
 }
 float input[82],v;
 net.norm(input,z.r.obs);net.run(input,1,&v,true);
 auto&p=z.p; auto&r=z.r.env.v.runtime;auto&s=z.r.env.v.state;
 speedK=.85;alignK=.77;bonusK=.75;expertK=.25;criticK=.53;
 grade(z,v);
 double mini=(r.driftLifecycleB50>0?.48:0)+(r.physicsState==2?r.driftLifecycleB44:0);
 auto&ref0=guideData[clamp(int(round(p.s)),0,endS)];
 float q=0;if(hasModel){pace.predict(&z,1,&q);q+=clockAt(p.s);}
 cout<<setprecision(12)<<name<<" "<<a.size()*.016<<" "<<p.s<<" "<<p.v<<" "<<p.d<<" "<<p.heading<<" "<<p.slip<<" "<<p.yaw<<" "<<s.nitro+s.boostGauge<<" "<<s.boostTime<<" "<<mini<<" "<<r.instantGauge<<" "<<z.hits<<" "<<z.r.progress+301*v<<" "<<z.physical<<" "<<ref0.ms*.001<<" "<<(z.r.outcome==1?1:0)<<" "<<r.physicsState<<" "<<r.driftDecay+r.triggerTimer<<" "<<q<<"\n";
}

int main(int argc,char**argv){
 if(argc<8){cerr<<"sector prefix guide out endS prefixTicks seed width [branches steps strategy temp speed boost align critic diverse coarse match net mix scale baseline stopTick]\n";return 1;}
 // prefix, guide, dest, stopS, count, seed, width, [branches, ticks, strategy, temp, speed, bonus, angle, critic, diverse, coarse, match]
 setup("sim/0.kns",16);readCourse("runs/line");net.load("runs/orig.bin");
 string prefix=argv[1],source=argv[2],out=argv[3];double stopAt=atof(argv[4]);
 loadref(source);guide.read(source);
 rep=1;int count=atoi(argv[5]);int seed=cfg.seed=atoi(argv[6]);
 gen.seed(seed);int width=cfg.width=atoi(argv[7]);
 int branches=cfg.branches=argc>8?atoi(argv[8]):10;
 int steps=cfg.steps=argc>9?atoi(argv[9]):14;cfg.strategy=argc>10?atoi(argv[10]):2;
 cfg.temp=argc>11?atof(argv[11]):3.3;
 speedK=argc>12?atof(argv[12]):.87;bonusK=argc>13?atof(argv[13]):.68;
 alignK=argc>14?atof(argv[14]):.81;criticK=argc>15?atof(argv[15]):.44;
 varK=argc>16?atof(argv[16]):.46;coarse=argc>17?atof(argv[17]):.98;
 expertK=argc>18?atof(argv[18]):.23;
 double learned=argc>20?atof(argv[20]):0;
 double pressure=argc>21?atof(argv[21]):1.;
 if(argc>19&&string(argv[19])!="-"){hasModel=true;pace.read(argv[19]);benchmark(argc>22?argv[22]:"runs/pace-reference");}
 int stopTick=argc>23?atoi(argv[23]):0;
 if(learned&&!hasModel)return 1;
#ifdef KART_ORDERED
 if(argc>24)reserveK=atof(argv[24]);
 if(argc>25)limitK=atof(argv[25]);
 if(argc>26)turnK=atof(argv[26]);
 int startPulse=argc>27?atoi(argv[27]):1;
 double pulseRate=argc>28?atof(argv[28]):.85;
 int stride=argc>33?atoi(argv[33]):0;
 // A focused search can also retain the old driver if we replay its own prefix.
 bool keep=stride>0&&(prefix=="-"||prefix==source)&&argc>34&&atoi(argv[34]);
 double timing=argc>35?atof(argv[35]):.6;
 if(stride<0||stride>32)return 1;
 // Optional steering controller, geometry cost, secondary ranker and previous policy.
 if(argc>36)centerGain=atof(argv[36]);
 if(argc>37)baseSlip=atof(argv[37]);
 if(argc>38)railWeight=atof(argv[38]);
 if(argc>39)inertiaWeight=atof(argv[39]);
 if(argc>40)pairWeight=atof(argv[40]);
 if(pairWeight && (argc<=41 || pairWeight<0 || pairWeight>1))return 1;
 if(pairWeight)pairValue.read(argv[41]);
 if(argc>42)studentWeight=atof(argv[42]);
 if(studentWeight && (argc<=43 || studentWeight<0 || studentWeight>1))return 1;
 if(studentWeight)student.load(argv[43]);
 if(argc>44)useServo=atoi(argv[44])>0;

 if(argc>32)windows={atoi(argv[29]),atoi(argv[30]),atoi(argv[31]),atoi(argv[32])};
#endif
 if(stopTick)stopAt=1.e9;
 if(steps<1||steps>32||width<0||branches<3||width>14000/branches||coarse<=0)abort();
 auto begin=chrono::steady_clock::now();
 vector<N> beam(1),pool(width*branches);loadPrefix(beam[0],prefix,count);
 if(width==0||beam[0].p.s>=stopAt||beam[0].r.outcome){publish(out,beam[0],beam[0].r.outcome==1);return 0;}
 vector<float>x(pool.size()*82),pred(pool.size()*13),critic(pool.size());
 vector<float> merit(pool.size());
 vector<Plan>plans(pool.size());
 int check=0;
#ifdef KART_ORDERED
 vector<float> val2(pairWeight?pool.size():0),obs2(studentWeight?width*82:0),pred2(studentWeight?width*13:0);
 vector<int> row(pool.size());
 iota(row.begin(), row.end(), 0);
 if(keep)beam[0].group=1;
#endif
 for(int tick=0;tick<140000;tick+=steps*16){
    int n=beam.size()*branches;
    int left=stopTick?stopTick-(int)beam[0].r.steps:steps;
    if(left<=0){publish(out,beam[0],beam[0].r.outcome==1);return 0;}
    int activeSteps=min(steps,left);
    for(int i=0;i<n;i++){N&z=pool[i];z=beam[i/branches];z.used=0;}
    for(int j=0;j<activeSteps;j++){
#ifdef KART_ORDERED
       // For some alternatives, reuse the parent action distribution. Every
       // alternative still drives the original simulator with its own keys.
       if (stride) {
           if (j % stride == 0) {
               int rows = 0;
               for (int i=0; i<n; ++i) {
                   int k=i%branches;
                   if (!j || k==0 || k==1 || k==4 || (k==5 && j%4==0)) {
                       row[i]=rows;
                       net.norm(&x[rows++*82], pool[i].r.obs);
                   } else row[i]=row[i-k];
               }
               net.run(x.data(),rows,pred.data());
               if(studentWeight>0){
                  // Blend a prior driver into one branch only, leaving the PPO branch intact.
                  int count=n/branches;
                  for(int m=0;m<count;m++)student.norm(&obs2[m*82],pool[m*branches+1].r.obs);
                  student.run(obs2.data(),count,pred2.data());
                  for(int m=0;m<count;m++){
                     int k=(row[m*branches+1])*13;
                     for(int d=0;d<13;d++)pred[k+d]=interp(pred[k+d],pred2[m*13+d]*2.3,studentWeight);
                  }
               }
           }
       } else
#endif
       if(cfg.strategy||j%2==0){
           for(int i=0;i<n;i++)net.norm(&x[i*82],pool[i].r.obs);
           net.run(x.data(),n,pred.data());
       }
       for(int i=0;i<n;i++){
          N&b=pool[i];if(b.r.outcome)continue;
#ifdef KART_ORDERED
          int a=curveKit(b,plans[i],i%branches,j,&pred[row[i]*13]);
          a=windows.select(b,pickPulse(b,a,i%branches,startPulse,pulseRate),j);
          if(stride){
              a=refineKeys(b,a,i%branches);
              if(useServo)a=directed(b,a,i%branches);
          }
#else
          int a=kit(b,plans[i],i%branches,j,&pred[i*13]);
#endif
          int done=0;b.keys[b.used++]=a;simulateKey(b.r,a,&done);b.hits+=b.r.obs[15];
       }
    }
    for(int i=0;i<n;i++)net.norm(&x[i*82],pool[i].r.obs);
    net.run(x.data(),n,critic.data(),true);
    for(int i=0;i<n;i++){
       auto&b=pool[i];b.p.measure(b.r.env,b.p.s+b.used*.016*b.p.v);grade(b,critic[i]);
    }
    if(learned!=0){
       pace.predict(pool.data(),n,merit.data());
       #ifdef KART_ORDERED
       if(pairWeight){
           pairValue.predict(pool.data(),n,val2.data());
           for(int i=0;i<n;i++)merit[i]=interp(merit[i],val2[i],pairWeight);
       }
       #endif
       for(int i=0;i<n;i++){
           auto&b=pool[i];if(b.r.outcome||b.score<-1e7)continue;
           auto&p=b.p;double gate=clamp(min(beam[0].p.s/75.,(endS-beam[0].p.s)/150.),0.,1.);
           double md=clockAt(p.s)+pressure*merit[i]-b.hits*.85;
           b.score=interp(b.score,md,learned*gate);
       }
    }
#ifdef KART_ORDERED
    for(int i=0;i<n;i++){
        auto&b=pool[i];
        if(b.r.outcome||b.score<-1e7)continue;
        double extra=straightBudget(b)*reserveK+tight(b)*limitK;
        double rem=endS-b.p.s;
        if(rem<125){
          double gate=clamp((125.-rem)/80.,0.,1.);
          extra+=gate*turnK*(max(0.,rem)/155.*(b.p.v-70.)-.006*sq(b.p.d)-.21*b.p.d);
        }
        if(stride)extra+=miniPotential(b,timing,rem);
        if(stride && centerGain)extra+=closeScore(b)*clamp(rem/135.,0.,1.);
        if(railWeight)extra+=lookahead(b);
        b.score+=extra;b.neural+=extra;b.physical+=extra;
        if(b.hits>0){b.score-=4.;b.neural-=4.;b.physical-=4.;}
    }
#endif
    vector<int>idx(n);iota(idx.begin(),idx.end(),0);beam.clear();unordered_set<uint64_t> seen;
    double shift=uniform();
    auto take=[&](auto fn,int to){
      if((int)beam.size()>=to)return;
      sort(idx.begin(),idx.end(),[&](int i,int j){return fn(pool[i])>fn(pool[j]);});
      for(int i:idx){
        N&b=pool[i];if(b.score< -1e7)continue;
        uint64_t h=hashN(b,shift);
        if(!seen.insert(h).second)continue;
        hist.push_back({b.keys,b.used,b.h});beam.push_back(b);beam.back().h=hist.size()-1;
        if((int)beam.size()>=to)break;
      }
    };
    take([](auto&b){return b.score;},max(1,int(width*(1-varK))));
    take([](auto&b){return b.score+.85*(b.physical-b.score);},int(width*(1-varK*.63)));
    take([](auto&b){return b.score+.84*(b.neural-b.score);},int(width*(1-varK*.31)));
    take([](auto&b){return b.score+.65*b.react;},width);
#ifdef KART_ORDERED
    if(keep && !beam.empty() && !any_of(beam.begin(),beam.end(),[](auto& z){return z.group;})){
        for(int i=0;i<n;i+=branches)if(pool[i].group){
            auto&z=pool[i];
            if(beam.size()>=static_cast<unsigned>(width)){
                if(width==1)break;
                beam.pop_back();
            }
            hist.push_back({z.keys,z.used,z.h});beam.push_back(z);
            beam.back().h=hist.size()-1;
            break;
        }
    }
#endif
    if(beam.empty()){cerr<<"failure\n";return 1;}
    N&b=beam[0];
    if(b.p.s>=check||b.r.outcome||b.p.s>=stopAt){
      check=b.p.s+250;
      cerr<<fixed<<setprecision(3)<<b.r.env.now-b.r.env.startAt<<" s "<<b.p.s<<" d "<<b.p.d<<" v "<<b.p.v<<" energy "<<b.stock<<" hits "<<b.hits<<" n "<<beam.size()<<" elapsed "<<chrono::duration<double>(chrono::steady_clock::now()-begin).count()<<"\n";
    }
    if(b.r.outcome||b.p.s>=stopAt||(stopTick&&b.r.steps>=stopTick)){publish(out,b,b.r.outcome==1);return 0;}
 }
 return 1;
}
