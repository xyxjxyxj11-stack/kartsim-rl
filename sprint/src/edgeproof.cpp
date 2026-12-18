// The native driver can load a standalone neural policy or replay a search demonstration.
// Every tick is independently run a second time on an unmodified Keys-only environment.
#define KART_ORDERED
#include "agent.hpp"
int main(int argc,char**argv){
 if((argc!=4&&argc!=5)||!(string(argv[1])=="network"||string(argv[1])=="actions")){
    cerr<<"edgeproof network file.bin ordered.txt OR edgeproof actions integer-file ordered.txt\n";return 2;
 }
 setup("sim/0.kns",16);rep=1;
 const bool neural=string(argv[1])=="network";
 ifstream teacher;
 if(neural)net.load(argv[2]);else teacher.open(argv[2]);
 if(!neural&&!teacher)return 2;
 ofstream log(argv[3]);if(!log)return 2;
 ofstream telemetry;if(argc==5)telemetry.open(argv[4]);
 RlEnv driver;
 RlOptions opts;opts.repeat=1;opts.maxSteps=16000;opts.officialProb=1;opts.rng=&rng;opts.finishDriftGuard=false;
 driver.attach(sc,opts);driver.env.dualBoost=DualBoost::Assist;driver.reset(1);
 Env check=start();Keys fileHeld=check.held;double rescues=0;
 int tick=0,events=0,pulses=0,taps=0,walls=0;
 double top=0,total=0;int done=0;
 while(!done&&tick<16000){
   auto&e=driver.env;int a=-1;
   if(neural){
     float input[82],logits[13];
     net.norm(input,driver.obs);net.run(input,1,logits);
     a=choose(logits,0.,0,e);
   }else if(!(teacher>>a))return 3;
   if(a<0||a>=96)return 3;
   Keys old=e.held;bool pulse=false;
   int real=applyThrottlePulse(e,a,&pulse);
   driver.step(real,&done);
   Frame frame;
   if(pulse){frame.add(2,false);frame.add(2,true);pulses++;}
   if(e.lastTapCount){taps++;for(int i=0;i<e.lastTapCount;i++)frame.add(e.lastTap[i].action,e.lastTap[i].down);}
   auto change=[&](int id,bool l,bool h){if(l!=h)frame.add(id,h);};
   const auto&h=e.held;
   change(2,old.up,h.up);change(3,old.down,h.down);
   change(0,old.left,h.left);change(1,old.right,h.right);
   change(4,old.drift,h.drift);change(5,old.boost,h.boost);change(8,old.exceed,h.exceed);
   const auto got=check.stepEdges(frame.arr,frame.n,fileHeld,rescues);
   auto&x=e.v.state;auto&z=check.v.state;
   if(check.done!=e.done||check.raceMs!=e.raceMs||check.rescues||check.now!=e.now||
      x.x!=z.x||x.y!=z.y||x.z!=z.z||x.vx!=z.vx||x.vz!=z.vz||x.slipAngle!=z.slipAngle||x.nitro!=z.nitro||x.boostGauge!=z.boostGauge||x.boostTime!=z.boostTime||check.v.runtime.physicsState!=e.v.runtime.physicsState){
        cerr<<"Key replay disagreement at tick "<<tick<<"\n";return 4;
   }
   log<<a;
   for(int i=0;i<frame.n;i++)log<<" "<<(frame.arr[i].action*2+(int)frame.arr[i].down);
   log<<"\n";events+=frame.n;walls+=got.wall;top=max(top,check.displaySpeedKmh());total+=check.displaySpeedKmh();
   if(argc==5)row(telemetry,check,a);
   tick++;
 }
 int extra;
 if(!neural&&(teacher>>extra))return 5;
 if(!log||check.done!=Done::Finished||check.rescues||tick*16!=check.raceMs)return 6;
 cout<<fixed<<setprecision(3)<<"{\"ticks\":"<<tick<<",\"seconds\":"<<check.raceMs*.001
   <<",\"events\":"<<events<<",\"pulses\":"<<pulses<<",\"dual\":"<<taps<<",\"wall_ticks\":"<<walls
   <<",\"top_kmh\":"<<top<<",\"avg_kmh\":"<<total/tick<<"}\n";
}
