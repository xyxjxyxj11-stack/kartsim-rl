#pragma once
#include "rl.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <iomanip>
#include <algorithm>
#include <cmath>
#include <random>
#include <chrono>
using namespace std;
using namespace kart;
namespace kart { void traceRaceTick(void*,int,const void*) { abort(); } }
using Env=KartEnv;
Scene sc;
int ms=16;
void setup(const char* file, int tick){
 loadScene(file,sc);
 if(sc.kartItemId!=0||!sc.supported||sc.speedGrade!=7||sc.booster||sc.laps!=2||!sc.obstacles.empty()||(tick!=8&&tick!=16)) abort();
 ms=tick;sc.tickMs=tick;
}
Env start(){
 Env e;e.attach(sc,DualBoost::Keys);e.reset();return e;
}
// Bits 0,1,2,3,4,5: left,right,drift,tap nitro,re-tap gas,tap exceed. Gas normally held.
struct Frame {
 InputEvent arr[16];int n=0;
 void add(int key,bool down){arr[n++]={key,down};}
 void tap(int key){add(key,true);add(key,false);}
 void drive(const Env&e,int a){
    if(!e.held.up)add(2,true);
    if(a&16){add(2,false);add(2,true);}
    if(bool(a&1)!=e.held.left)add(0,a&1);
    if(bool(a&2)!=e.held.right)add(1,a&2);
    if(bool(a&4)!=e.held.drift)add(4,a&4);
    if(a&8)tap(5);
    if(a&32)tap(8);
 }
};
inline StepResult step(Env&e,int a,Frame *save=nullptr){
 Frame f; f.drive(e,a);
 if(save)*save=f;
 Keys h=e.held;double rescues=e.rescues;
 return e.stepEdges(f.arr,f.n,h,rescues);
}
inline int autoKeys(const Env&e){
 auto&r=e.v.runtime;auto&t=e.v.tuning;
 int a=0;
 if(r.dualBoosterState==8 || (!r.physicsState && e.v.state.nitro>0))a|=8;
 if(!r.instantAccelerationActive&&t.instAccelGaugeLength>0&&r.instantGauge>=t.instAccelGaugeMinUsable)a|=32;
 return a;
}
void row(ostream&o, const Env&e,int a){
 auto &s=e.v.state; auto&r=e.v.runtime;
 o<<setprecision(10)<<e.now-e.startAt<<" "<<s.x<<" "<<s.y<<" "<<s.z<<" "<<e.displaySpeedKmh()<<" "<<s.vx<<" "<<s.vz<<" "<<e.track.route.section<<" "<<e.track.route.lap<<" "<<s.nitro<<" "<<s.boostGauge<<" "<<r.physicsState<<" "<<r.stateRemainingMs<<" "<<r.instantGauge<<" "<<r.instantAccelerationActive<<" "<<s.slipAngle<<" "<<s.yawRate<<" "<<s.drifting<<" "<<r.driftLifecycleB50<<" "<<r.driftLifecycleB44<<" "<<r.triggerTimer<<" "<<r.driftDecay<<" "<<r.activeDrift<<" "<<r.collisionMotionHit<<" "<<a<<" "<<r.chargerActive<<" "<<e.track.route.distance<<" "<<s.heading<<" "<<r.animationSlot<<" "<<r.oneSubstepDrift<<"\n";
}
