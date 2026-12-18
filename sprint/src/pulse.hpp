#pragma once
// A throttle pulse is one release and one press, in that order, before the same 16 ms step.
// Do not alter vehicle, timers, track, clocks or any simulator parameters.
inline int applyThrottlePulse(Env&e,int a,bool*used=nullptr){
  int c[5];decodeAction(a,c);
  if(used)*used=false;
  if(c[1]!=0||!e.held.up)return a;
  InputEvent f[2]={{2,false},{2,true}};
  e.acc.dispatch(f,2,e);
  if(used)*used=true;
  c[1]=1;
  return encodeAction(c);
}
inline void simulateKey(RlEnv&r,int a,int*done){
  int action=applyThrottlePulse(r.env,a);
  r.step(action,done);
}
inline int pickPulse(N&b,int action,int k,int mode,double freq){
 auto&e=b.r.env;auto&r=e.v.runtime;
 int c[5];decodeAction(action,c);
 if(e.now-e.startAt<135){
    c[1]=(e.now-e.startAt==96&&mode==1)?0:1;
    return encodeAction(c);
 }
 if(c[1]!=1)c[1]=1;
 if(r.driftLifecycleB50>0.0001){
    bool launch=r.physicsState==0||(r.physicsState==2&&r.driftLifecycleB44<.017)||
        (r.physicsState>2&&r.stateRemainingMs<22);
    if(k!=0&&r.physicsState!=1){
       bool last=r.driftLifecycleB50<=.0161;
       if(r.physicsState==2){
          if(r.driftLifecycleB44<=.012||(last&&r.driftLifecycleB44<.282&&k%4==0))launch=true;
          if(last&&uniform()<freq*.30)launch=true;
       }else if(r.physicsState>2){
          bool active=r.oneSubstepDrift;
          if(k%7==2&&r.stateRemainingMs<350)launch=true;
          if(k%7==3&&(r.stateRemainingMs<1250||active))launch=true;
          if(k%7==4&&last)launch=true;
          if(k%7==5&&active&&uniform()<freq*.27)launch=true;
          if(k%7==6&&uniform()<freq*.20)launch=true;
          if(last&&uniform()<.42*freq)launch=true;
       }
    }
    c[1]=launch?0:1;
    if(launch)c[3]=0;
 }
 if(c[1]==1&&r.physicsState==0&&e.v.state.nitro>0&&k>0&&!e.held.boost)c[3]=1;
 if(r.physicsState>2&&k>0)c[3]=0;
 return encodeAction(c);
}
