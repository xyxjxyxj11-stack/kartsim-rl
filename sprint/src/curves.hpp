// Control search in steering, throttle and drift space, with the original kart dynamics.
double reserveK=1.0,limitK=.45,turnK=.5;
double straightBudget(N&b){
  auto&e=b.r.env; auto&r=e.v.runtime;auto&t=e.v.state;
  double s=b.p.s;if(s>3485)s-=3485;
  double bank=t.nitro+min(.96,t.boostGauge);
  double now=t.boostTime+(r.physicsState==2?r.driftLifecycleB44:0.);
  double gas=bank*2.90+now;
  double spare=t.nitro*2.90+now;
  double price=0;
  if(s>945&&s<2220){
    double prep=clamp((s-945.)/420.,0.,1.),use=clamp((2220.-s)/130.,0.,1.);
    double capacity=clamp((2150.-s)/76.,.15,8.45);
    double incomplete=min(1.,t.boostGauge);
    double threshold=clamp((s-1340.)/230.,0.,1.);
    double left=clamp(gas-.67*incomplete*(1.-clamp((incomplete-.75)*6.,0.,1.)),0.,15.);
    price-=prep*use*(1.7*min(4.,max(0.,capacity-left))+.95*min(3.,max(0.,threshold*capacity-spare)));
  }
  if(s>2810&&s<3260){
    double weight=clamp((s-2810)/143.,0.,1.)*clamp((3260.-s)/100.,0.,1.);
    price-=weight*(min(3.0,max(0.,(3225.-s)/68.-gas))*1.4+min(2.2,max(0.,(3170.-s)/68.-spare))*.85);
  }
  return price;
}
int curveKit(N&b,Plan&plan,int k,int j,float*lg){
 int act=kit(b,plan,k,j,lg);
 if(cfg.strategy<3||k==0||k==2)return act;
 auto&e=b.r.env;auto&r=e.v.runtime;auto&t=e.v.state;
 double sl=t.slipAngle,yaw=-t.yawRate,ab=abs(sl),dy=copysign(1.,sl)*yaw;
 int c[5];decodeAction(act,c);
 if(j==0){
   plan.hold=k==1?1:(k==3?2:(k==5?3:(k>=6?gen()%7:0)));
   plan.gap=-1;
   plan.extra=0;
 }
 int patrol=plan.hold;
 if(patrol==0)return act;
 double lead=clamp(.132+min(.15,r.triggerTimer)*.33,.092,.19);
 double speed=max(1.,hypot(t.vx,t.vz));
 bool lock=ab>.673&&r.triggerTimer<=.04&&!r.activeDrift;
 double predicted=ab+lead*(dy-(r.oneSubstepDrift?1.:.58)*74./speed);
 if((patrol==1||patrol==3||patrol==5)&&lock&&abs(dy)<2.95){
   double desire=patrol==3?.891:(patrol==1?.925:.876);
   double adjust=desire-predicted;
   if(!r.oneSubstepDrift&&ab<.84&&dy<.1)adjust=-.11;
   if(adjust>0.021)c[0]=sl>0?2:1;
   else if(adjust<-.020)c[0]=sl>0?1:2;
   else c[0]=0;
   c[2]=0;
 }
 if(patrol==4&&j<5&&r.triggerTimer<=0&&r.driftDecay<=0&&ab<.64&&c[0])c[2]=1;
 if(patrol>=5&&r.activeDrift&&abs(sl)>.67)c[2]=0;
 if(patrol==6&&r.driftDecay>0)c[2]=0;
 bool mini=(r.driftLifecycleB50>.016);
 bool get=mini&&e.held.up&&(r.physicsState==0
       ||(r.physicsState==2&&(r.driftLifecycleB44<.026||(patrol==5&&r.driftLifecycleB50<.046&&r.driftLifecycleB44<.155)))
       ||(r.physicsState!=2&&((r.stateRemainingMs<35)||(patrol==3&&r.stateRemainingMs<330)||(patrol==2&&r.oneSubstepDrift&&r.driftLifecycleB50<.066))));
 c[1]=get?0:1;
 c[3]=(!e.held.boost&&r.physicsState==0&&t.nitro>0&&c[1]&&!mini);
 c[4]=(!e.held.exceed&&!r.instantAccelerationActive&&r.instantGauge>=e.v.tuning.instAccelGaugeMinUsable&& (patrol!=4||r.instantGauge>1050));
 return encodeAction(c);
}
double tight(N&b){
 auto&p=b.p;
 double s=p.s;
 if(s>3485)s-=3485;
 if(s<12)return 0;
 auto&r=b.r.env.v.runtime;
 double slip=abs(p.slip);
 double risk=sqpos(abs(p.slip+.1*p.yaw)-1.17)*5.;
 double large=sqpos(abs(p.slip)-1.36);
 double favorable=r.oneSubstepDrift?clamp(1.-(slip-.88)/.17,0.,1.):0.;
 double val=.57*favorable-.45*risk-3.5*large;
 if((s>1410&&s<1940)||(s>2240&&s<2530)){
   val-=.9*sq(p.heading)+.16*sq(p.slip)+.11*sq(p.yaw);
 }
 return val;
}
