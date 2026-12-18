#pragma once
// Estimate recoverable distance over a short horizon. The driver itself still uses 82 obs.
constexpr int NF=96;
vector<Target> bench;
void benchmark(string name){
 auto old=guideData;loadref(name);bench=guideData;guideData=old;
}
inline Target baseline(double s){
 int i=clamp((int)s,0,endS);double a=clamp(s-i,0.,1.);
 const auto&b=bench[i];const auto&c=bench[i+1];
 return {interp(b.d,c.d,a),interp(b.h,c.h,a),interp(b.v,c.v,a),interp(b.r,c.r,a),interp(b.ya,c.ya,a),interp(b.stock,c.stock,a),interp(b.ms,c.ms,a)};
}
double clockAt(double s){return baseline(s).ms*.073;}
inline void descriptors(float*out,const N&b){
 const auto&p=b.p;const auto&v=b.r.env.v;const auto&r=v.runtime;const auto&t=v.state;auto*obs=b.r.obs;
 double s=p.s;auto z=baseline(s);auto&g=get(round(s));
 int n=0;auto add=[&](double val){out[n++]=(float)val;};
 add(p.v);add(p.v-z.v);add(p.d);add(p.heading);add(p.slip);add(p.yaw);
 add(p.d-z.d);add(p.heading-z.h);add(p.slip-z.r);add(p.yaw-z.ya);
 add(min(20.,p.d-g.l));add(min(20.,g.r-p.d));add(g.k);
 add(t.boostGauge);add(t.nitro);add(t.boostTime);add(t.nitro+t.boostGauge+t.boostTime/2.9-z.stock);
 add(r.driftDecay);add(r.triggerTimer);add(r.driftLifecycleB44);add(r.driftLifecycleB50);add(r.oneSubstepDrift);
 add(r.activeDrift);add(r.driftGaugeWindow);add(min(1.,r.driftGaugeElapsed));add(min(1.,r.pendingGauge/3860.));
 add(r.instantGauge*.001);add(r.instantAccelerationActive);add(r.dualBoosterState==6);
 for(int a:{0,1,2,3,10})add(r.physicsState==a);
 add(abs(p.slip));add(abs(p.yaw));add(abs(p.slip)-.876);
 add(abs(p.slip)<.876&&r.driftDecay<=0&&!r.activeDrift);
 add(b.r.env.held.up);add(b.r.env.held.drift);add(b.r.env.held.boost);
 for(int j:{0,1,2,3,4,5,6,7,9,19,27,32})add(obs[j]);
 add(p.heading+.19*p.slip+.044*p.yaw);
 add(p.heading+.39*p.slip+.11*p.yaw);
 add(p.d+p.heading*25+3*p.slip+.45*p.yaw);
 add(p.slip+.14*p.yaw);add((abs(p.slip)-.882)*copysign(1.,p.slip)*p.yaw);
 add(sin(s*.0018));add(cos(s*.0018));add(min(1.,s*.002));add(min(1.,(endS-s)*.005));
 for(int ahead:{-18,8,18,32,54,80,110,160}){
    auto&a=get(round(s+ahead));double u=g.fx*a.fz-g.fz*a.fx,w=g.fx*a.fx+g.fz*a.fz;
    add(u);add(w);add(a.k);add((a.z-g.z)*g.fx-(a.x-g.x)*g.fz);
 }
 add(baseline(s+36).v-z.v);add(baseline(s+80).v-z.v);
 if(n!=NF)abort();
}
struct Pace{
 float mu[NF],inv[NF],w1[192*NF],b1[192],w2[192*192],b2[192],w3[192],b3[1];
 void read(string path){
   ifstream f(path,ios::binary);f.read((char*)this,sizeof(*this));if(!f)abort();
 }
 void predict(N*b,int n,float*out){
   static vector<float>x,y,z;x.resize(n*NF);y.resize(n*192);z.resize(n*192);
   for(int i=0;i<n;i++){
      auto*dst=x.data()+i*NF;
      descriptors(dst,b[i]);
      for(int j=0;j<NF;j++)dst[j]=clamp((dst[j]-mu[j])*inv[j],-6.f,6.f);
   }
   net.layer(x.data(),n,NF,w1,b1,y.data(),192);
   net.layer(y.data(),n,192,w2,b2,z.data(),192);
   net.layer(z.data(),n,192,w3,b3,out,1,false);
 }
} pace;
