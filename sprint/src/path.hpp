#include "engine.hpp"
#include <unordered_set>
#include <array>
#include <filesystem>
using D=double;
inline D sq(D a){return a*a;}
inline D clip(D x,D y){return clamp(x,-y,y);}
struct G { D x,z,fx,fz,l,r,k; };
vector<G> course;
int endS;
const G& get(int s){return course[clamp(s,0,endS)];}
void readCourse(string name){
 ifstream in(name);
 G q;while(in>>q.x>>q.z>>q.fx>>q.fz>>q.l>>q.r>>q.k)course.push_back(q);
 endS=(int)course.size()-1;if(endS<6000)abort();
}
struct Pose{
 D s=0,d=0,heading=0,slip=0,yaw=0,v=0;
 void measure(const Env&e,D hint){
    const State& st=e.v.state;
    int i=clamp((int)round(hint),0,endS);
    for(int t=0;t<3;t++){
        const G&a=get(i);D u=(st.x-a.x)*a.fx+(st.z-a.z)*a.fz;
        d=(st.z-a.z)*a.fx-(st.x-a.x)*a.fz;
        s=i+u;
        int j=clamp((int)round(s),0,endS); if(j==i)break; i=j;
    }
    auto&g=get(i);
    heading=atan2(st.vz*g.fx-st.vx*g.fz,st.vx*g.fx+st.vz*g.fz+0.001);
    slip=st.slipAngle; yaw=-st.yawRate;
    v=hypot(st.vx,st.vz);
 }
};
