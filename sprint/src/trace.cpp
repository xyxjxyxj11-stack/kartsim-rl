#include "engine.hpp"
int main(int argc,char**argv){
 setup(argv[1],atoi(argv[2]));
 Env e=start();int a;
 if(argc>3){
 e.dualBoost=DualBoost::Assist;
 while(cin>>a){
    int c[5];decodeAction(a,c);Keys k={c[1]==1,c[1]==2,c[0]==1||c[0]==3,c[0]==2||c[0]==3,!!c[2],!!c[3],!!c[4]};
    for(int j=0;j<(string(argv[3])=="one"?1:2)&&e.done==Done::Running;j++){
       e.step(k);row(cout,e,a);
    }
 }
 }else while(cin>>a){if(e.done!=Done::Running)break;step(e,a);row(cout,e,a);}
 cerr<<"result "<<e.raceMs<<" rescues "<<e.rescues<<"\n";
}
