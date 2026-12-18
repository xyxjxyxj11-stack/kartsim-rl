#include "engine.hpp"
int main(int argc,char**argv){
 if(argc<3)return 1;
 setup(argv[1],atoi(argv[2]));
 Env e=start();int a;
 if(argc>3){
   e.dualBoost=DualBoost::Assist;
   const string mode=argv[3];
   while(cin>>a){
      if(a<0||a>=96||e.done!=Done::Running)return 2;
      int c[5];decodeAction(a,c);
      Keys k={c[1]==1,c[1]==2,c[0]==1||c[0]==3,c[0]==2||c[0]==3,!!c[2],!!c[3],!!c[4]};
      for(int j=0;j<(mode=="one"?1:2)&&e.done==Done::Running;j++){
         e.step(k);
         if(mode!="pair"||j==1||e.done!=Done::Running)row(cout,e,a);
      }
   }
 }else while(cin>>a){if(e.done!=Done::Running)break;step(e,a);row(cout,e,a);}
 cerr<<"result "<<e.raceMs<<" rescues "<<e.rescues<<"\n";
 return e.done==Done::Finished&&!e.rescues?0:3;
}
