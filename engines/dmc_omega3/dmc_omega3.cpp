// DMC Omega3 v1.0: bounded spatial cognitive reference implementation.
// Build beside jx_omega3_vm.cpp: g++ -std=c++17 -O2 dmc_omega3.cpp -o dmc
#define main legacy_vm_main
#include "jx_omega3_vm.cpp"
#undef main
#include <queue>
#include <tuple>
#include <sstream>
#include <iomanip>
namespace dmc {
constexpr int S=8, V=S*S*S;
using World=std::array<uint8_t,V>; // 0 free, 1 obstacle, 2 forbidden
using Path=std::vector<int>;
int x(int p){return p%S;} int y(int p){return p/S%S;} int z(int p){return p/(S*S);}
int pos(int a,int b,int c){return a+S*b+S*S*c;}
bool inside(int a,int b,int c){return a>=0&&a<S&&b>=0&&b<S&&c>=0&&c<S;}
int dist(int a,int b){return std::abs(x(a)-x(b))+std::abs(y(a)-y(b))+std::abs(z(a)-z(b));}
std::vector<int> neighbors(int p){std::vector<int> v;for(int ax=0;ax<3;ax++)for(int sign:{-1,1}){int a=x(p),b=y(p),c=z(p);if(ax==0)a+=sign;if(ax==1)b+=sign;if(ax==2)c+=sign;if(inside(a,b,c))v.push_back(pos(a,b,c));}return v;}
struct Plan{Path path;U expanded=0;};
Plan search(const World&w,int start,int goal,bool heuristic){
 std::array<int,V> cost,prev;cost.fill(1000000);prev.fill(-1);
 using Q=std::tuple<int,int,int>;std::priority_queue<Q,std::vector<Q>,std::greater<Q>> q;
 cost[start]=0;q.emplace(heuristic?dist(start,goal):0,0,start);Plan result;
 while(!q.empty()){auto [f,tie,u]=q.top();q.pop();int g=heuristic?-tie:tie;if(g!=cost[u])continue;result.expanded++;if(u==goal){for(int v=u;v!=-1;v=prev[v])result.path.push_back(v);std::reverse(result.path.begin(),result.path.end());return result;}for(int v:neighbors(u))if(w[v]==0&&g+1<cost[v]){cost[v]=g+1;prev[v]=u;q.emplace(g+1+(heuristic?dist(v,goal):0),heuristic?-(g+1):g+1,v);}}
 return result;
}
// Independent oracle: repeated wavefront relaxation; no priority queue or neighbor helper.
int oracle(const World&w,int s,int g){std::array<int,V> d;d.fill(V+1);d[s]=0;for(int k=0;k<V;k++){auto old=d;for(int u=0;u<V;u++)if(w[u]==0)for(int v=0;v<V;v++)if(w[v]==0&&old[v]<V&&std::abs(u%8-v%8)+std::abs(u/8%8-v/8%8)+std::abs(u/64-v/64)==1)d[u]=std::min(d[u],old[v]+1);if(d==old)break;}return d[g]>V?-1:d[g];}
void verifyPath(const World&w,int s,int g,const Path&p,int optimum){ck(optimum>=0&&!p.empty()&&p.front()==s&&p.back()==g&&p.size()==size_t(optimum+1),"path objective");for(size_t i=0;i<p.size();i++){ck(p[i]>=0&&p[i]<V&&w[p[i]]==0,"path unauthorized");if(i)ck(dist(p[i-1],p[i])==1,"path discontinuity");}}
struct Episode{U chosen,steps,expansions,prediction_error;};
struct Mind{U epoch=0;std::array<U,2> prediction{256,256};std::vector<Episode> history;World observed{};int start=0,goal=0;State vm=demo();};
B pack(const Mind&m){B b;put(b,0x31434d44);put(b,m.epoch);for(U p:m.prediction)put(b,p);put(b,m.start);put(b,m.goal);b.insert(b.end(),m.observed.begin(),m.observed.end());put(b,m.history.size());for(auto e:m.history){put(b,e.chosen);put(b,e.steps);put(b,e.expansions);put(b,e.prediction_error);}auto v=serialize(m.vm);put(b,v.size());b.insert(b.end(),v.begin(),v.end());return b;}
Mind unpack(const B&b){Reader r{b};ck(r.get()==0x31434d44,"mind magic");Mind m;m.epoch=r.get();for(auto&p:m.prediction)p=r.count(V);m.start=r.count(V-1);m.goal=r.count(V-1);for(auto&v:m.observed){v=r.get(1);ck(v<=2,"voxel");}U n=r.count(10000);while(n--){Episode e{r.count(1),r.count(V),r.count(V),r.count(V)};m.history.push_back(e);}ck(m.epoch==m.history.size(),"epoch");U len=r.count(b.size()-r.p);ck(len==b.size()-r.p,"VM size");m.vm=deserialize(B(b.begin()+r.p,b.end()));ck(pack(m)==b,"mind canonical");return m;}
Mind fold(const Mind&m,bool corrupt=false){auto raw=pack(m),enc=encode(raw);if(corrupt)enc.back()^=1;auto decoded=decode(enc);ck(decoded==raw,"mind integrity");Mind out=unpack(decoded);ck(encode(pack(out))==enc,"mind reencode");return out;}
Addr cell(int p){U d=digit(x(p),y(p),z(p));return d?Addr{{0,d}}:Addr{};}
State compile(const Path&p){State v;for(size_t i=0;i<p.size();i++){v.addresses.push_back(cell(p[i]));v.code.push_back({LI,0,0,0,U(p[i])});v.code.push_back({LI,1,0,0,U(i+1)});v.code.push_back({STORE,1,0,0,U(i)});}v.code.push_back({HALT});return v;}
void verifyVM(const State&v,const Path&p){auto expected=compile(p);ck(v.r[0]==U(p.back())&&v.r[1]==p.size(),"VM register result");for(int i=2;i<16;i++)ck(v.r[i]==0,"unexpected register");std::map<Addr,U> mem;for(size_t i=0;i<p.size();i++)mem[cell(p[i])]=i+1;ck(v.mem==mem,"VM memory result");expected.r=v.r;expected.mem=mem;ck(serialize(expected)==serialize(v),"VM code changed");}
Episode cycle(Mind&live,const World&w,int s,int g,bool authorized=true,bool corrupt=false){ck(authorized,"authority denied");ck(s>=0&&s<V&&g>=0&&g<V&&w[s]==0&&w[g]==0,"endpoint blocked or unauthorized");for(auto a:w)ck(a<=2,"bad observation");Mind staged=fold(live);staged.observed=w;staged.start=s;staged.goal=g;int opt=oracle(w,s,g);ck(opt>=0,"no feasible path");std::array<Plan,2> candidates{search(w,s,g,false),search(w,s,g,true)};for(auto&p:candidates)verifyPath(w,s,g,p.path,opt);
 // Objective is exact shortest authorized route; secondary ranking uses measured and predicted effort.
 int chosen=(candidates[1].expanded+staged.prediction[1]<=candidates[0].expanded+staged.prediction[0])?1:0;auto&p=candidates[chosen];U old=staged.prediction[chosen],err=old>p.expanded?old-p.expanded:p.expanded-old;
 State v=compile(p.path);transaction(v);verifyVM(v,p.path);staged.vm=std::move(v);
 for(int j=0;j<2;j++)staged.prediction[j]=(3*staged.prediction[j]+candidates[j].expanded+2)/4;
 Episode e{U(chosen),U(opt),p.expanded,err};staged.history.push_back(e);staged.epoch++;Mind candidate=fold(staged,corrupt);verifyVM(candidate.vm,p.path);live=std::move(candidate);return e;
}
World world(U seed){World w{};for(int i=0;i<V;i++){auto r=rng(seed)%100;w[i]=r<13?1:r<19?2:0;}return w;}
template<class F> void reject(Mind&m,F f){B before=pack(m);bool caught=false;try{f();}catch(const std::exception&){caught=true;}ck(caught&&pack(m)==before,"rejection or rollback failed");}
int cli(int argc,char**argv){auto begin=std::chrono::steady_clock::now();Mind m;if(argc==5&&std::string(argv[1])=="--task"){U seed=std::stoull(argv[2]);int s=std::stoi(argv[3]),g=std::stoi(argv[4]);auto w=world(seed);auto e=cycle(m,w,s,g);std::cout<<"steps="<<e.steps<<" expansions="<<e.expansions<<" planner="<<(e.chosen?"A*":"Dijkstra")<<"\n";for(size_t i=0;i<m.vm.addresses.size();i++){auto&a=m.vm.addresses[i];U d=a.empty()?0:a.front().second;std::cout<<"("<<d%N<<","<<d/N%N<<","<<d/(N*N)<<") ";}std::cout<<"\n";return 0;}ck(argc==1,"usage: dmc [--task seed startIndex goalIndex]");
 U moves=0, expansions=0, astar=0,vmInstructions=0;World w{};for(U j=1;j<=24;j++){w=world(j*92821);for(int i=0;i<S;i++){w[pos(i,0,0)]=0;w[pos(S-1,i,0)]=0;w[pos(S-1,S-1,i)]=0;}auto e=cycle(m,w,0,V-1);moves+=e.steps;expansions+=e.expansions;astar+=e.chosen;vmInstructions+=m.vm.code.size();}
 Mind detour;World dw{};dw[1]=2;auto de=cycle(detour,dw,0,2);ck(de.steps==4,"detour length");Mind stationary;auto se=cycle(stationary,dw,0,0);ck(se.steps==0,"stationary");auto saved=pack(m);reject(m,[&]{cycle(m,w,0,V-1,false);});reject(m,[&]{cycle(m,w,0,V-1,true,true);});World blocked=w;blocked[V-1]=2;reject(m,[&]{cycle(m,blocked,0,V-1);});blocked.fill(1);blocked[0]=blocked[V-1]=0;reject(m,[&]{cycle(m,blocked,0,V-1);});reject(m,[&]{verifyPath(w,0,V-1,{0,V-1},21);});reject(m,[&]{State bad=detour.vm;bad.mem.clear();verifyVM(bad,{0,8,9,10,2});});
 B enc=encode(saved);U faults=0;for(size_t i=0;i<enc.size();i++){B bad=enc;bad[i]^=1;bool caught=false;try{ck(decode(bad)==saved,"fault");}catch(const std::exception&){caught=true;}ck(caught,"missed fault");faults++;}
 ck(pack(fold(m))==saved,"final fixed point");std::cout<<"episodes="<<m.epoch<<"\nverified_candidate_paths="<<2*m.epoch<<"\nverified_moves="<<moves<<"\nselected_vm_instructions="<<vmInstructions<<"\nselected_planner_expansions="<<expansions<<"\nAstar_selected="<<astar<<"\nDijkstra_selected="<<m.epoch-astar<<"\nfinal_prediction_Dijkstra="<<m.prediction[0]<<"\nfinal_prediction_Astar="<<m.prediction[1]<<"\ndetour_steps=4\nstationary_steps=0\npolicy_and_rollback_tests=6/6\nencoded_snapshot_single_bit_faults="<<faults<<"\nfinal_fixed_point=PASS\nstatus=PASS\nseconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count()<<"\n";return 0;}
}
int main(int argc,char**argv){try{return dmc::cli(argc,argv);}catch(const std::exception&e){std::cerr<<"FAIL: "<<e.what()<<"\n";return 1;}}
