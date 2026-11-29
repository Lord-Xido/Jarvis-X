// Codex-style 3D agent harness: independent reference, not OpenAI source.
// Build: g++ -std=c++17 -O2 -Wall -Wextra -pthread codexbot3d.cpp -o codexbot3d
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <fstream>
#include <map>
#include <utility>
#include <set>
using U = uint64_t;
enum Stage { INGEST, CONTEXT, PLAN, GENERATE, POLICY, EXECUTE, VERIFY, PUBLISH };
const char* names[]={"INGEST","CONTEXT","PLAN","GENERATE","POLICY",
                    "EXECUTE","VERIFY","PUBLISH"};
// x = agent, y = stage, z = attempt. 21 bits per axis.
U morton(unsigned x,unsigned y,unsigned z){
    if ((x|y|z)>= (1u<<21)) throw std::out_of_range("coordinate");
    U a=0;
    for(unsigned i=0;i<21;++i){
        a|=U((x>>i)&1)<<(3*i);
        a|=U((y>>i)&1)<<(3*i+1);
        a|=U((z>>i)&1)<<(3*i+2);
    }
    return a;
}
std::array<unsigned,3> inverse(U a){
    if (a >> 63) throw std::out_of_range("address");
    std::array<unsigned,3> p{};
    for(unsigned i=0;i<21;++i)
        for(unsigned k=0;k<3;++k) p[k]|=unsigned((a>>(3*i+k))&1)<<i;
    return p;
}
// Display projection is bounded to the active experiment, not the full torus.
std::pair<int,int> project(unsigned x,unsigned y,unsigned z){
    if(x>=5 || y>=8 || z>=2) throw std::out_of_range("display coordinate");
    return {116+135*int(x)+37*int(y),464-25*int(y)-130*int(z)};
}
// Fixed safe expression ISA. No arbitrary shell or external file access.
enum Op { ID, NEG, SQUARE, DOUBLE, ABS };
int eval(Op o,int x){
    switch(o){case ID:return x; case NEG:return -x;
        case SQUARE:return x*x; case DOUBLE:return 2*x;
        case ABS:return x<0?-x:x;}
    throw std::logic_error("opcode");
}
// Separate oracle (declared task contract), input restricted to [-32,32].
int oracle(unsigned task,int x){
    switch(task){case 0:return x<0?0-x:x;
        case 1:{int n=0; for(int i=0;i<(x<0?-x:x);++i)n+=x<0?-x:x;return n;}
        case 2:return x+x; default:throw std::logic_error("task");}
}
const char* expression(Op o){
    switch(o){case ID:return "x";case NEG:return "-x";
        case SQUARE:return "x*x";case DOUBLE:return "2*x";
        case ABS:return "(x<0?-x:x)";}return "0";
}
struct Event{unsigned agent,stage,attempt; std::string result;};
struct Task{unsigned slot; bool allowed;};
struct Candidate{bool ready=false; Op op=ID; unsigned attempt=0;
    unsigned checks=0; std::vector<Event> trace;};
void record(Candidate& c,unsigned a,unsigned s,unsigned t,std::string msg){
    c.trace.push_back({a,s,t,std::move(msg)});
}
// Deterministic proposal stub uses a failed-check trigger, not an LLM.
Op propose(unsigned task,unsigned attempt){
    if(!attempt)return ID;
    const Op repaired[]={ABS,SQUARE,DOUBLE};return repaired[task];
}
Candidate run(unsigned a,Task task){
    Candidate c; record(c,a,INGEST,0,"task received");
    record(c,a,CONTEXT,0,"snapshot version 0");
    for(unsigned t=0;t<2;++t){
        c.attempt=t; record(c,a,PLAN,t,t?"repair from mismatch":"initial plan");
        c.op=propose(task.slot,t); record(c,a,GENERATE,t,expression(c.op));
        if(!task.allowed){record(c,a,POLICY,t,"DENIED");return c;}
        record(c,a,POLICY,t,"allow fixed ISA");
        int bad=0; bool pass=true;
        for(int x=-32;x<=32;++x){++c.checks;
            if(eval(c.op,x)!=oracle(task.slot,x)){pass=false;bad=x;break;}}
        record(c,a,EXECUTE,t,"bounded interpreter");
        record(c,a,VERIFY,t,pass?"PASS 65/65":"FAIL x="+std::to_string(bad));
        if(pass){c.ready=true;return c;}
    }
    return c;
}
struct Slot{unsigned version=0; Op op=ID;};
struct Result{std::map<U,Event> cells; unsigned accepted=0,denied=0,stale=0,checks=0;};
Result batch(bool parallel,bool emit){
    const std::array<Task,5> tasks={{{0,true},{1,true},{2,true},
                                    {0,true},{2,false}}};
    std::array<Candidate,5> c; std::array<Slot,3> repo{};
    if(parallel){std::vector<std::thread> pool;
        for(unsigned a=0;a<tasks.size();++a)
            pool.emplace_back([&,a]{c[a]=run(a,tasks[a]);});
        for(auto& t:pool)t.join();
    }else for(unsigned a=0;a<tasks.size();++a)c[a]=run(a,tasks[a]);
    Result r;
    // Ordered commit: compare version of touched slot with snapshot version.
    for(unsigned a=0;a<tasks.size();++a){
        auto& v=c[a]; auto& slot=repo[tasks[a].slot];r.checks+=v.checks;
        std::string outcome;
        if(!v.ready){++r.denied;outcome="REJECT: policy or validation";}
        else if(slot.version!=0){++r.stale;outcome="ROLLBACK: stale version";}
        else{slot.op=v.op;++slot.version;++r.accepted;outcome="COMMIT";}
        record(v,a,PUBLISH,v.attempt,outcome);
        for(auto& e:v.trace){U k=morton(e.agent,e.stage,e.attempt);
            if(!r.cells.emplace(k,e).second)throw std::logic_error("collision");}
    }
    for(unsigned s=0;s<repo.size();++s){
        if(repo[s].version!=1)throw std::logic_error("version invariant");
        for(int x=-32;x<=32;++x)
            if(eval(repo[s].op,x)!=oracle(s,x))throw std::logic_error("commit invariant");
    }
    if(emit){std::ofstream out("generated.cpp");
        out<<"#include <cassert>\n";
        for(unsigned s=0;s<repo.size();++s)
            out<<"int f"<<s<<"(int x){return "<<expression(repo[s].op)<<";}\n";
        out<<"int main(){for(int x=-32;x<=32;++x){"
              "assert(f0(x)==(x<0?-x:x));assert(f1(x)==x*x);"
              "assert(f2(x)==x+x);}}\n";
        if(!out)throw std::runtime_error("write failure");
    }
    return r;
}
void require(bool b){if(!b)throw std::runtime_error("selftest failed");}
int main(){
    for(unsigned i=0;i<1000;++i){
        std::array<unsigned,3> p={i, (i*7919u)&2097151u,2097151u-i};
        require(inverse(morton(p[0],p[1],p[2]))==p);
    }
    require(inverse(morton(2097151,2097151,2097151))==
            (std::array<unsigned,3>{2097151,2097151,2097151}));
    bool bounds=false;try{morton(1u<<21,0,0);}catch(const std::out_of_range&){bounds=true;}
    require(bounds);
    bounds=false;try{inverse(U(1)<<63);}catch(const std::out_of_range&){bounds=true;}
    require(bounds);
    std::set<std::pair<int,int>> pixels;
    for(unsigned a=0;a<5;++a)for(unsigned y=0;y<8;++y)for(unsigned z=0;z<2;++z){
        auto p=project(a,y,z);
        require(p.first>=0 && p.first<1160 && p.second>=0 && p.second<760);
        require(pixels.insert(p).second);
    }
    require(project(0,6,0)==std::make_pair(338,314));
    require(project(0,2,1)==std::make_pair(190,284));
    bounds=false;try{project(5,0,0);}catch(const std::out_of_range&){bounds=true;}
    require(bounds);
    auto r=batch(true,true); auto s=batch(false,false);
    require(r.accepted==3&&r.denied==1&&r.stale==1&&r.checks==264);
    require(r.cells.size()==58 && r.cells.size()==s.cells.size());
    for(auto& [k,e]:r.cells){auto& v=s.cells.at(k);require(e.result==v.result);}
    for(unsigned i=0;i<1000;++i){auto q=batch(false,false);
        require(q.cells.size()==r.cells.size()&&q.accepted==3&&q.stale==1&&q.denied==1);
        for(auto& [k,e]:q.cells)require(e.result==r.cells.at(k).result);
    }
    std::cout<<"agent,stage,attempt,morton,u,v,result\n";
    // Stage order, not Morton order, determines execution dependencies.
    for(unsigned a=0;a<5;++a)for(unsigned t=0;t<2;++t)
        for(unsigned y=0;y<8;++y){U k=morton(a,y,t);auto it=r.cells.find(k);
            if(it!=r.cells.end())std::cout<<a<<','<<names[y]<<','<<t<<','<<k<<','
                                        <<project(a,y,t).first<<','<<project(a,y,t).second<<','
                                        <<it->second.result<<'\n';}
    std::cout<<"PASS: 1000 address tests + boundary/overflow checks; "
             <<"1000 serial replays + parallel parity\n";
    std::cout<<"committed="<<r.accepted<<" denied="<<r.denied<<" stale="<<r.stale
             <<" candidate_checks="<<r.checks<<" occupied_cells="<<r.cells.size()<<'\n';
}
