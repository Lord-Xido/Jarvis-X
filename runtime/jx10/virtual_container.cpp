// JARVIS-X Omega3 virtual container v1.0
// Deterministic bytecode VM; no syscalls, filesystem, network, dynamic code or host pointers.
#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <stdexcept>
#include <algorithm>
#include <iostream>
using namespace std;
enum Op:uint8_t {MOV=1,ADD=2,XOR=3,LOAD=4,STORE=5,DIFFUSE=6,COMMIT=7,ROLLBACK=8,HALT=255};
struct Inst {uint8_t op,a,b,c;uint32_t imm;};
struct VM {
 static constexpr uint32_t SIDE=16, CELLS=SIDE*SIDE*SIDE;
 array<uint8_t,CELLS> mem{},snapshot{};
 array<uint32_t,8> r{};
 uint64_t gas=0,gas_limit=100000,commits=0,rollbacks=0;
 uint32_t pc=0;bool halted=false;
 uint32_t address(uint32_t x,uint32_t y,uint32_t z) const {
   if(x>=SIDE||y>=SIDE||z>=SIDE)throw runtime_error("address out of bounds");
   return x+SIDE*(y+SIDE*z);
 }
 void step(const Inst &i) {
   if(gas++>=gas_limit)throw runtime_error("gas exhausted");
   if(i.a>=8||i.b>=8||i.c>=8)throw runtime_error("invalid register");
   switch(i.op){
     case MOV:r[i.a]=i.imm;break;
     case ADD:r[i.a]=r[i.b]+r[i.c];break;
     case XOR:r[i.a]=r[i.b]^r[i.c];break;
     case LOAD:if(r[i.b]>=CELLS)throw runtime_error("load out of bounds");r[i.a]=mem[r[i.b]];break;
     case STORE:if(r[i.b]>=CELLS)throw runtime_error("store out of bounds");mem[r[i.b]]=uint8_t(r[i.a]);break;
     case DIFFUSE:{
       uint32_t p=r[i.b];if(p>=CELLS)throw runtime_error("diffuse out of bounds");
       uint32_t x=p%SIDE,y=(p/SIDE)%SIDE,z=p/(SIDE*SIDE);
       auto at=[&](uint32_t xx,uint32_t yy,uint32_t zz){return uint32_t(mem[address(xx,yy,zz)]);};
       uint32_t s=at((x+1)%SIDE,y,z)+at((x+SIDE-1)%SIDE,y,z)+at(x,(y+1)%SIDE,z)+at(x,(y+SIDE-1)%SIDE,z)+at(x,y,(z+1)%SIDE)+at(x,y,(z+SIDE-1)%SIDE);
       r[i.a]=(s+3)/6;break;
     }
     case COMMIT:snapshot=mem;commits++;break;
     case ROLLBACK:mem=snapshot;rollbacks++;break;
     case HALT:halted=true;break;
     default:throw runtime_error("invalid opcode");
   }
 }
 void run(const vector<Inst>& p){if(p.size()>4096)throw runtime_error("program too long");while(!halted&&pc<p.size())step(p[pc++]);}
};
int main(){
 try{
  VM vm;
  vector<Inst> p={{MOV,0,0,0,123},{MOV,1,0,0,17},{STORE,0,1,0,0},{COMMIT,0,0,0,0},{MOV,0,0,0,255},{STORE,0,1,0,0},{ROLLBACK,0,0,0,0},{LOAD,2,1,0,0},{HALT,0,0,0,0}};
  vm.run(p);
  if(vm.r[2]!=123||vm.mem[17]!=123||vm.commits!=1||vm.rollbacks!=1)throw runtime_error("rollback verification failed");
  VM bad;bad.r[0]=VM::CELLS;try{bad.step({LOAD,1,0,0,0});throw runtime_error("bounds test failed");}catch(const out_of_range&){throw;}catch(const runtime_error&e){if(string(e.what())!="load out of bounds")throw;}
  VM gas;gas.gas_limit=1;gas.step({MOV,0,0,0,1});try{gas.step({MOV,0,0,0,2});throw runtime_error("gas test failed");}catch(const runtime_error&e){if(string(e.what())!="gas exhausted")throw;}
  cout<<"virtual_container=PASS cells="<<VM::CELLS<<" gas="<<vm.gas<<" commits="<<vm.commits<<" rollbacks="<<vm.rollbacks<<" memory_bytes="<<vm.mem.size()<<"\n";
 }catch(const exception&e){cerr<<e.what()<<"\n";return 1;}
}
