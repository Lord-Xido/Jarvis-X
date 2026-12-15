#pragma once
#include <map>
#include <set>
// Sparse background + deviations over the full logical 10^6 torus. 0-default is initial state.
struct Sparse{
 U background=0;std::map<W,U> cells;
 U get(W m) const{auto it=cells.find(m);return it==cells.end()?background:it->second;}
 void set(W m,U v){if(v==background)cells.erase(m);else{require(cells.size()<1000000||cells.count(m),"sparse quota");cells[m]=v;}}
};
std::array<W,7> neighbours(W m){auto a=unmorton(m);W x=a[0],y=a[1],z=a[2];return {m,morton((x+1)%VIRTUAL_N,y,z),morton((x+VIRTUAL_N-1)%VIRTUAL_N,y,z),morton(x,(y+1)%VIRTUAL_N,z),morton(x,(y+VIRTUAL_N-1)%VIRTUAL_N,z),morton(x,y,(z+1)%VIRTUAL_N),morton(x,y,(z+VIRTUAL_N-1)%VIRTUAL_N)};}
Sparse sparse_step(const Sparse& s,const Poly& p){Sparse o;Input uniform{};uniform.fill(s.background);o.background=fused(p,uniform);std::set<W> frontier;for(auto [m,v]:s.cells)for(W n:neighbours(m)){frontier.insert(n);require(frontier.size()<=1000000,"frontier quota");}for(W m:frontier){auto ns=neighbours(m);Input a{};for(unsigned i=0;i<7;++i)a[i]=s.get(ns[i]);o.set(m,fused(p,a));}return o;}
Bytes sparse_wire(const Sparse& s){Bytes b{'D','M','S','1'};put(b,s.background,4);put(b,s.cells.size(),8);for(auto [m,v]:s.cells){put(b,m,8);put(b,v,4);}return b;}
Sparse sparse_decode(const Bytes& b){Reader r{b};require(r.take(4)==Bytes({'D','M','S','1'}),"sparse magic");Sparse s;s.background=U(r.get(4));auto n=r.get(8);require(n<=1000000&&b.size()==16+n*12,"sparse length");W prior=0;for(W i=0;i<n;++i){W m=r.get(8);auto a=unmorton(m);require((!i||m>prior)&&morton(a[0],a[1],a[2])==m,"sparse order/address");U v=U(r.get(4));require(v!=s.background,"redundant cell");s.set(m,v);prior=m;}return s;}
