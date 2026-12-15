#pragma once
// Contiguous row backend. Fixed unsigned modulo-2^32 arithmetic.
inline Grid fast_grid(const Grid& g,unsigned n,const Poly& p,unsigned workers){
 require(n>=2 && n<=512 && g.size()==size_t(n)*n*n && workers>=1 && workers<=8,"grid bounds");
 Grid out(g.size());const size_t plane=size_t(n)*n;
 auto run=[&](unsigned id){for(size_t row=id;row<plane;row+=workers){
  unsigned z=row/n,y=row%n;size_t off=row*n;
  const U *c=g.data()+off,*yp=g.data()+size_t(z)*plane+size_t((y+1)%n)*n,*ym=g.data()+size_t(z)*plane+size_t((y+n-1)%n)*n,*zp=g.data()+size_t((z+1)%n)*plane+size_t(y)*n,*zm=g.data()+size_t((z+n-1)%n)*plane+size_t(y)*n;
  U* d=out.data()+off;
  auto f=[&](unsigned x,unsigned r,unsigned l){return p[0]+p[1]*c[x]+p[2]*c[r]+p[3]*c[l]+p[4]*yp[x]+p[5]*ym[x]+p[6]*zp[x]+p[7]*zm[x];};
  d[0]=f(0,1,n-1);for(unsigned x=1;x+1<n;++x)d[x]=f(x,x+1,x-1);d[n-1]=f(n-1,0,n-2);
 }};
 std::vector<std::future<void>> jobs;for(unsigned i=1;i<workers;++i)jobs.emplace_back(std::async(std::launch::async,run,i));run(0);for(auto& j:jobs)j.get();return out;
}
