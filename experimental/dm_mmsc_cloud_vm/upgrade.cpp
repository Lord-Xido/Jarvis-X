#define main legacy_selftest
#include "model.cpp"
#undef main
#include "secure.hpp"
#include "sparse.hpp"
#include <cstdlib>
InputBundle demo_input(){InputBundle x{{'D','M','4','0'},Bytes(3072),Bytes(3200)};for(size_t i=0;i<x.rgb.size();++i)x.rgb[i]=uint8_t(i);for(size_t i=0;i<x.pcm.size();++i)x.pcm[i]=uint8_t(i*3);return x;}
unsigned arg(const char* p,unsigned max){std::string s(p);require(!s.empty()&&s.size()<=10&&s.find_first_not_of("0123456789")==std::string::npos,"number");auto n=std::stoull(s);require(n>0&&n<=max,"quota");return unsigned(n);}
int main(int argc,char**argv){try{
 std::string cmd=argc>1?argv[1]:"test";auto p=program();auto x=demo_input();
 if(cmd=="run"||cmd=="crash"||cmd=="inspect"||cmd=="run-input"){
  require(argc==(cmd=="run-input"?7:6),"usage: run|crash|inspect DIR KEYFILE EPOCHS WORKERS; run-input adds INPUTDIR");if(cmd=="run-input"){fs::path in=argv[6];x={readfile(in/"text",65536),readfile(in/"rgb",3072),readfile(in/"pcm",32000)};ingest(x);}unsigned epochs=arg(argv[4],100),workers=arg(argv[5],8);fs::path d=argv[2];require(fs::is_directory(d),"private directory required");struct stat ds{};require(lstat(d.c_str(),&ds)==0&&S_ISDIR(ds.st_mode)&&ds.st_uid==geteuid()&&(ds.st_mode&077)==0,"private directory permissions");Store store(d,loadkey(argv[3]));auto s=store.load(20261215);
  if(cmd!="inspect")for(unsigned i=0;i<epochs;++i){auto before=s;auto u=tick(s,x,p,workers);require(u.committed,u.reason.c_str());store.save(s,before,cmd=="crash");}
  std::cout<<"version="<<s.version<<"\nstate_sha256="<<hex(hash256(encode_state(s)))<<"\n";if(cmd=="run-input"){auto m=synth(s,workers);require(media_id(m)==s.media,"published media identity");fs::path in=argv[6];write_atomic(in,in/"rgba.out",m.rgba);write_atomic(in,in/"pcm.out",m.pcm);std::cout<<"media_sha256="<<hex(s.media)<<"\nx="<<m.x<<"\ny="<<m.y<<"\n";}return 0;
 }
 if(cmd=="faults"){
  Key k{};require(RAND_bytes(k.data(),32)==1,"key");Bytes msg(64,0x3a),plain;std::vector<Bytes> records;for(unsigned i=0;i<1024;++i){msg[0]=uint8_t(i);msg[1]=uint8_t(i>>8);records.push_back(seal(msg,k));require(open_record(records.back(),k,plain)&&plain==msg,"valid auth");}
  auto start=Clock::now();std::mt19937_64 r(20261215);unsigned rejected=0;for(unsigned i=0;i<1000000;++i){auto b=records[i%records.size()];if(i%5==0)b.resize(r()%b.size());else{size_t k=r()%b.size();b[k]^=uint8_t(1u<<(r()%8));}require(!open_record(b,k,plain)&&plain.empty(),"corruption accepted");++rejected;}auto wrong=k;wrong[0]^=1;require(!open_record(records[0],wrong,plain),"wrong key");std::cout<<"authenticated_record_faults_rejected="<<rejected<<"\nseconds="<<std::chrono::duration<double>(Clock::now()-start).count()<<"\n";return 0;
 }
 if(cmd=="render8k"){
  constexpr int w=7680,h=4320;Bytes a(size_t(w)*h*4),b(a.size());
  auto draw=[&](Bytes& img,unsigned workers){auto f=[&](unsigned id){int y0=h*id/workers,y1=h*(id+1)/workers;render(img.data()+size_t(y0)*w*4,w,y1-y0,1600,18400+y0*10,10,10,17);};std::vector<std::future<void>> jobs;for(unsigned i=1;i<workers;++i)jobs.emplace_back(std::async(std::launch::async,f,i));f(0);for(auto& j:jobs)j.get();};
  double serial=time_ms([&]{draw(a,1);}),parallel=time_ms([&]{draw(b,4);});require(a==b,"8K replay");std::cout<<"frame_pixels="<<size_t(w)*h<<"\nframe_bytes="<<a.size()<<"\nserial_ms="<<serial<<"\nparallel_ms="<<parallel<<"\nframes_per_second_equivalent="<<1000/parallel<<"\nrgba_sha256="<<hex(hash256(a))<<"\n8k_replay=PASS\n";return 0;
 }
 if(cmd=="scale"){
  unsigned n=argc>2?arg(argv[2],512):512;require(n>=2,"axis");Grid g(size_t(n)*n*n);std::mt19937_64 r(42);for(auto& a:g)a=U(r());Poly q{42,3,1,1,2,2,5,4};Grid a,b;double t1=time_ms([&]{a=fast_grid(g,n,q,1);}),t4=time_ms([&]{b=fast_grid(g,n,q,4);});require(a==b,"scale replay");size_t plane=size_t(n)*n;auto get=[&](unsigned x,unsigned y,unsigned z){return g[x+size_t(n)*y+plane*z];};for(unsigned i=0;i<100000;++i){unsigned x=r()%n,y=r()%n,z=r()%n;Input v{get(x,y,z),get((x+1)%n,y,z),get((x+n-1)%n,y,z),get(x,(y+1)%n,z),get(x,(y+n-1)%n,z),get(x,y,(z+1)%n),get(x,y,(z+n-1)%n)};require(a[x+size_t(n)*y+plane*z]==fused(q,v),"sample reference");}std::cout<<"axis="<<n<<"\nvoxels="<<a.size()<<"\nserial_ms="<<t1<<"\nparallel_ms="<<t4<<"\nparallel_voxels_s="<<a.size()*1000./t4<<"\nserial_parallel_equal=PASS\nindependent_samples=100000\n";return 0;
 }
 require(cmd=="test","command");require(legacy_selftest()==0,"core test");auto ns=neighbours(morton(0,0,0));require(ns[2]==morton(999999,0,0)&&ns[4]==morton(0,999999,0)&&ns[6]==morton(0,0,999999),"torus wrap");Sparse s;s.set(morton(0,0,0),17);s.set(morton(999999,999999,999999),23);s.set(morton(512345,612345,712345),99);Poly q{19,3,2,1,4,5,6,7};for(int t=0;t<5;++t){auto next=sparse_step(s,q);auto wire=sparse_wire(next);require(sparse_wire(sparse_decode(wire))==wire,"sparse codec");std::set<W> check;for(auto [m,v]:s.cells)for(auto j:neighbours(m))check.insert(j);for(auto m:check){Input a{};auto ns=neighbours(m);for(unsigned i=0;i<7;++i)a[i]=s.get(ns[i]);require(next.get(m)==vm(generate(q,1),a),"sparse reference");}require(next.get(morton(50000,50000,50000))==next.background,"background");s=std::move(next);}std::cout<<"sparse_roundtrip_and_reference=PASS\nsparse_deviations="<<s.cells.size()<<"\nsparse_domain=1000000000000000000\n";
 // Test deterministic native 8K sampled display mapping and serial/parallel full frame.
 return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}}
