// JARVIS-X Omega^3 -- Vision-ROM C++17 self-reproducing runtime.
// Build: g++ -std=c++17 -O3 vision_quine.cpp -o vision_quine $(pkg-config --cflags --libs poppler-cpp poppler openssl zlib)
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <openssl/sha.h>
#include <zlib.h>
#include <poppler-document.h>
#include <poppler-page.h>
#include <poppler-page-renderer.h>
namespace fs=std::filesystem;
using Bytes=std::vector<uint8_t>;
using Hash=std::array<uint8_t,32>;
constexpr int W=80000,H=45000,T=1024,NX=(W+T-1)/T,NY=(H+T-1)/T;
constexpr uint64_t BITS=uint64_t(W)*H*32;
static const char* skeleton=R"JXQ(// JARVIS-X Omega^3 -- Vision-ROM C++17 self-reproducing runtime.
// Build: g++ -std=c++17 -O3 vision_quine.cpp -o vision_quine $(pkg-config --cflags --libs poppler-cpp poppler openssl zlib)
#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <openssl/sha.h>
#include <zlib.h>
#include <poppler-document.h>
#include <poppler-page.h>
#include <poppler-page-renderer.h>
namespace fs=std::filesystem;
using Bytes=std::vector<uint8_t>;
using Hash=std::array<uint8_t,32>;
constexpr int W=80000,H=45000,T=1024,NX=(W+T-1)/T,NY=(H+T-1)/T;
constexpr uint64_t BITS=uint64_t(W)*H*32;
static const char* skeleton=@@SELF@@;
void require(bool b,const char* e){if(!b)throw std::runtime_error(e);}
Hash sha(const Bytes& a){Hash h{}; SHA256(a.data(),a.size(),h.data()); return h;}
std::string hex(const Hash& h){std::string s;const char* d="0123456789abcdef";for(auto b:h){s+=d[b>>4];s+=d[b&15];}return s;}
Bytes read(const fs::path& p){std::ifstream f(p,std::ios::binary);require(bool(f),"open input failed");return Bytes(std::istreambuf_iterator<char>(f),{});}
void write(const fs::path& p,const Bytes& b){std::ofstream f(p,std::ios::binary);require(bool(f),"open output failed");f.write(reinterpret_cast<const char*>(b.data()),b.size());require(bool(f),"write failed");}
struct Shape{int x,y,z;size_t n()const{return size_t(x)*y*z;}};
// Memory layout: x=channel (or inner source axis), y=column, z=row.
// E=(I+Sx)(I+Sy)(I+Sz) with zero boundary; reverse axis order for D.
Bytes transform(Bytes a,Shape s,bool decode){require(a.size()==s.n(),"shape mismatch");std::array<size_t,3> stride{1,size_t(s.x),size_t(s.x)*s.y};std::array<int,3> dim{s.x,s.y,s.z};for(int k=0;k<3;++k){int ax=decode?2-k:k;auto d=stride[ax];if(decode){for(size_t i=0;i<a.size();++i)if((i/d)%dim[ax])a[i]^=a[i-d];}else{for(size_t i=a.size();i-->0;)if((i/d)%dim[ax])a[i]^=a[i-d];}}return a;}
Bytes deflate(const Bytes& b){uLongf n=compressBound(b.size());Bytes v(n);require(compress2(v.data(),&n,b.data(),b.size(),1)==Z_OK,"compress failed");v.resize(n);return v;}
Bytes inflate_exact(const Bytes& b,size_t n){Bytes v(n);z_stream z{};z.next_in=const_cast<Bytef*>(b.data());z.avail_in=b.size();z.next_out=v.data();z.avail_out=v.size();require(inflateInit(&z)==Z_OK,"inflate init failed");int r=inflate(&z,Z_FINISH);bool ok=r==Z_STREAM_END&&z.total_out==n&&z.avail_in==0;inflateEnd(&z);require(ok,"invalid compressed stream");return v;}
struct Enc{uint8_t mode;Bytes data;Hash digest;};
Enc encode(const Bytes& b,Shape s){require(b.size()==s.n(),"shape mismatch");Enc e{0,b,sha(b)};auto a=deflate(b),c=deflate(transform(b,s,false));if(a.size()<e.data.size()){e.mode=1;e.data=std::move(a);}if(c.size()<e.data.size()){e.mode=2;e.data=std::move(c);}return e;}
Bytes decode(const Enc& e,Shape s){require(e.mode<=2,"unknown mode");Bytes b=e.mode?inflate_exact(e.data,s.n()):e.data;if(e.mode==2)b=transform(std::move(b),s,true);require(b.size()==s.n()&&sha(b)==e.digest,"CTR digest mismatch");return b;}
std::string source(){std::string s=skeleton,mark=std::string(2,'@')+"SELF"+std::string(2,'@');auto i=s.find(mark);require(i!=std::string::npos,"missing quine marker");return s.substr(0,i)+"R"+"\"JXQ("+s+")"+"JXQ"+"\""+s.substr(i+mark.size());}
Bytes quine(){auto s=source();Bytes original(s.begin(),s.end()),out;constexpr size_t N=32*32*32;for(size_t i=0;i<original.size();i+=N){size_t n=std::min(N,original.size()-i);Bytes b(N);std::copy_n(original.begin()+i,n,b.begin());Enc e{2,deflate(transform(b,{32,32,32},false)),sha(b)};auto d=decode(e,{32,32,32});require(d==b,"source tile mismatch");out.insert(out.end(),d.begin(),d.begin()+n);}require(out==original,"quine mismatch");return out;}
struct Tile{int x,y,w,h;};
Tile geom(int tx,int ty){require(tx>=0&&tx<NX&&ty>=0&&ty<NY,"tile out of range");return {tx*T,ty*T,std::min(T,W-tx*T),std::min(T,H-ty*T)};}
uint64_t address(int x,int y,int c,int b){require(x>=0&&x<W&&y>=0&&y<H&&c>=0&&c<4&&b>=0&&b<8,"pixel address out of range");return 32*(uint64_t(y)*W+x)+8*c+b;}
std::array<int,4> inverse(uint64_t a){require(a<BITS,"bit address out of range");uint64_t p=a/32;return {int(p%W),int(p/W),int(a%32/8),int(a%8)};}
void put16(Bytes& b,int v){b.push_back(v&255);b.push_back((v>>8)&255);}
int get16(const Bytes& b,size_t i){return b[i]+256*b[i+1];}
Bytes pack(const Bytes& b,int tx,int ty){auto t=geom(tx,ty);auto e=encode(b,{4,t.w,t.h});Bytes v{'J','X','V','1'};for(int k:{tx,ty,t.w,t.h})put16(v,k);v.push_back(e.mode);v.insert(v.end(),e.digest.begin(),e.digest.end());v.insert(v.end(),e.data.begin(),e.data.end());return v;}
Bytes unpack(const Bytes& v){require(v.size()>=45&&std::string(v.begin(),v.begin()+4)=="JXV1","invalid header");auto t=geom(get16(v,4),get16(v,6));require(t.w==get16(v,8)&&t.h==get16(v,10),"invalid shape");Enc e{v[12],Bytes(v.begin()+45,v.end()),{}};std::copy_n(v.begin()+13,32,e.digest.begin());return decode(e,{4,t.w,t.h});}
struct Vision{std::unique_ptr<poppler::document> doc;std::unique_ptr<poppler::page> page;poppler::page_renderer renderer;double dx,dy;explicit Vision(const std::string& path):doc(poppler::document::load_from_file(path)){require(doc&&!doc->is_locked()&&doc->pages()==1,"expected unlocked single-page PDF");page.reset(doc->create_page(0));require(bool(page),"page missing");auto r=page->page_rect();require(r.width()>0&&r.height()>0&&r.x()==0&&r.y()==0&&page->orientation()==poppler::page::portrait,"expected unrotated zero-origin page");dx=W*72.0/r.width();dy=H*72.0/r.height();renderer.set_image_format(poppler::image::format_rgb24);renderer.set_render_hints(poppler::page_renderer::antialiasing|poppler::page_renderer::text_antialiasing);renderer.set_paper_color(0xffffffff);}
Bytes render(int tx,int ty){auto t=geom(tx,ty);int x=std::max(0,t.x-2),y=std::max(0,t.y-2),w=std::min(W,t.x+t.w+2)-x,h=std::min(H,t.y+t.h+2)-y;auto im=renderer.render_page(page.get(),dx,dy,x,y,w,h);require(im.is_valid()&&im.width()==w&&im.height()==h&&im.format()==poppler::image::format_rgb24,"raster coverage failed");Bytes a(size_t(t.w)*t.h*4);auto p=reinterpret_cast<const uint8_t*>(im.const_data());for(int j=0;j<t.h;++j)for(int i=0;i<t.w;++i){auto src=p+size_t(j+t.y-y)*im.bytes_per_row()+3*(i+t.x-x);auto dst=a.data()+4*(size_t(j)*t.w+i);std::copy_n(src,3,dst);dst[3]=255;}return a;}};
int luma(const Bytes& p,size_t i){return (77*p[i]+150*p[i+1]+29*p[i+2]+128)>>8;}
int edge(const Bytes& p,Tile t,int x,int y){size_t i=4*(size_t(y)*t.w+x);int l=luma(p,i);return (x+1<t.w?std::abs(l-luma(p,i+4)):0)+(y+1<t.h?std::abs(l-luma(p,i+4*t.w)):0);}
void test(){std::mt19937 rng(123);for(int i=0;i<100;++i){uint64_t a=(uint64_t(rng())<<32|rng())%BITS;auto p=inverse(a);require(address(p[0],p[1],p[2],p[3])==a,"address test");}require(address(W-1,H-1,3,7)==BITS-1,"last address");for(Shape s: {Shape{4,31,29},Shape{32,32,32},Shape{4,128,968}}){for(int mode=0;mode<3;++mode){Bytes b(s.n());for(auto& v:b)v=mode==0?uint8_t(rng()):mode==1?42:uint8_t(&v-b.data());require(transform(transform(b,s,false),s,true)==b,"XOR test");auto e=encode(b,s);require(decode(e,s)==b,"codec test");e.digest[0]^=1;bool rejected=false;try{decode(e,s);}catch(...){rejected=true;}require(rejected,"corruption test");}}auto q=quine();std::cout<<"selftest PASS; quine bytes="<<q.size()<<" SHA256="<<hex(sha(q))<<"\n";}
void scan(const std::string& pdf,const fs::path& out,bool full){Vision v(pdf);fs::create_directories(out);std::ofstream manifest(out/"manifest.jsonl");require(bool(manifest),"manifest open failed");uint64_t pixels=0,encoded=0,count=0;std::vector<std::pair<int,int>> list{{0,0},{7,4},{20,12},{38,21},{39,21},{38,22},{60,29},{NX-1,NY-1}};if(full){list.clear();for(int y=0;y<NY;++y)for(int x=0;x<NX;++x)list.emplace_back(x,y);}for(auto [x,y]:list){auto b=v.render(x,y);auto p=pack(b,x,y);require(unpack(p)==b,"CTR rollback: reconstruction failed");uint64_t ls=0,es=0;auto t=geom(x,y);for(int j=0;j<t.h;++j)for(int i=0;i<t.w;++i){ls+=luma(b,4*(size_t(j)*t.w+i));es+=edge(b,t,i,j);}write(out/(std::to_string(x)+"_"+std::to_string(y)+".jxv"),p);pixels+=b.size()/4;encoded+=p.size();++count;manifest<<"{\"tile\":["<<x<<","<<y<<"],\"pixels\":"<<b.size()/4<<",\"mode\":"<<int(p[12])<<",\"encoded_bytes\":"<<p.size()<<",\"luma_sum\":"<<ls<<",\"edge_sum\":"<<es<<",\"sha256\":\""<<hex(sha(b))<<"\"}\n";require(bool(manifest),"manifest write failed");}manifest.close();require(!full||(pixels==uint64_t(W)*H&&count==NX*NY),"full coverage failed");std::cout<<"{\"tiles\":"<<count<<",\"pixels\":"<<pixels<<",\"raw_bytes\":"<<4*pixels<<",\"encoded_bytes\":"<<encoded<<",\"all_exact\":true,\"full_frame\":"<<(full?"true":"false")<<",\"pdf_sha256\":\""<<hex(sha(read(pdf)))<<"\",\"manifest_sha256\":\""<<hex(sha(read(out/"manifest.jsonl")))<<"\"}\n";}
int main(int argc,char** argv){try{std::string cmd=argc>1?argv[1]:"quine";if(cmd=="quine"&&argc<=2){auto b=quine();std::cout.write(reinterpret_cast<const char*>(b.data()),b.size());require(bool(std::cout),"stdout failed");}else if(cmd=="selftest"&&argc==2)test();else if(cmd=="scan"&&(argc==4||argc==5)){require(argc==4||std::string(argv[4])=="--full","invalid scan option");scan(argv[2],argv[3],argc==5);}else if(cmd=="decode"&&argc==4){auto b=unpack(read(argv[2]));write(argv[3],b);}else if(cmd=="pixel"&&argc==5){int x=std::stoi(argv[3]),y=std::stoi(argv[4]);auto a=address(x,y,0,0);Vision v(argv[2]);auto t=geom(x/T,y/T);auto p=v.render(x/T,y/T);size_t i=4*(size_t(y%T)*t.w+x%T);std::cout<<"address="<<a<<" rgba="<<int(p[i])<<","<<int(p[i+1])<<","<<int(p[i+2])<<","<<int(p[i+3])<<" luma="<<luma(p,i)<<" edge="<<edge(p,t,x%T,y%T)<<"\n";}else if(cmd=="address"&&argc==6)std::cout<<address(std::stoi(argv[2]),std::stoi(argv[3]),std::stoi(argv[4]),std::stoi(argv[5]))<<"\n";else if(cmd=="inverse"&&argc==3){auto p=inverse(std::stoull(argv[2]));for(auto i:p)std::cout<<i<<" ";std::cout<<"\n";}else throw std::runtime_error("commands: quine | selftest | scan PDF DIR [--full] | decode TILE RAW | pixel PDF X Y | address X Y C B | inverse A");return 0;}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
)JXQ";
void require(bool b,const char* e){if(!b)throw std::runtime_error(e);}
Hash sha(const Bytes& a){Hash h{}; SHA256(a.data(),a.size(),h.data()); return h;}
std::string hex(const Hash& h){std::string s;const char* d="0123456789abcdef";for(auto b:h){s+=d[b>>4];s+=d[b&15];}return s;}
Bytes read(const fs::path& p){std::ifstream f(p,std::ios::binary);require(bool(f),"open input failed");return Bytes(std::istreambuf_iterator<char>(f),{});}
void write(const fs::path& p,const Bytes& b){std::ofstream f(p,std::ios::binary);require(bool(f),"open output failed");f.write(reinterpret_cast<const char*>(b.data()),b.size());require(bool(f),"write failed");}
struct Shape{int x,y,z;size_t n()const{return size_t(x)*y*z;}};
// Memory layout: x=channel (or inner source axis), y=column, z=row.
// E=(I+Sx)(I+Sy)(I+Sz) with zero boundary; reverse axis order for D.
Bytes transform(Bytes a,Shape s,bool decode){require(a.size()==s.n(),"shape mismatch");std::array<size_t,3> stride{1,size_t(s.x),size_t(s.x)*s.y};std::array<int,3> dim{s.x,s.y,s.z};for(int k=0;k<3;++k){int ax=decode?2-k:k;auto d=stride[ax];if(decode){for(size_t i=0;i<a.size();++i)if((i/d)%dim[ax])a[i]^=a[i-d];}else{for(size_t i=a.size();i-->0;)if((i/d)%dim[ax])a[i]^=a[i-d];}}return a;}
Bytes deflate(const Bytes& b){uLongf n=compressBound(b.size());Bytes v(n);require(compress2(v.data(),&n,b.data(),b.size(),1)==Z_OK,"compress failed");v.resize(n);return v;}
Bytes inflate_exact(const Bytes& b,size_t n){Bytes v(n);z_stream z{};z.next_in=const_cast<Bytef*>(b.data());z.avail_in=b.size();z.next_out=v.data();z.avail_out=v.size();require(inflateInit(&z)==Z_OK,"inflate init failed");int r=inflate(&z,Z_FINISH);bool ok=r==Z_STREAM_END&&z.total_out==n&&z.avail_in==0;inflateEnd(&z);require(ok,"invalid compressed stream");return v;}
struct Enc{uint8_t mode;Bytes data;Hash digest;};
Enc encode(const Bytes& b,Shape s){require(b.size()==s.n(),"shape mismatch");Enc e{0,b,sha(b)};auto a=deflate(b),c=deflate(transform(b,s,false));if(a.size()<e.data.size()){e.mode=1;e.data=std::move(a);}if(c.size()<e.data.size()){e.mode=2;e.data=std::move(c);}return e;}
Bytes decode(const Enc& e,Shape s){require(e.mode<=2,"unknown mode");Bytes b=e.mode?inflate_exact(e.data,s.n()):e.data;if(e.mode==2)b=transform(std::move(b),s,true);require(b.size()==s.n()&&sha(b)==e.digest,"CTR digest mismatch");return b;}
std::string source(){std::string s=skeleton,mark=std::string(2,'@')+"SELF"+std::string(2,'@');auto i=s.find(mark);require(i!=std::string::npos,"missing quine marker");return s.substr(0,i)+"R"+"\"JXQ("+s+")"+"JXQ"+"\""+s.substr(i+mark.size());}
Bytes quine(){auto s=source();Bytes original(s.begin(),s.end()),out;constexpr size_t N=32*32*32;for(size_t i=0;i<original.size();i+=N){size_t n=std::min(N,original.size()-i);Bytes b(N);std::copy_n(original.begin()+i,n,b.begin());Enc e{2,deflate(transform(b,{32,32,32},false)),sha(b)};auto d=decode(e,{32,32,32});require(d==b,"source tile mismatch");out.insert(out.end(),d.begin(),d.begin()+n);}require(out==original,"quine mismatch");return out;}
struct Tile{int x,y,w,h;};
Tile geom(int tx,int ty){require(tx>=0&&tx<NX&&ty>=0&&ty<NY,"tile out of range");return {tx*T,ty*T,std::min(T,W-tx*T),std::min(T,H-ty*T)};}
uint64_t address(int x,int y,int c,int b){require(x>=0&&x<W&&y>=0&&y<H&&c>=0&&c<4&&b>=0&&b<8,"pixel address out of range");return 32*(uint64_t(y)*W+x)+8*c+b;}
std::array<int,4> inverse(uint64_t a){require(a<BITS,"bit address out of range");uint64_t p=a/32;return {int(p%W),int(p/W),int(a%32/8),int(a%8)};}
void put16(Bytes& b,int v){b.push_back(v&255);b.push_back((v>>8)&255);}
int get16(const Bytes& b,size_t i){return b[i]+256*b[i+1];}
Bytes pack(const Bytes& b,int tx,int ty){auto t=geom(tx,ty);auto e=encode(b,{4,t.w,t.h});Bytes v{'J','X','V','1'};for(int k:{tx,ty,t.w,t.h})put16(v,k);v.push_back(e.mode);v.insert(v.end(),e.digest.begin(),e.digest.end());v.insert(v.end(),e.data.begin(),e.data.end());return v;}
Bytes unpack(const Bytes& v){require(v.size()>=45&&std::string(v.begin(),v.begin()+4)=="JXV1","invalid header");auto t=geom(get16(v,4),get16(v,6));require(t.w==get16(v,8)&&t.h==get16(v,10),"invalid shape");Enc e{v[12],Bytes(v.begin()+45,v.end()),{}};std::copy_n(v.begin()+13,32,e.digest.begin());return decode(e,{4,t.w,t.h});}
struct Vision{std::unique_ptr<poppler::document> doc;std::unique_ptr<poppler::page> page;poppler::page_renderer renderer;double dx,dy;explicit Vision(const std::string& path):doc(poppler::document::load_from_file(path)){require(doc&&!doc->is_locked()&&doc->pages()==1,"expected unlocked single-page PDF");page.reset(doc->create_page(0));require(bool(page),"page missing");auto r=page->page_rect();require(r.width()>0&&r.height()>0&&r.x()==0&&r.y()==0&&page->orientation()==poppler::page::portrait,"expected unrotated zero-origin page");dx=W*72.0/r.width();dy=H*72.0/r.height();renderer.set_image_format(poppler::image::format_rgb24);renderer.set_render_hints(poppler::page_renderer::antialiasing|poppler::page_renderer::text_antialiasing);renderer.set_paper_color(0xffffffff);}
Bytes render(int tx,int ty){auto t=geom(tx,ty);int x=std::max(0,t.x-2),y=std::max(0,t.y-2),w=std::min(W,t.x+t.w+2)-x,h=std::min(H,t.y+t.h+2)-y;auto im=renderer.render_page(page.get(),dx,dy,x,y,w,h);require(im.is_valid()&&im.width()==w&&im.height()==h&&im.format()==poppler::image::format_rgb24,"raster coverage failed");Bytes a(size_t(t.w)*t.h*4);auto p=reinterpret_cast<const uint8_t*>(im.const_data());for(int j=0;j<t.h;++j)for(int i=0;i<t.w;++i){auto src=p+size_t(j+t.y-y)*im.bytes_per_row()+3*(i+t.x-x);auto dst=a.data()+4*(size_t(j)*t.w+i);std::copy_n(src,3,dst);dst[3]=255;}return a;}};
int luma(const Bytes& p,size_t i){return (77*p[i]+150*p[i+1]+29*p[i+2]+128)>>8;}
int edge(const Bytes& p,Tile t,int x,int y){size_t i=4*(size_t(y)*t.w+x);int l=luma(p,i);return (x+1<t.w?std::abs(l-luma(p,i+4)):0)+(y+1<t.h?std::abs(l-luma(p,i+4*t.w)):0);}
void test(){std::mt19937 rng(123);for(int i=0;i<100;++i){uint64_t a=(uint64_t(rng())<<32|rng())%BITS;auto p=inverse(a);require(address(p[0],p[1],p[2],p[3])==a,"address test");}require(address(W-1,H-1,3,7)==BITS-1,"last address");for(Shape s: {Shape{4,31,29},Shape{32,32,32},Shape{4,128,968}}){for(int mode=0;mode<3;++mode){Bytes b(s.n());for(auto& v:b)v=mode==0?uint8_t(rng()):mode==1?42:uint8_t(&v-b.data());require(transform(transform(b,s,false),s,true)==b,"XOR test");auto e=encode(b,s);require(decode(e,s)==b,"codec test");e.digest[0]^=1;bool rejected=false;try{decode(e,s);}catch(...){rejected=true;}require(rejected,"corruption test");}}auto q=quine();std::cout<<"selftest PASS; quine bytes="<<q.size()<<" SHA256="<<hex(sha(q))<<"\n";}
void scan(const std::string& pdf,const fs::path& out,bool full){Vision v(pdf);fs::create_directories(out);std::ofstream manifest(out/"manifest.jsonl");require(bool(manifest),"manifest open failed");uint64_t pixels=0,encoded=0,count=0;std::vector<std::pair<int,int>> list{{0,0},{7,4},{20,12},{38,21},{39,21},{38,22},{60,29},{NX-1,NY-1}};if(full){list.clear();for(int y=0;y<NY;++y)for(int x=0;x<NX;++x)list.emplace_back(x,y);}for(auto [x,y]:list){auto b=v.render(x,y);auto p=pack(b,x,y);require(unpack(p)==b,"CTR rollback: reconstruction failed");uint64_t ls=0,es=0;auto t=geom(x,y);for(int j=0;j<t.h;++j)for(int i=0;i<t.w;++i){ls+=luma(b,4*(size_t(j)*t.w+i));es+=edge(b,t,i,j);}write(out/(std::to_string(x)+"_"+std::to_string(y)+".jxv"),p);pixels+=b.size()/4;encoded+=p.size();++count;manifest<<"{\"tile\":["<<x<<","<<y<<"],\"pixels\":"<<b.size()/4<<",\"mode\":"<<int(p[12])<<",\"encoded_bytes\":"<<p.size()<<",\"luma_sum\":"<<ls<<",\"edge_sum\":"<<es<<",\"sha256\":\""<<hex(sha(b))<<"\"}\n";require(bool(manifest),"manifest write failed");}manifest.close();require(!full||(pixels==uint64_t(W)*H&&count==NX*NY),"full coverage failed");std::cout<<"{\"tiles\":"<<count<<",\"pixels\":"<<pixels<<",\"raw_bytes\":"<<4*pixels<<",\"encoded_bytes\":"<<encoded<<",\"all_exact\":true,\"full_frame\":"<<(full?"true":"false")<<",\"pdf_sha256\":\""<<hex(sha(read(pdf)))<<"\",\"manifest_sha256\":\""<<hex(sha(read(out/"manifest.jsonl")))<<"\"}\n";}
int main(int argc,char** argv){try{std::string cmd=argc>1?argv[1]:"quine";if(cmd=="quine"&&argc<=2){auto b=quine();std::cout.write(reinterpret_cast<const char*>(b.data()),b.size());require(bool(std::cout),"stdout failed");}else if(cmd=="selftest"&&argc==2)test();else if(cmd=="scan"&&(argc==4||argc==5)){require(argc==4||std::string(argv[4])=="--full","invalid scan option");scan(argv[2],argv[3],argc==5);}else if(cmd=="decode"&&argc==4){auto b=unpack(read(argv[2]));write(argv[3],b);}else if(cmd=="pixel"&&argc==5){int x=std::stoi(argv[3]),y=std::stoi(argv[4]);auto a=address(x,y,0,0);Vision v(argv[2]);auto t=geom(x/T,y/T);auto p=v.render(x/T,y/T);size_t i=4*(size_t(y%T)*t.w+x%T);std::cout<<"address="<<a<<" rgba="<<int(p[i])<<","<<int(p[i+1])<<","<<int(p[i+2])<<","<<int(p[i+3])<<" luma="<<luma(p,i)<<" edge="<<edge(p,t,x%T,y%T)<<"\n";}else if(cmd=="address"&&argc==6)std::cout<<address(std::stoi(argv[2]),std::stoi(argv[3]),std::stoi(argv[4]),std::stoi(argv[5]))<<"\n";else if(cmd=="inverse"&&argc==3){auto p=inverse(std::stoull(argv[2]));for(auto i:p)std::cout<<i<<" ";std::cout<<"\n";}else throw std::runtime_error("commands: quine | selftest | scan PDF DIR [--full] | decode TILE RAW | pixel PDF X Y | address X Y C B | inverse A");return 0;}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
