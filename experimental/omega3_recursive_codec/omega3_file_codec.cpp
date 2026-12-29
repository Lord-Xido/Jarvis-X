// JARVIS-X Omega3: bounded reversible sparse 3D file codec (C++17).
// Build: g++ -std=c++17 -O2 omega3_file_codec.cpp -lz -lcrypto -o omega3
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <filesystem>
#include <chrono>
#include <atomic>
#include <limits>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include <openssl/sha.h>
#include <zlib.h>
using B=std::vector<unsigned char>;
constexpr uint64_t A=1000000ULL, LIMIT=A*A*A;
constexpr uint32_t MAXBLOCK=4*1024*1024;
void ok(bool p,const char* s){if(!p)throw std::runtime_error(s);}
void put(std::ostream& o,uint64_t n,int w){for(int i=0;i<w;i++){o.put(char(n>>(8*i)));}ok(bool(o),"write failure");}
uint64_t get(std::istream& i,int w){uint64_t n=0;for(int j=0;j<w;j++){int b=i.get();ok(b!=EOF,"truncated header");n|=uint64_t(b)<<(8*j);}return n;}
void bytes(std::istream& i,B& v){if(!v.empty()){i.read((char*)v.data(),v.size());ok(bool(i),"truncated payload");}}
void emit(std::ostream& o,const B& v){if(!v.empty())o.write((const char*)v.data(),v.size());ok(bool(o),"write failure");}
uint64_t length(const std::string& p){std::ifstream f(p,std::ios::binary|std::ios::ate);ok(bool(f),"open input failed");return uint64_t(f.tellg());}
std::array<unsigned char,32> hash(const std::string& p){std::ifstream f(p,std::ios::binary);ok(bool(f),"open hash input failed");SHA256_CTX c;ok(SHA256_Init(&c)==1,"hash init");B b(65536);while(f){f.read((char*)b.data(),b.size());auto n=f.gcount();if(n)ok(SHA256_Update(&c,b.data(),size_t(n))==1,"hash update");}ok(f.eof(),"hash read failure");std::array<unsigned char,32> h{};ok(SHA256_Final(h.data(),&c)==1,"hash final");return h;}
uint64_t address(uint64_t x,uint64_t y,uint64_t z){ok(x<A&&y<A&&z<A,"coordinate bounds");return x+A*y+A*A*z;}
void geometry(uint64_t i){ok(i<LIMIT,"address bounds");ok(address(i%A,(i/A)%A,i/(A*A))==i,"address mismatch");}
B zip(const B& in,int level){uLongf n=compressBound(in.size());B out(n);ok(compress2(out.data(),&n,in.data(),in.size(),level)==Z_OK,"compress");out.resize(n);return out;}
B unzip(const B& in,uint32_t n){ok(n>0&&n<=MAXBLOCK,"inflate limit");B out(n);uLongf got=n;ok(uncompress(out.data(),&got,in.data(),in.size())==Z_OK&&got==n,"inflate mismatch");return out;}
namespace fs=std::filesystem;
void distinct(const std::string& a,const std::string& b){
 std::error_code ec;auto x=fs::weakly_canonical(fs::absolute(a),ec);ok(!ec,"invalid input path");
 auto y=fs::weakly_canonical(fs::absolute(b),ec);ok(!ec,"invalid output path");
 ok(x!=y,"same input and output");
 if(fs::exists(a,ec)&&fs::exists(b,ec))ok(!fs::equivalent(a,b,ec),"aliased input and output");
 ok(!fs::is_symlink(fs::symlink_status(b,ec)),"output symlink prohibited");
}
struct Staged {
 fs::path path,dest;bool published=false;
 explicit Staged(const std::string& output):dest(output){
  static std::atomic<uint64_t> seq{0};
  auto parent=dest.parent_path();if(parent.empty())parent=".";
  for(int i=0;i<128;i++){
   auto candidate=parent/(dest.filename().string()+".jxstage."+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+"."+std::to_string(seq.fetch_add(1)));
   if(!fs::exists(candidate)){path=candidate;break;}
  }
  ok(!path.empty(),"temporary path unavailable");
 }
 void publish(){
  std::error_code ec;
  fs::rename(path,dest,ec);
  ok(!ec,"atomic rename failed (destination replacement may be unsupported)");
  published=true;
 }
 ~Staged(){if(!published){std::error_code ec;fs::remove(path,ec);}}
};
void encode(const std::string& input,const std::string& output,int iterations,uint32_t block){
 distinct(input,output);ok(iterations>0&&iterations<=1000000,"iteration limit");ok(block>0&&block<=MAXBLOCK,"block limit");
 uint64_t n=length(input);ok(n<=LIMIT,"virtual space exceeded");auto h=hash(input);
 Staged staged(output);std::ifstream in(input,std::ios::binary);std::ofstream out(staged.path,std::ios::binary|std::ios::trunc);ok(bool(in)&&bool(out),"open streams");
 out.write("JX3DC01",7);out.put(0);put(out,1,4);put(out,n,8);put(out,block,4);uint64_t count=n/block+(n%block!=0);put(out,count,8);out.write((char*)h.data(),32);
 uint64_t commits=0,rejects=0;
 for(uint64_t k=0;k<count;k++){
  uint64_t origin=k*uint64_t(block);geometry(origin);uint32_t len=uint32_t(std::min<uint64_t>(block,n-origin));B raw(len);bytes(in,raw);B best=raw;int codec=0;
  for(int t=0;t<iterations;t++){int level=t%10;B candidate=level?zip(raw,level):raw;B decoded=level?unzip(candidate,len):candidate;ok(decoded==raw,"candidate invalid");if(candidate.size()<best.size()){best=std::move(candidate);codec=level?1:0;++commits;}else ++rejects;}
  put(out,origin,8);put(out,len,4);put(out,codec,1);put(out,best.size(),4);emit(out,best);
 }
 out.flush();ok(bool(out),"flush failure");out.close();ok(bool(out),"close failure");staged.publish();std::cerr<<"ENCODE PASS blocks="<<count<<" commits="<<commits<<" rejected="<<rejects<<" iterations="<<iterations<<"\n";
}
struct Header{uint64_t n,count;uint32_t block;std::array<unsigned char,32> h;};
Header head(std::istream& in){char magic[8];in.read(magic,8);ok(bool(in)&&memcmp(magic,"JX3DC01\0",8)==0,"bad magic");ok(get(in,4)==1,"version");Header h{};h.n=get(in,8);h.block=uint32_t(get(in,4));h.count=get(in,8);in.read((char*)h.h.data(),32);ok(bool(in),"truncated digest");ok(h.n<=LIMIT&&h.block>0&&h.block<=MAXBLOCK,"header bounds");ok(h.count==h.n/h.block+(h.n%h.block!=0),"block count");return h;}
B record(std::istream& in,uint64_t origin,uint32_t len){ok(get(in,8)==origin,"origin mismatch");geometry(origin);ok(get(in,4)==len,"raw length");auto codec=get(in,1);auto packed=get(in,4);ok(codec<=1&&packed>0&&packed<=(codec==0?uint64_t(len):uint64_t(compressBound(len))),"packed bounds");if(codec==0)ok(packed==len,"RAW length");B data(static_cast<size_t>(packed));bytes(in,data);return codec?unzip(data,len):data;}
void trailing(std::istream& in){char c;ok(!in.get(c)&&in.eof(),"trailing bytes");}
void decode(const std::string& input,const std::string& output){distinct(input,output);std::ifstream in(input,std::ios::binary);ok(bool(in),"open archive");auto h=head(in);Staged staged(output);std::ofstream out(staged.path,std::ios::binary|std::ios::trunc);ok(bool(out),"open output");for(uint64_t k=0;k<h.count;k++){auto origin=k*uint64_t(h.block);auto len=uint32_t(std::min<uint64_t>(h.block,h.n-origin));emit(out,record(in,origin,len));}trailing(in);out.flush();ok(bool(out),"flush failure");out.close();ok(bool(out),"close failure");ok(hash(staged.path.string())==h.h,"SHA-256 mismatch");staged.publish();std::cerr<<"DECODE PASS bytes="<<h.n<<"\n";}
void verify(const std::string& archive,const std::string& original){std::ifstream in(archive,std::ios::binary),src(original,std::ios::binary);ok(bool(in)&&bool(src),"open verify");auto h=head(in);ok(length(original)==h.n&&hash(original)==h.h,"source integrity");for(uint64_t k=0;k<h.count;k++){auto origin=k*uint64_t(h.block);auto len=uint32_t(std::min<uint64_t>(h.block,h.n-origin));auto b=record(in,origin,len);B raw(len);bytes(src,raw);ok(b==raw,"byte mismatch");}trailing(in);std::cerr<<"VERIFY PASS bytes="<<h.n<<"\n";}
int main(int argc,char** argv){try{ok(argc>=2,"usage: encode input archive [iterations] [block] | decode archive output | verify archive original | selftest");std::string cmd=argv[1];if(cmd=="selftest"){for(uint64_t i : std::array<uint64_t,6>{{0,1,999999,1000000,1000000000000ULL,LIMIT-1}})geometry(i);std::cerr<<"SELFTEST PASS\n";return 0;}ok(argc>=4,"missing paths");if(cmd=="encode")encode(argv[2],argv[3],argc>4?std::stoi(argv[4]):1000,argc>5?uint32_t(std::stoul(argv[5])):65536);else if(cmd=="decode")decode(argv[2],argv[3]);else if(cmd=="verify")verify(argv[2],argv[3]);else throw std::runtime_error("unknown command");return 0;}catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<"\n";return 1;}}
