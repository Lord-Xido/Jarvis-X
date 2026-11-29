// JARVIS-X Omega3 PDF-ROM tile ISA v2.0. C++17 + zlib + OpenSSL.
#include <array>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <zlib.h>
#include <openssl/evp.h>
using B=std::vector<uint8_t>; using U=uint64_t;
constexpr size_t TILE=4096, NT=32768; constexpr U CAP=U(TILE)*NT;
void need(bool x,const char* s){if(!x)throw std::runtime_error(s);}
struct Hash{std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> p{EVP_MD_CTX_new(),EVP_MD_CTX_free}; Hash(){need(p&&EVP_DigestInit_ex(p.get(),EVP_sha256(),nullptr)==1,"sha init");} void add(const B&b){need(EVP_DigestUpdate(p.get(),b.data(),b.size())==1,"sha update");} B end(){B b(32);unsigned n=0;need(EVP_DigestFinal_ex(p.get(),b.data(),&n)==1&&n==32,"sha final");return b;}};
void put(std::ostream&o,U v,int n){for(int i=0;i<n;++i)o.put(char(v>>(8*i)));need(bool(o),"write");}
U get(std::istream&i,int n){U v=0;for(int j=0;j<n;++j){int c=i.get();need(c!=EOF,"truncated");v|=U(uint8_t(c))<<(8*j);}return v;}
void write(std::ostream&o,const B&b){o.write((const char*)b.data(),b.size());need(bool(o),"write");}
B read(std::istream&i,size_t n){B b(n);if(n)i.read((char*)b.data(),n);need(bool(i),"read");return b;}
uint32_t crc(const B&b){return uint32_t(crc32(0,b.data(),b.size()));}
// Morton tile coordinates, 5 bits per axis; local x bits packed LSB-first.
unsigned morton(unsigned x,unsigned y,unsigned z){need(x<32&&y<32&&z<32,"tile coordinate");unsigned m=0;for(unsigned k=0;k<5;++k){m|=((x>>k)&1)<<(3*k);m|=((y>>k)&1)<<(3*k+1);m|=((z>>k)&1)<<(3*k+2);}return m;}
std::array<unsigned,3> unmorton(unsigned m){need(m<NT,"tile index");std::array<unsigned,3>a{};for(unsigned k=0;k<5;++k)for(unsigned j=0;j<3;++j)a[j]|=((m>>(3*k+j))&1)<<k;return a;}
U bitaddr(unsigned x,unsigned y,unsigned z){need(x<1024&&y<1024&&z<1024,"coordinate");return U(morton(x/32,y/32,z/32))*32768+(z%32)*1024+(y%32)*32+x%32;}
std::array<unsigned,3> unbit(U v){need(v<CAP*8,"bit index");auto a=unmorton(v/32768);unsigned q=v%32768;return {a[0]*32+q%32,a[1]*32+(q/32)%32,a[2]*32+q/1024};}
// Causal 3D predictor within a tile; x is a packed-byte coordinate 0..3.
uint8_t pred(const B&b,size_t i){uint8_t p=0;if(i%4)p^=b[i-1];if((i/4)%32)p^=b[i-4];if(i>=128)p^=b[i-128];return p;}
B shear(const B&b,bool inverse){B r(b.size());for(size_t i=0;i<b.size();++i)r[i]=b[i]^pred(inverse?r:b,i);return r;}
B zip(const B&b,int level){uLongf n=compressBound(b.size());B r(n);need(compress2(r.data(),&n,b.data(),b.size(),level)==Z_OK,"deflate");r.resize(n);return r;}
B unzip(const B&b,size_t n){B r(n);z_stream s{};s.next_in=const_cast<Bytef*>(b.data());s.avail_in=b.size();s.next_out=r.data();s.avail_out=r.size();need(inflateInit(&s)==Z_OK,"inflate init");int rc=inflate(&s,Z_FINISH);bool ok=rc==Z_STREAM_END&&s.total_out==n&&s.total_in==b.size();inflateEnd(&s);need(ok,"invalid deflate");return r;}
struct Packet{unsigned codec; B data;};
B decode(const Packet&p,size_t n){switch(p.codec){case 0:need(p.data.size()==n,"raw length");return p.data;case 1:need(p.data.empty(),"zero length");return B(n,0);case 2:return unzip(p.data,n);case 3:return shear(unzip(p.data,n),true);default:throw std::runtime_error("codec");}}
// v2 profile: fixed 64-bit opcodes, implicit typed tile registers.
constexpr U op(unsigned v){return U(v)<<56;}
constexpr std::array<U,9> ROM={op(1),op(3),op(5),op(6),op(7),op(8),op(10),op(11),op(255)};
struct Result{Packet p;std::array<size_t,5> sizes{};unsigned trial=0;};
Result vm(const B&src,bool fault=false){B r,d;std::vector<Packet> candidates;Result out;bool checked=false,staged=false,commit=false;for(U w:ROM){need((w&0x00FFFFFFFFFFFFFFULL)==0,"reserved bits");switch(w>>56){case 1:need(!src.empty()&&src.size()<=TILE,"tile size");break;case 3:r=shear(src,false);break;case 5: // exact measured policy, no trained ANN claim
candidates={{0,src},{2,zip(src,1)},{2,zip(src,6)},{3,zip(r,1)},{3,zip(r,6)}};for(size_t j=0;j<5;++j)out.sizes[j]=candidates[j].data.size();if(std::all_of(src.begin(),src.end(),[](uint8_t v){return v==0;}))candidates.push_back({1,{}});break;
case 6:for(unsigned j=1;j<candidates.size();++j)if(candidates[j].data.size()<candidates[out.trial].data.size())out.trial=j;out.p=std::move(candidates[out.trial]);break;
case 7:d=decode(out.p,src.size());if(fault)d[0]^=1;break;
case 8:need(d==src,"CTR reject: decode mismatch");checked=true;break;
case 10:need(checked,"stage gate");staged=true;break;
case 11:need(staged&&checked,"commit gate");commit=true;break;
case 255:need(commit,"halt gate");return out;default:throw std::runtime_error("opcode");}}throw std::runtime_error("no halt");}
void encode(const std::string&in,const std::string&out,const std::string&trace){std::ifstream f(in,std::ios::binary|std::ios::ate);need(bool(f),"input");auto end=f.tellg();need(end>=0&&U(end)<=CAP,"capacity");U n=end;f.seekg(0);std::ofstream o(out,std::ios::binary|std::ios::trunc),t(trace);need(bool(o)&&bool(t),"output");o.write("O3PDF002",8);put(o,n,8);put(o,(n+TILE-1)/TILE,4);Hash h; t<<"tile,x,y,z,source,raw,deflate1,deflate6,xor1,xor6,trial,codec,encoded,crc32\n";U total=0;std::array<U,4> counts{};for(unsigned m=0;U(m)*TILE<n;++m){auto b=read(f,std::min<U>(TILE,n-U(m)*TILE));h.add(b);auto r=vm(b);auto a=unmorton(m);put(o,m,4);put(o,r.p.codec,1);put(o,r.p.data.size(),4);put(o,crc(b),4);write(o,r.p.data);total+=r.p.data.size();++counts[r.p.codec];t<<m<<','<<a[0]<<','<<a[1]<<','<<a[2]<<','<<b.size();for(auto s:r.sizes)t<<','<<s;t<<','<<r.trial<<','<<r.p.codec<<','<<r.p.data.size()<<','<<crc(b)<<'\n';}need(f.peek()==EOF,"input changed");write(o,h.end());o.close();t.close();need(bool(o)&&bool(t),"close");std::cout<<"source="<<n<<" payload="<<total<<" tiles="<<(n+TILE-1)/TILE<<" raw="<<counts[0]<<" zero="<<counts[1]<<" deflate="<<counts[2]<<" xor="<<counts[3]<<'\n';}
void restore(const std::string&in,const std::string&out){std::ifstream f(in,std::ios::binary);need(bool(f),"input");auto magic=read(f,8);need(std::string(magic.begin(),magic.end())=="O3PDF002","magic");U n=get(f,8),cnt=get(f,4);need(n<=CAP&&cnt==(n+TILE-1)/TILE,"header");std::ofstream o(out,std::ios::binary|std::ios::trunc);need(bool(o),"output");Hash h;for(U m=0;m<cnt;++m){need(get(f,4)==m,"tile index");unsigned codec=get(f,1);U len=get(f,4),sum=get(f,4);size_t k=std::min<U>(TILE,n-m*TILE);need(len<=k,"packet bounds");auto b=decode({codec,read(f,len)},k);need(crc(b)==sum,"CRC mismatch");h.add(b);write(o,b);}need(read(f,32)==h.end(),"SHA mismatch");need(f.peek()==EOF,"trailing bytes");o.close();need(bool(o),"close");}
void selftest(){for(unsigned m=0;m<NT;++m){auto a=unmorton(m);need(morton(a[0],a[1],a[2])==m,"Morton");}U s=7;for(int i=0;i<1000000;++i){s=s*6364136223846793005ULL+1;auto v=s&((1ULL<<30)-1);auto a=unbit(v);need(bitaddr(a[0],a[1],a[2])==v,"bit address");}need(bitaddr(1023,1023,1023)==CAP*8-1,"last bit");bool caught=false;try{bitaddr(1024,0,0);}catch(...){caught=true;}need(caught,"bounds");B b(TILE);for(unsigned t=0;t<1000;++t){for(size_t i=0;i<b.size();++i)b[i]=uint8_t((i+t)^(i>>3));auto r=vm(b);need(decode(r.p,b.size())==b,"iteration");}caught=false;try{vm(b,true);}catch(...){caught=true;}need(caught,"fault gate");std::cout<<"PASS: 32768 tile addresses, 1000000 bit addresses, 1000 codec iterations, bounds, fault rejection\n";}
int main(int argc,char**argv){std::string tmp,trace_tmp;try{if(argc==2&&std::string(argv[1])=="selftest"){selftest();return 0;}need(argc>=4,"usage: selftest | encode IN OUT TRACE | decode IN OUT");std::string mode=argv[1],in=argv[2],out=argv[3];need(in!=out,"input/output alias");tmp=out+".part";need(tmp!=in,"temporary alias");if(mode=="encode"&&argc==5){std::string trace=argv[4];trace_tmp=trace+".part";need(trace!=in&&trace!=out&&trace_tmp!=in&&trace_tmp!=out&&tmp!=trace&&tmp!=trace_tmp,"trace alias");encode(in,tmp,trace_tmp);need(std::rename(trace_tmp.c_str(),trace.c_str())==0,"trace publish");trace_tmp.clear();}else if(mode=="decode"&&argc==4)restore(in,tmp);else throw std::runtime_error("usage");need(std::rename(tmp.c_str(),out.c_str())==0,"publish");return 0;}catch(const std::exception&e){if(!tmp.empty())std::remove(tmp.c_str());if(!trace_tmp.empty())std::remove(trace_tmp.c_str());std::cerr<<e.what()<<'\n';return 1;}}
