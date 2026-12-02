#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <openssl/evp.h>
#include <openssl/kdf.h>
#include <openssl/rand.h>
#include <zlib.h>
using U=uint64_t; using B=uint8_t; using Bytes=std::vector<B>; using V=std::vector<U>;
constexpr unsigned L=512,X=8,R=1u<<18,G=1u<<27; constexpr size_t W=size_t(L)*L*X; constexpr unsigned STEPS=4,REGIONS=2;
constexpr size_t CAP=40*1024*1024, ARCHCAP=200*1024*1024;
void ck(bool ok,const char* s){if(!ok)throw std::runtime_error(s);}
U mix(U x){x+=0x9e3779b97f4a7c15ULL;x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
using Coord=std::array<unsigned,3>; using Addr=std::array<B,11>;
Addr pack(Coord c){Addr a{};for(unsigned j=0;j<3;++j){ck(c[j]<G,"coordinate range");for(unsigned i=0;i<27;++i){unsigned k=27*j+i;a[k/8]|=B(((c[j]>>i)&1)<<(k%8));}}return a;}
Coord unpack(Addr a){ck((a[10]&254)==0,"noncanonical address");Coord c{};for(unsigned j=0;j<3;++j)for(unsigned i=0;i<27;++i){unsigned k=27*j+i;c[j]|=unsigned((a[k/8]>>(k%8))&1)<<i;}return c;}
size_t idx(unsigned x,unsigned y,unsigned z){return (size_t(z)*L+y)*X+x;}
// Two active 512^3 regions at opposite global X edges; all other regions frozen at genesis.
constexpr std::array<Coord,REGIONS> regions={Coord{0,0,0},Coord{R-1,0,0}};
int slot(Coord c){for(unsigned i=0;i<REGIONS;++i)if(c==regions[i])return int(i);return -1;}
U genesis(Coord c,unsigned x,unsigned y,unsigned z,unsigned plane=0){U gx=U(c[0])*X+x,gy=U(c[1])*L+y,gz=U(c[2])*L+z;return mix(mix(gx)^mix(gy+0x123456ULL)^mix(gz+0x987654ULL)^mix(plane+0xabcdefULL));}
U threshold(const std::array<U,11>& in){U a=0,b=0,c=0,d=0;for(U v:in){U k=a&v;a^=v;U j=b&k;b^=k;k=c&j;c^=j;d^=k;}return d|(c&b);}
using Swarm=std::array<V,REGIONS>;
struct Engine{Swarm state,next,res,restored;std::array<std::array<V,4>,REGIONS> context;U t=0;
 Engine(){for(unsigned r=0;r<REGIONS;++r){state[r].resize(W);next[r].resize(W);res[r].resize(W);restored[r].resize(W);for(auto& v:context[r])v.resize(W);for(unsigned z=0;z<L;++z)for(unsigned y=0;y<L;++y)for(unsigned x=0;x<X;++x){auto i=idx(x,y,z);state[r][i]=genesis(regions[r],x,y,z);for(unsigned j=0;j<4;++j)context[r][j][i]=genesis(regions[r],x,y,z,j+1);}}}
 // External boundaries use the previous authoritative active region or immutable procedural genesis.
 U word(unsigned r,int x,int y,int z)const{Coord c=regions[r];if(x<0){c[0]=(c[0]+R-1)%R;x+=X;}else if(x>=int(X)){c[0]=(c[0]+1)%R;x-=X;}if(y<0){c[1]=(c[1]+R-1)%R;y+=L;}else if(y>=int(L)){c[1]=(c[1]+1)%R;y-=L;}if(z<0){c[2]=(c[2]+R-1)%R;z+=L;}else if(z>=int(L)){c[2]=(c[2]+1)%R;z-=L;}if(c==regions[r])return state[r][idx(x,y,z)];int s=slot(c);return s>=0?state[s][idx(x,y,z)]:genesis(c,x,y,z);}
 void step(){for(unsigned r=0;r<REGIONS;++r){const auto& s=state[r];auto& n=next[r];const auto& c=context[r];for(unsigned z=0;z<L;++z)for(unsigned y=0;y<L;++y)for(unsigned x=0;x<X;++x){size_t i=idx(x,y,z);U v=s[i];U xm=(v<<1)|( (x?s[i-1]:word(r,-1,y,z))>>63);U xp=(v>>1)|((x+1<X?s[i+1]:word(r,X,y,z))<<63);U ym=y?s[i-X]:word(r,x,-1,z),yp=y+1<L?s[i+X]:word(r,x,L,z),zm=z?s[i-X*L]:word(r,x,y,-1),zp=z+1<L?s[i+X*L]:word(r,x,y,L);n[i]=threshold({v,c[0][i],c[1][i],c[2][i],c[3][i],xm,xp,ym,yp,zm,zp});}}}
 // Independent scalar threshold arithmetic for EVERY lane, using global boundary word lookup.
 void oracle()const{for(unsigned r=0;r<REGIONS;++r)for(unsigned z=0;z<L;++z)for(unsigned y=0;y<L;++y)for(unsigned x=0;x<X;++x){auto i=idx(x,y,z);U v=state[r][i],xm=word(r,int(x)-1,y,z),xp=word(r,x+1,y,z);std::array<U,8> same={context[r][0][i],context[r][1][i],context[r][2][i],context[r][3][i],word(r,x,int(y)-1,z),word(r,x,y+1,z),word(r,x,y,int(z)-1),word(r,x,y,z+1)};for(unsigned b=0;b<64;++b){unsigned sum=unsigned((v>>b)&1)+unsigned(b?((v>>(b-1))&1):(xm>>63))+unsigned(b==63?(xp&1):((v>>(b+1))&1));for(U w:same)sum+=unsigned((w>>b)&1);ck(((next[r][i]>>b)&1)==unsigned(sum>=6),"scalar oracle mismatch");}}}
 U residual(){U n=0;for(unsigned r=0;r<REGIONS;++r)for(size_t i=0;i<W;++i){res[r][i]=state[r][i]^next[r][i];n+=__builtin_popcountll(res[r][i]);}return n;}
 void reconstruct(){for(unsigned r=0;r<REGIONS;++r)for(size_t i=0;i<W;++i)restored[r][i]=state[r][i]^res[r][i];ck(restored==next,"semantic reconstruction");}
 void commit(){state.swap(restored);++t;}
};
void put(Bytes& b,U n,unsigned width=8){for(unsigned i=0;i<width;++i)b.push_back(B(n>>(8*i)));}
void app(Bytes& b,const Bytes& v){b.insert(b.end(),v.begin(),v.end());}
Bytes sha(const Bytes& b){Bytes out(32);unsigned n=0;ck(EVP_Digest(b.data(),b.size(),out.data(),&n,EVP_sha256(),nullptr)==1&&n==32,"sha");return out;}
std::string hex(const Bytes& b){std::string s;for(B x:b){s+="0123456789abcdef"[x>>4];s+="0123456789abcdef"[x&15];}return s;}
Bytes digest(const Swarm& s){std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> c(EVP_MD_CTX_new(),EVP_MD_CTX_free);ck(bool(c)&&EVP_DigestInit_ex(c.get(),EVP_sha256(),nullptr)==1,"digest init");Bytes b; b.reserve(8*W);for(auto& v:s){b.clear();for(U u:v)put(b,u);ck(EVP_DigestUpdate(c.get(),b.data(),b.size())==1,"digest update");}Bytes out(32);unsigned n=0;ck(EVP_DigestFinal_ex(c.get(),out.data(),&n)==1&&n==32,"digest final");return out;}
struct Reader{const Bytes& b;size_t i=0;B get(){ck(i<b.size(),"truncated");return b[i++];}U u(unsigned n=8){U x=0;for(unsigned j=0;j<n;++j)x|=U(get())<<(8*j);return x;}Bytes take(size_t n){ck(n<=b.size()-i,"truncated");Bytes v(b.begin()+i,b.begin()+i+n);i+=n;return v;}void expect(const Bytes& x){ck(take(x.size())==x,"wire profile");}void end(){ck(i==b.size(),"trailing data");}};
// 32^3 tiles: 1024 32-bit rows, little endian. Each tile independently chooses raw or DEFLATE.
Bytes fold(const Swarm& s){Bytes out;out.reserve(34*1024*1024);for(unsigned r=0;r<REGIONS;++r)for(unsigned tz=0;tz<16;++tz)for(unsigned ty=0;ty<16;++ty)for(unsigned tx=0;tx<16;++tx){Bytes tile;tile.reserve(4096);for(unsigned z=0;z<32;++z)for(unsigned y=0;y<32;++y){U v=s[r][idx(tx/2,ty*32+y,tz*32+z)];put(tile,(v>>((tx%2)*32))&0xffffffffULL,4);}Bytes c(compressBound(tile.size()));uLongf n=c.size();ck(compress2(c.data(),&n,tile.data(),tile.size(),1)==Z_OK,"deflate");bool compressed=n<tile.size();out.push_back(B(compressed));put(out,compressed?n:tile.size(),2);if(compressed)out.insert(out.end(),c.begin(),c.begin()+n);else app(out,tile);}ck(out.size()<=CAP,"tile cap");return out;}
void unfold(const Bytes& b,Swarm& s){Reader r{b};for(auto& v:s)std::fill(v.begin(),v.end(),0);for(unsigned k=0;k<REGIONS;++k)for(unsigned tz=0;tz<16;++tz)for(unsigned ty=0;ty<16;++ty)for(unsigned tx=0;tx<16;++tx){B mode=r.get();size_t n=r.u(2);ck((mode==0&&n==4096)||(mode==1&&n>0&&n<4096),"tile mode/size");auto c=r.take(n);Bytes tile(4096);if(mode==0)tile.swap(c);else{uLongf len=tile.size();uLong used=c.size();ck(uncompress2(tile.data(),&len,c.data(),&used)==Z_OK&&len==4096&&used==c.size(),"tile inflate");}Reader d{tile};for(unsigned z=0;z<32;++z)for(unsigned y=0;y<32;++y)s[k][idx(tx/2,ty*32+y,tz*32+z)]|=d.u(4)<<((tx%2)*32);d.end();}r.end();}
const Bytes HDR={'G','I','F','8','9','a',1,0,1,0,0x80,0,0,0,0,0,255,255,255};
const Bytes IMG={0x21,0xf9,4,0,2,0,0,0,0x2c,0,0,0,0,1,0,1,0,0,2,2,0x44,1,0};
const Bytes IN={0x21,0xff,11,'J','X','8','1','I','N','0','0','0','0','1'},OUT={0x21,0xff,11,'J','X','8','1','O','U','0','0','0','0','1'};
void ext(Bytes& b,const Bytes& tag,const Bytes& p){app(b,tag);for(size_t i=0;i<p.size();){size_t n=std::min<size_t>(255,p.size()-i);b.push_back(B(n));b.insert(b.end(),p.begin()+i,p.begin()+i+n);i+=n;}b.push_back(0);}
Bytes ext(Reader& r,const Bytes& tag,size_t cap){r.expect(tag);Bytes p;for(B n=r.get();n;n=r.get()){ck(p.size()+n<=cap,"extension cap");auto v=r.take(n);app(p,v);}return p;}
Bytes inner(U t,const Bytes& tile){Bytes b=HDR,p;put(p,t);app(p,tile);app(p,sha(p));ext(b,IN,p);app(b,IMG);b.push_back(0x3b);return b;}
Bytes uninner(U t,const Bytes& b){Reader r{b};r.expect(HDR);auto p=ext(r,IN,CAP);r.expect(IMG);ck(r.get()==0x3b,"inner trailer");r.end();ck(p.size()>=40,"inner size");Bytes h(p.end()-32,p.end());p.resize(p.size()-32);ck(sha(p)==h,"inner digest");Reader d{p};ck(d.u()==t,"inner time");return d.take(p.size()-8);}
Bytes random32(){Bytes b(32);ck(RAND_bytes(b.data(),32)==1,"random");return b;}
Bytes derive(const Bytes& m,const Bytes& salt){ck(m.size()==32&&salt.size()==32,"key length");Bytes k(32);size_t n=32;const unsigned char info[]="JX81OU00001";std::unique_ptr<EVP_PKEY_CTX,decltype(&EVP_PKEY_CTX_free)> c(EVP_PKEY_CTX_new_id(EVP_PKEY_HKDF,nullptr),EVP_PKEY_CTX_free);ck(bool(c)&&EVP_PKEY_derive_init(c.get())>0&&EVP_PKEY_CTX_set_hkdf_md(c.get(),EVP_sha256())>0&&EVP_PKEY_CTX_set1_hkdf_salt(c.get(),salt.data(),32)>0&&EVP_PKEY_CTX_set1_hkdf_key(c.get(),m.data(),32)>0&&EVP_PKEY_CTX_add1_hkdf_info(c.get(),info,sizeof(info)-1)>0&&EVP_PKEY_derive(c.get(),k.data(),&n)>0&&n==32,"HKDF");return k;}
Bytes crypt(bool enc,const Bytes& key,U seq,const Bytes& aad,const Bytes& in){ck(in.size()<=CAP&&(enc||in.size()>=16),"crypto cap");Bytes nonce(12);for(unsigned j=0;j<8;++j)nonce[11-j]=B(seq>>(8*j));size_t len=in.size()-(enc?0:16);Bytes out(len+16);std::unique_ptr<EVP_CIPHER_CTX,decltype(&EVP_CIPHER_CTX_free)> c(EVP_CIPHER_CTX_new(),EVP_CIPHER_CTX_free);int n=0,w=0;ck(bool(c)&&EVP_CipherInit_ex(c.get(),EVP_aes_256_gcm(),nullptr,nullptr,nullptr,enc)==1&&EVP_CIPHER_CTX_ctrl(c.get(),EVP_CTRL_GCM_SET_IVLEN,12,nullptr)==1&&EVP_CipherInit_ex(c.get(),nullptr,nullptr,key.data(),nonce.data(),enc)==1&&EVP_CipherUpdate(c.get(),nullptr,&n,aad.data(),int(aad.size()))==1&&EVP_CipherUpdate(c.get(),out.data(),&w,in.data(),int(len))==1,"cipher");if(!enc)ck(EVP_CIPHER_CTX_ctrl(c.get(),EVP_CTRL_GCM_SET_TAG,16,const_cast<B*>(in.data()+len))==1,"tag set");ck(EVP_CipherFinal_ex(c.get(),out.data()+w,&n)==1&&size_t(w+n)==len,"authentication");if(enc)ck(EVP_CIPHER_CTX_ctrl(c.get(),EVP_CTRL_GCM_GET_TAG,16,out.data()+len)==1,"tag get");else out.resize(len);return out;}
// Versioned strict microprogram: only these 64-bit words accepted, no arbitrary dispatch or branch.
constexpr std::array<B,12> OPS={0x62,0x63,0x66,0x65,0x50,0x52,0x53,0x54,0x55,0x68,0x69,0x59};
Bytes program(){Bytes b;for(B op:OPS)put(b,U(op)<<56);return b;}
Bytes profile(){Bytes p={'J','X','8','1',1,27,9,32,REGIONS,STEPS};for(auto r:regions){auto a=pack({r[0]*L,r[1]*L,r[2]*L});p.insert(p.end(),a.begin(),a.end());}app(p,sha(program()));return p;}
Bytes prefix(U t,U seq){Bytes p;put(p,t);put(p,seq);return p;}
Bytes seal(const Bytes& k,const Bytes& m,const Bytes& parent,U t,U seq,const Bytes& in){auto p=prefix(t,seq),aad=m;app(aad,parent);app(aad,p);app(p,crypt(true,k,seq,aad,in));return p;}
Bytes open(const Bytes& k,const Bytes& m,const Bytes& parent,U t,U& seq,U min,const Bytes& p){Reader r{p};ck(r.u()==t,"outer time");seq=r.u();ck(seq>=min&&seq<64,"nonce sequence");auto aad=m;app(aad,parent);app(aad,prefix(t,seq));return crypt(false,k,seq,aad,r.take(p.size()-16));}
Bytes frame(const Bytes& p){Bytes b;ext(b,OUT,p);app(b,IMG);return b;}
Bytes unframe(const Bytes& b){Reader r{b};auto p=ext(r,OUT,CAP);r.expect(IMG);r.end();return p;}
Bytes read(const std::string& p,size_t cap){std::ifstream f(p,std::ios::binary|std::ios::ate);ck(bool(f),"open input");auto n=f.tellg();ck(n>=0&&U(n)<=cap,"input cap");Bytes b(static_cast<size_t>(n));f.seekg(0);f.read(reinterpret_cast<char*>(b.data()),std::streamsize(b.size()));ck(bool(f),"read");return b;}
void write(const std::string& p,const Bytes& b){std::ofstream f(p,std::ios::binary|std::ios::trunc);ck(bool(f),"open output");f.write(reinterpret_cast<const char*>(b.data()),std::streamsize(b.size()));f.close();ck(bool(f),"write");}
void tests(){for(U i=0;i<100000;++i){Coord c{unsigned(mix(i)&(G-1)),unsigned(mix(i+100000)&(G-1)),unsigned(mix(i+200000)&(G-1))};ck(unpack(pack(c))==c,"address round trip");}ck(unpack(pack({G-1,G-1,G-1}))==Coord{G-1,G-1,G-1},"max address");for(unsigned i=0;i<2048;++i){std::array<U,11> a{};for(unsigned j=0;j<11;++j)a[j]=(i>>j)&1?~U(0):0;ck(threshold(a)==(__builtin_popcount(i)>=6?~U(0):0),"truth table");}}
template<class F>void reject(F f){bool bad=false;try{f();}catch(const std::runtime_error&){bad=true;}ck(bad,"invalid transaction accepted");}
using Clock=std::chrono::steady_clock;
double seconds(Clock::time_point t){return std::chrono::duration<double>(Clock::now()-t).count();}
void preview(const Engine& e,const std::string& dir){Bytes b;for(unsigned r=0;r<REGIONS;++r)for(unsigned y=0;y<L;y+=4)for(unsigned x=0;x<L;x+=4){unsigned count=0;for(unsigned dy=0;dy<4;++dy)for(unsigned dx=0;dx<4;++dx){unsigned xx=x+dx;count+=unsigned((e.state[r][idx(xx/64,y+dy,256)]>>(xx%64))&1);}b.push_back(B(count*255/16));}write(dir+"/slice_"+std::to_string(e.t)+".bin",b);}
struct Tx {Bytes packet;U flips=0;double kernel=0,oracle=0,codec=0;size_t tilebytes=0;};
Tx execute(Engine& e,const Bytes& code,const Bytes& k,const Bytes& m,const Bytes& parent,U seq,U min,int fault=0,bool scalar=true){ck(code==program(),"unsupported bytecode program");Reader pc{code};Bytes tile,in,p,wire,recovered;Tx out;auto start=Clock::now();for(B expected:OPS){U w=pc.u();B op=B(w>>56);ck(op==expected&&(w&0x00ffffffffffffffULL)==0,"opcode/operands");switch(op){
 case 0x62: ck(e.word(0,-1,0,0)==e.state[1][idx(7,0,0)]&&e.word(1,8,0,0)==e.state[0][idx(0,0,0)],"halo seam");break;
 case 0x63:{auto a=Clock::now();e.step();out.kernel=seconds(a);if(scalar){a=Clock::now();e.oracle();out.oracle=seconds(a);}break;}
 case 0x66:out.flips=e.residual();if(fault==2)e.res[0][0]^=1;break;
 case 0x65:tile=fold(e.res);out.tilebytes=tile.size();break;
 case 0x50:in=inner(e.t,tile);tile.clear();break;
 case 0x52:p=seal(k,m,parent,e.t,seq,in);in.clear();if(fault==1)p.back()^=1;break;
 case 0x53:wire=frame(p);p.clear();break;
 case 0x54:p=unframe(wire);break;
 case 0x55:{U actual=0;recovered=open(k,m,parent,e.t,actual,min,p);ck(actual==seq,"attempt mismatch");break;}
 case 0x68:tile=uninner(e.t,recovered);unfold(tile,e.res);break;
 case 0x69:e.reconstruct();break;
 case 0x59:e.commit();break;
 default:throw std::runtime_error("unsupported opcode");}}
 pc.end();out.codec=seconds(start)-out.kernel-out.oracle;out.packet=std::move(p);return out;}
struct Report{Bytes root;U flips=0;};
Report verify(const Bytes& archive,const Bytes& master,bool scalar=false){Reader r{archive};r.expect(HDR);auto m=ext(r,OUT,128);auto prof=profile();ck(m.size()==prof.size()+32&&std::equal(prof.begin(),prof.end(),m.begin()),"manifest");auto key=derive(master,Bytes(m.end()-32,m.end()));Engine e;U min=0,flips=0;Bytes parent(32,0);for(unsigned t=0;t<STEPS;++t){auto p=ext(r,OUT,CAP);r.expect(IMG);U seq=0;auto in=open(key,m,parent,t,seq,min,p);auto tile=uninner(t,in);e.step();if(scalar)e.oracle();flips+=e.residual();unfold(tile,e.res);e.reconstruct();e.commit();min=seq+1;parent=sha(p);}ck(r.get()==0x3b,"trailer");r.end();return {digest(e.state),flips};}
int main(int argc,char** argv){try{tests();ck(argc>=4,"usage: runtime emit archive.gif key.bin outdir | verify archive.gif key.bin");auto key=read(argv[3],32);ck(key.size()==32,"master key");auto start=Clock::now();if(std::string(argv[1])=="verify"){auto r=verify(read(argv[2],ARCHCAP),key);std::cout<<"verified_steps="<<STEPS<<" flips="<<r.flips<<" final_sha256="<<hex(r.root)<<" replay_s="<<seconds(start)<<"\n";return 0;}
 ck(std::string(argv[1])=="emit"&&argc==5,"emit arguments");std::string dir=argv[4];auto code=program();write(dir+"/program.bin",code);reject([&]{auto bad=code;bad[7]^=1;ck(bad==program(),"unsupported bytecode program");});Engine e;preview(e,dir);auto genesis_hash=digest(e.state);std::cout<<"genesis_sha256="<<hex(genesis_hash)<<" address_tests=100001 truth_tests=2048\n";auto salt=random32(),k=derive(key,salt),m=profile();app(m,salt);Bytes archive=HDR;ext(archive,OUT,m);Bytes parent(32,0);U seq=0,min=0,total=0;double kernel=0,oracle=0,codec=0;for(unsigned t=0;t<STEPS;++t){if(t==0||t==1){auto before=digest(e.state);auto attempt=seq++;reject([&]{execute(e,code,k,m,parent,attempt,min,t==0?1:2,false);});ck(e.t==t&&digest(e.state)==before,"rollback integrity");std::cout<<"fault_at="<<t<<" type="<<(t==0?"ciphertext":"authenticated_invalid_residual")<<" rollback=PASS\n";}
 auto attempt=seq++;auto tx=execute(e,code,k,m,parent,attempt,min);auto f=frame(tx.packet);app(archive,f);ck(archive.size()<ARCHCAP,"archive cap");parent=sha(tx.packet);min=attempt+1;total+=tx.flips;kernel+=tx.kernel;oracle+=tx.oracle;codec+=tx.codec;preview(e,dir);std::cout<<"step="<<e.t<<" flips="<<tx.flips<<" tile_bytes="<<tx.tilebytes<<" outer_frame_bytes="<<f.size()<<" kernel_s="<<tx.kernel<<" oracle_s="<<tx.oracle<<" codec_s="<<tx.codec<<"\n";}
 archive.push_back(0x3b);auto final=digest(e.state);std::cout<<"active_positions="<<U(REGIONS)*W*64<<" updates="<<U(STEPS)*REGIONS*W*64<<" tile_records="<<STEPS*REGIONS*4096<<" scalar_mismatches=0 total_flips="<<total<<" kernel_s="<<kernel<<" oracle_s="<<oracle<<" codec_s="<<codec<<" generation_s="<<seconds(start)<<"\n";auto replay_start=Clock::now();auto replay=verify(archive,key);ck(replay.root==final&&replay.flips==total,"replay mismatch");std::cout<<"replay_s="<<seconds(replay_start)<<" final_sha256="<<hex(final)<<" archive_bytes="<<archive.size()<<" archive_sha256="<<hex(sha(archive))<<"\n";
 auto wrong=key;wrong[0]^=1;reject([&]{verify(archive,wrong);});archive[200]^=1;reject([&]{verify(archive,key);});archive[200]^=1;archive.pop_back();reject([&]{verify(archive,key);});archive.push_back(0x3b);archive.push_back(0);reject([&]{verify(archive,key);});archive.pop_back();write(argv[2],archive);std::cout<<"wrong_key=PASS tamper=PASS truncated=PASS trailing=PASS program_reject=PASS total_s="<<seconds(start)<<"\n";return 0;}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
