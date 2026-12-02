#include "hyper_swarm.hpp"
#include <openssl/kdf.h>
#include <openssl/rand.h>
#include <limits>
namespace online {
constexpr size_t W=A/8+A, CAP=32*1024*1024;
const Bytes ot={0x21,0xff,11,'J','X','O','N','N','A','T','0','0','0','1'};
const Bytes it={0x21,0xff,11,'J','X','I','N','N','A','T','0','0','0','1'};
const Bytes image={0x21,0xf9,4,0,2,0,0,0,0x2c,0,0,0,0,1,0,1,0,0,2,2,0x44,1,0};
const Bytes profile={'J','X','N','1',0,0,4,0xb0}; // fixed 1200 frames and rule version
Bytes sha(const Bytes& b){Bytes out(32);unsigned n=0;ck(EVP_Digest(b.data(),b.size(),out.data(),&n,EVP_sha256(),nullptr)==1&&n==32,"sha");return out;}
std::string hex(const Bytes& b){std::string s;for(auto x:b){s+="0123456789abcdef"[x>>4];s+="0123456789abcdef"[x&15];}return s;}
Bytes random32(){Bytes b(32);ck(RAND_bytes(b.data(),32)==1,"random");return b;}
Bytes derive(const Bytes& master,const Bytes& salt){ck(master.size()==32&&salt.size()==32,"key/salt width");Bytes key(32);size_t n=32;const unsigned char info[]="JXONNAT0001 AES-256-GCM";
 std::unique_ptr<EVP_PKEY_CTX,decltype(&EVP_PKEY_CTX_free)> c(EVP_PKEY_CTX_new_id(EVP_PKEY_HKDF,nullptr),EVP_PKEY_CTX_free);
 ck(bool(c)&&EVP_PKEY_derive_init(c.get())>0&&EVP_PKEY_CTX_set_hkdf_md(c.get(),EVP_sha256())>0&&EVP_PKEY_CTX_set1_hkdf_salt(c.get(),salt.data(),32)>0&&EVP_PKEY_CTX_set1_hkdf_key(c.get(),master.data(),32)>0&&EVP_PKEY_CTX_add1_hkdf_info(c.get(),info,sizeof(info)-1)>0&&EVP_PKEY_derive(c.get(),key.data(),&n)>0&&n==32,"HKDF");return key;}
Bytes crypt(bool encrypt,const Bytes& key,U seq,const Bytes& aad,const Bytes& input){ck(input.size()<=4096&&aad.size()<=256&&(encrypt||input.size()>=16),"crypto budget");Bytes nonce(12);for(unsigned i=0;i<8;++i)nonce[11-i]=B(seq>>(8*i));
 std::unique_ptr<EVP_CIPHER_CTX,decltype(&EVP_CIPHER_CTX_free)> c(EVP_CIPHER_CTX_new(),EVP_CIPHER_CTX_free);ck(bool(c),"cipher ctx");int mode=encrypt?1:0,n=0,w=0;size_t len=input.size()-(encrypt?0:16);Bytes out(len+16);
 ck(EVP_CipherInit_ex(c.get(),EVP_aes_256_gcm(),nullptr,nullptr,nullptr,mode)==1&&EVP_CIPHER_CTX_ctrl(c.get(),EVP_CTRL_GCM_SET_IVLEN,12,nullptr)==1&&EVP_CipherInit_ex(c.get(),nullptr,nullptr,key.data(),nonce.data(),mode)==1&&EVP_CipherUpdate(c.get(),nullptr,&n,aad.data(),static_cast<int>(aad.size()))==1&&EVP_CipherUpdate(c.get(),out.data(),&w,input.data(),static_cast<int>(len))==1,"cipher update");
 if(!encrypt)ck(EVP_CIPHER_CTX_ctrl(c.get(),EVP_CTRL_GCM_SET_TAG,16,const_cast<B*>(input.data()+len))==1,"set tag");
 ck(EVP_CipherFinal_ex(c.get(),out.data()+w,&n)==1,"authentication");w+=n;ck(static_cast<size_t>(w)==len,"cipher length");if(encrypt)ck(EVP_CIPHER_CTX_ctrl(c.get(),EVP_CTRL_GCM_GET_TAG,16,out.data()+len)==1,"get tag");else out.resize(len);return out;}
void extension(Bytes& g,const Bytes& tag,const Bytes& p){append(g,tag);for(size_t i=0;i<p.size();){auto n=std::min<size_t>(255,p.size()-i);g.push_back(B(n));g.insert(g.end(),p.begin()+i,p.begin()+i+n);i+=n;}g.push_back(0);}
Bytes extension(Reader& r,const Bytes& tag,size_t cap){r.expect(tag);Bytes p;for(B n=r.get();n;n=r.get()){ck(p.size()+n<=cap,"extension cap");while(n--)p.push_back(r.get());}return p;}
void end(Reader& r){r.expect(0x3b);ck(r.i==r.b.size(),"trailing bytes");}
Bytes inner(U t,const Bytes& rec){Bytes p;put(p,t);append(p,rec);append(p,sha(p));Bytes g=hdr;extension(g,it,p);append(g,image);g.push_back(0x3b);return g;}
Bytes uninner(U t,const Bytes& g){Reader r{g};r.expect(hdr);auto p=extension(r,it,W+40);r.expect(image);end(r);ck(p.size()==W+40,"record width");Bytes body(p.begin(),p.end()-32);ck(sha(body)==Bytes(p.end()-32,p.end()),"inner hash");Reader b{body};ck(b.u()==t,"inner index");return Bytes(body.begin()+8,body.end());}
struct Engine{std::vector<State> old,staged;Bytes rec;U t=0,influences=0,toggles=0,di=0,dt=0;bool ready=false;
 Engine(){for(int i=0;i<A;++i){auto c=coord(i);auto id=morton(c[0],c[1],c[2]);ck(unmap(id)==c,"chart");old.push_back(genesis(id));}}
 Bytes stage(){ck(t<T,"finished");ready=false;rec.assign(W,0);staged.clear();di=dt=0;for(int i=0;i<A;++i){if(!t){rec[A/8+i]=old[i].at(0,0)?160:0;continue;}auto q=evolve(old,i);if(q.s.r!=old[i].r){rec[i/8]|=B(1U<<(i%8));++dt;}rec[A/8+i]=q.signal;di+=q.influenced;staged.push_back(std::move(q.s));}ready=true;return rec;}
 void commit(const Bytes& got){ck(ready&&got==rec,"semantic mismatch");if(t){auto restored=old;for(int i=0;i<A;++i){auto& s=restored[i];++s.t;s.dx=(s.dx+17)%N;s.dy=(s.dy+31)%N;s.inv=!s.inv;if(got[i/8]&(1U<<(i%8)))s.toggle(mix(s.t)%N,mix(s.t+1)%N);}ck(restored==staged,"reconstruction mismatch");old.swap(restored);}++t;influences+=di;toggles+=dt;ready=false;}};
Bytes seal(const Bytes& key,const Bytes& m,const Bytes& parent,U t,U seq,const Bytes& rec){Bytes p;put(p,t);put(p,seq);Bytes aad=m;append(aad,parent);append(aad,p);append(p,crypt(true,key,seq,aad,inner(t,rec)));return p;}
Bytes open(const Bytes& key,const Bytes& m,const Bytes& parent,U t,U next,const Bytes& p,U& seq){ck(p.size()>=32,"record size");Reader r{p};ck(r.u()==t,"outer index");seq=r.u();ck(seq>=next&&seq<2*T,"attempt sequence");Bytes aad=m;append(aad,parent);aad.insert(aad.end(),p.begin(),p.begin()+16);return uninner(t,crypt(false,key,seq,aad,Bytes(p.begin()+16,p.end())));}
struct Receipt{Bytes raw;std::string final;U influences=0,toggles=0;};
Receipt verify(const Bytes& g,const Bytes& master){ck(g.size()<=CAP,"file cap");Reader r{g};r.expect(hdr);auto m=extension(r,ot,40);ck(m.size()==40&&Bytes(m.begin(),m.begin()+8)==profile,"manifest");auto key=derive(master,Bytes(m.begin()+8,m.end()));Bytes parent(32,0);U next=0;Engine e;Receipt result;
 for(U t=0;t<T;++t){auto p=extension(r,ot,4096);r.expect(image);U seq=0;auto rec=open(key,m,parent,t,next,p,seq);e.stage();e.commit(rec);append(result.raw,rec);parent=sha(p);next=seq+1;}end(r);result.final=digest(e.old);result.influences=e.influences;result.toggles=e.toggles;return result;}
template<class F> void reject(F f){bool failed=false;try{f();}catch(const std::runtime_error&){failed=true;}ck(failed,"negative test accepted");}
Bytes generate(const Bytes& master,Receipt& result,bool faults){auto salt=random32(),key=derive(master,salt),m=profile;append(m,salt);Bytes g=hdr;extension(g,ot,m);Bytes parent(32,0);U seq=0,next=0;Engine e;
 for(U t=0;t<T;++t){auto rec=e.stage();if(faults&&(t==300||t==600||t==900)){auto before=digest(e.old);Bytes bad=rec;if(t==600)bad[0]^=1;auto p=seal(key,m,parent,t,seq++,bad);if(t==300)p.back()^=1;if(t==900)p[0]^=1;reject([&]{U attempt=0;e.commit(open(key,m,parent,t,next,p,attempt));});ck(e.t==t&&digest(e.old)==before,"rollback");}
  auto p=seal(key,m,parent,t,seq++,rec);Bytes frame;extension(frame,ot,p);append(frame,image);Reader r{frame};auto got=extension(r,ot,4096);r.expect(image);ck(r.i==frame.size(),"frame trailing");U attempt=0;auto recovered=open(key,m,parent,t,next,got,attempt);e.commit(recovered);append(g,frame);append(result.raw,recovered);parent=sha(got);next=attempt+1;}
 g.push_back(0x3b);result.final=digest(e.old);result.influences=e.influences;result.toggles=e.toggles;return g;}
Bytes read(const std::string& path,size_t cap){std::ifstream f(path,std::ios::binary|std::ios::ate);ck(bool(f),"input open");auto n=f.tellg();ck(n>=0&&static_cast<unsigned long long>(n)<=cap,"input budget");Bytes b(static_cast<size_t>(n));f.seekg(0);f.read(reinterpret_cast<char*>(b.data()),static_cast<std::streamsize>(b.size()));ck(bool(f),"read");return b;}
void report(const Receipt& r){std::cout<<"frames="<<T<<" active="<<A<<" transitions="<<U(A)*(T-1)<<" influences="<<r.influences<<" toggles="<<r.toggles<<"\nraw_sha256="<<hex(sha(r.raw))<<"\nfinal_sha256="<<r.final<<'\n';}
void match(const Receipt& r,const Receipt& s){ck(r.raw==s.raw&&r.final==s.final&&r.influences==s.influences&&r.toggles==s.toggles,"replay mismatch");}
void golden(const Receipt& r){ck(hex(sha(r.raw))=="65edefd3f66322630d5cef1b8e7cf379ff0c1703bdd8f5b4695db5b1c11c178b"&&r.final=="89000b71492522666f9b49654ed358b03bd2009757ccf3c026eb8ae5ce682463"&&r.influences==153265&&r.toggles==230811,"legacy trajectory mismatch");}
}
int main(int argc,char** argv){using namespace online;try{auto start=std::chrono::steady_clock::now();if(argc==2&&std::string(argv[1])=="--self-test"){auto key=random32();Receipt a;auto g=generate(key,a,true);auto b=verify(g,key);match(a,b);golden(b);auto wrong=key;wrong[0]^=1;reject([&]{verify(g,wrong);});auto bad=g;bad[200]^=1;reject([&]{verify(bad,key);});bad=g;bad.pop_back();reject([&]{verify(bad,key);});bad=g;bad.push_back(0);reject([&]{verify(bad,key);});report(b);std::cout<<"self-test PASS archive_bytes="<<g.size()<<'\n';}
 else if(argc==4&&std::string(argv[1])=="--emit"){auto key=read(argv[3],32);Receipt a;auto g=generate(key,a,false);auto b=verify(g,key);match(a,b);golden(b);std::ofstream out(argv[2],std::ios::binary|std::ios::trunc);ck(bool(out),"output open");out.write(reinterpret_cast<const char*>(g.data()),static_cast<std::streamsize>(g.size()));out.close();ck(bool(out),"output write");report(b);}
 else if(argc==4&&std::string(argv[1])=="--verify"){auto b=verify(read(argv[2],CAP),read(argv[3],32));golden(b);report(b);}else{std::cerr<<"usage: --self-test | --emit archive.gif key.bin | --verify archive.gif key.bin\n";return 2;}std::cout<<"seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<'\n';return 0;}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
