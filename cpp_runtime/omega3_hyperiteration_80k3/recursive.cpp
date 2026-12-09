#define main raster_main
#include "virtual80k.cpp"
#undef main
#include <openssl/evp.h>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <numeric>
using Bytes=std::vector<uint8_t>; using Hash=std::array<uint8_t,32>;
constexpr U N=80000, VOL=N*N*N;
U addr(U x,U y,U z){if(x>=N||y>=N||z>=N)throw std::out_of_range("voxel");return x+N*y+N*N*z;}
std::array<U,3> xyz(U a){if(a>=VOL)throw std::out_of_range("address");return {a%N,(a/N)%N,a/(N*N)};}
Hash hash(const Bytes& b){Hash h{}; unsigned len=0;require(EVP_Digest(b.data(),b.size(),h.data(),&len,EVP_sha256(),nullptr)==1&&len==32,"hash");return h;}
std::string hexhash(const Hash& h){std::ostringstream s;for(auto x:h)s<<std::hex<<std::setw(2)<<std::setfill('0')<<int(x);return s.str();}
void put(Bytes& b,U v){for(int i=0;i<8;i++)b.push_back((v>>(8*i))&255);}
U get(const Bytes& b,size_t& i){require(i<=b.size()&&b.size()-i>=8,"truncated");U v=0;for(int k=0;k<8;k++)v|=U(b[i++])<<(8*k);return v;}
void add(Bytes& b,const Hash& h){b.insert(b.end(),h.begin(),h.end());}
Hash take(const Bytes& b,size_t& i){require(i<=b.size()&&b.size()-i>=32,"truncated hash");Hash h{};std::copy_n(b.begin()+i,32,h.begin());i+=32;return h;}
Bytes pack(const Bytes& b){Bytes out((b.size()+7)/8);for(size_t i=0;i<b.size();i++){require(b[i]<=1,"bit");out[i/8]|=b[i]<<(i%8);}return out;}
Bytes unpack(const Bytes& b,size_t n){require(b.size()==(n+7)/8,"packed length");if(n%8)require((b.back()>>(n%8))==0,"padding");Bytes out(n);for(size_t i=0;i<n;i++)out[i]=(b[i/8]>>(i%8))&1;return out;}
Bytes xorbytes(const Bytes& a,const Bytes& b){require(a.size()==b.size(),"xor length");Bytes c(a.size());for(size_t i=0;i<a.size();i++)c[i]=a[i]^b[i];return c;}
int base(const Virtual& v,U x,U y,U z){auto c=v.pixel(x,y);U l=(77*U(c[0])+150*U(c[1])+29*U(c[2]))/256;return z*256<N*l;}
struct Rule{int th,bias;};
int neuron(const std::array<int,8>& a,Rule r){int s=2*a[0];for(int k=1;k<7;k++)s+=a[k];s+=r.bias*a[7];return s>=r.th;}
int reference(const std::array<int,8>& a,Rule r){int s=0;for(int k=0;k<8;k++)for(int j=0;j<(k==0?2:k==7?r.bias:1);j++)s+=a[k];return s>=r.th;}
struct Engine{
 const Virtual& v; U l,stride,epoch=0;Bytes b,target;std::vector<std::array<size_t,7>> links;Hash root{},source;Rule rule{4,0};U accepted=0,rejected=0,checks=0;
 Engine(const Virtual& vv,U ll):v(vv),l(ll),stride(ll?N/ll:0),source([&]{Bytes data;put(data,vv.src.w);put(data,vv.src.h);data.insert(data.end(),vv.src.data.begin(),vv.src.data.end());return hash(data);}()){
  require(l>=2&&l<=80&&N%l==0,"side must divide 80000, 2..80");size_t m=l*l*l;b.resize(m);target.resize(m);links.resize(m);std::mt19937_64 rng(20261209);
  for(U z=0;z<l;z++)for(U y=0;y<l;y++)for(U x=0;x<l;x++){auto i=id(x,y,z);target[i]=base(v,x*stride,y*stride,z*stride);b[i]=target[i]^(rng()%8==0);links[i]={i,id((x+1)%l,y,z),id((x+l-1)%l,y,z),id(x,(y+1)%l,z),id(x,(y+l-1)%l,z),id(x,y,(z+1)%l),id(x,y,(z+l-1)%l)};}
  Bytes seed;add(seed,source);put(seed,l);auto p=pack(b);seed.insert(seed.end(),p.begin(),p.end());root=hash(seed);
 }
 size_t id(U x,U y,U z)const{return x+l*(y+l*z);}
 U loss(const Bytes& a)const{U e=0;for(size_t i=0;i<a.size();i++)e+=a[i]!=target[i];return e;}
 std::array<int,8> ports(size_t i)const{std::array<int,8>a{};for(int j=0;j<7;j++)a[j]=b[links[i][j]];a[7]=target[i];return a;}
 Bytes eval(Rule r)const{Bytes c(b.size());for(size_t i=0;i<c.size();i++)c[i]=neuron(ports(i),r);return c;}
 bool verify(const Bytes& c,Rule r,bool fault){for(size_t i=0;i<c.size();i++){auto a=ports(i);int s=2*a[0]+r.bias*a[7];for(int j=1;j<7;j++)s+=a[j];if(c[i]!=reference(a,r))return false;for(int j=0;j<8;j++){int w=j==0?2:j==7?r.bias:1;int pred=c[i]^(s+w*(1-2*a[j])>=r.th);if(fault&&i==0&&j==0)pred^=1;auto q=a;q[j]^=1;int actual=reference(a,r)^reference(q,r);checks++;if(pred!=actual)return false;}}return true;}
 bool step(bool fault=false){Rule best=rule;Bytes c=eval(rule);U e=loss(c);for(int th=3;th<=6;th++)for(int bias=0;bias<=3;bias++){Rule r{th,bias};auto d=eval(r);U f=loss(d);if(f<e){e=f;best=r;c=std::move(d);}}
  auto old=pack(b),next=pack(c),res=xorbytes(old,next);bool ok=verify(c,best,fault)&&unpack(xorbytes(old,res),b.size())==c&&e<=loss(b);if(!ok){rejected++;return false;}
  Bytes rec;add(rec,root);put(rec,epoch+1);put(rec,best.th);put(rec,best.bias);put(rec,e);add(rec,hash(next));add(rec,hash(res));root=hash(rec);b=std::move(c);rule=best;epoch++;accepted++;return true;
 }
 int voxel(U x,U y,U z)const{addr(x,y,z);if(x%stride==0&&y%stride==0&&z%stride==0)return b[id(x/stride,y/stride,z/stride)];return base(v,x,y,z);}
 Bytes checkpoint()const{Bytes out={'J','X','8','0','R','E','C','1'};put(out,l);put(out,epoch);put(out,rule.th);put(out,rule.bias);add(out,source);add(out,root);auto p=pack(b);out.insert(out.end(),p.begin(),p.end());add(out,hash(out));return out;}
 void restore(const Bytes& in){require(in.size()>=136,"short checkpoint");Bytes data(in.begin(),in.end()-32);size_t tail=in.size()-32;require(hash(data)==take(in,tail),"checkpoint digest");require(std::string(in.begin(),in.begin()+8)=="JX80REC1","magic");size_t i=8;require(get(data,i)==l,"side mismatch");U ep=get(data,i),th=get(data,i),bias=get(data,i);require(th>=3&&th<=6&&bias<=3,"rule");require(take(data,i)==source,"source mismatch");auto h=take(data,i);Bytes p(data.begin()+i,data.end());auto state=unpack(p,b.size());b=std::move(state);epoch=ep;rule={int(th),int(bias)};root=h;accepted=rejected=checks=0;}
 Image projection()const{Image out{l,l,Bytes(3*l*l)};for(U y=0;y<l;y++)for(U x=0;x<l;x++){U count=0;for(U z=0;z<l;z++)count+=b[id(x,y,z)];auto rgb=v.pixel(x*stride,y*stride);for(int k=0;k<3;k++)out.data[3*(y*l+x)+k]=uint8_t((U(rgb[k])*count)/l);}return out;}
};
void writefile(const char* name,const Bytes& b){std::ofstream f(name,std::ios::binary);f.write(reinterpret_cast<const char*>(b.data()),b.size());require(bool(f),"write");}
Bytes readfile(const char* name){std::ifstream f(name,std::ios::binary|std::ios::ate);require(bool(f),"open");auto n=f.tellg();require(n>=0&&n<1000000,"file size");Bytes b(static_cast<size_t>(n));f.seekg(0);f.read(reinterpret_cast<char*>(b.data()),b.size());require(bool(f),"read");return b;}
void selftest(const Virtual& v){std::mt19937_64 rng(9);for(int i=0;i<10000;i++){U x=rng()%N,y=rng()%N,z=rng()%N;require(xyz(addr(x,y,z))==std::array<U,3>{x,y,z},"address");}U n=0;for(int mask=0;mask<256;mask++)for(int th=3;th<=6;th++)for(int bias=0;bias<=3;bias++){std::array<int,8>a{};for(int j=0;j<8;j++)a[j]=(mask>>j)&1;Rule r{th,bias};int s=2*a[0]+bias*a[7];for(int j=1;j<7;j++)s+=a[j];require(neuron(a,r)==reference(a,r),"output");for(int j=0;j<8;j++){auto q=a;q[j]^=1;int w=j==0?2:j==7?bias:1;require((neuron(a,r)^(s+w*(1-2*a[j])>=th))==(reference(a,r)^reference(q,r)),"causal");n++;}}
 for(int i=1;i<=512;i++){Bytes a(i),b(i);for(int j=0;j<i;j++){a[j]=rng()%2;b[j]=rng()%2;}require(unpack(xorbytes(xorbytes(pack(a),pack(b)),pack(b)),a.size())==a,"codec");}
 Engine a(v,8),b(v,8);auto old=a.checkpoint();require(!a.step(true)&&a.checkpoint()==old,"rollback");for(int i=0;i<12;i++){U e=a.loss(a.b);require(a.step()&&a.loss(a.b)<=e&&b.step(),"step");}require(a.checkpoint()==b.checkpoint(),"replay");Engine c(v,8);c.restore(a.checkpoint());require(c.step()&&a.step()&&c.checkpoint()==a.checkpoint(),"resume");auto bad=c.checkpoint();bad[50]^=1;bool fail=false;try{c.restore(bad);}catch(...){fail=true;}require(fail,"tamper");std::cout<<"PASS 10000 address round trips; "<<n<<" exhaustive local causal comparisons; 512 codec cases; rollback; replay; resume; corrupt checkpoint rejection\n";}
int original_main(int argc,char** argv){try{require(argc>=3,"usage: recursive source.png test | run SIDE STEPS OUT.bin OUT.png | resume SIDE STEPS IN.bin OUT.bin OUT.png | voxel X Y Z | query SIDE STATE.bin X Y Z");auto im=load(argv[1]);Virtual v(im);std::string cmd=argv[2];if(cmd=="test"&&argc==3){selftest(v);return 0;}if(cmd=="voxel"&&argc==6){U x=number(argv[3]),y=number(argv[4]),z=number(argv[5]);std::cout<<"address="<<addr(x,y,z)<<" procedural_bit="<<base(v,x,y,z)<<"\n";return 0;}if(cmd=="query"&&argc==8){Engine e(v,number(argv[3]));e.restore(readfile(argv[4]));U x=number(argv[5]),y=number(argv[6]),z=number(argv[7]);std::cout<<"address="<<addr(x,y,z)<<" state_bit="<<e.voxel(x,y,z)<<" epoch="<<e.epoch<<"\n";return 0;}bool resume=cmd=="resume";require((cmd=="run"&&argc==7)||(resume&&argc==8),"invalid arguments");U l=number(argv[3]),steps=number(argv[4]);require(steps<=1000000,"step limit");Engine e(v,l);if(resume)e.restore(readfile(argv[5]));U before=e.loss(e.b);auto start=std::chrono::steady_clock::now();for(U t=0;t<steps;t++){if(!e.step()){std::cout<<"candidate rejected; stopped\n";break;}}double sec=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();writefile(argv[resume?6:5],e.checkpoint());save(e.projection(),argv[resume?7:6]);std::cout<<"logical_voxels="<<VOL<<" sampled_voxels="<<e.b.size()<<" stride="<<e.stride<<"\ninitial_error="<<before<<" final_error="<<e.loss(e.b)<<"\naccepted="<<e.accepted<<" rejected="<<e.rejected<<" epoch="<<e.epoch<<" causal_checks="<<e.checks<<" seconds="<<sec<<"\nrule="<<e.rule.th<<","<<e.rule.bias<<"\nreceipt="<<hexhash(e.root)<<"\n";return e.rejected?2:0;}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
