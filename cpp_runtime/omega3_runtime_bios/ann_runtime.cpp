#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#include <openssl/sha.h>
using namespace std;
using U=uint8_t; using Prog=vector<int>; using Table=array<U,256>; using Tile=array<U,512>;
constexpr int K=8, H=4, F=32, BUDGET=6000, MAXDEPTH=5;
const array<int,16> probes={0,17,34,51,69,86,103,120,137,154,171,188,205,222,239,240};
const array<string,K> names={"INC","XOR_Y","ADD_Y","ROL","XOR5","AND_Y","SUB_Y","NOT"};
// Interpreter and independent arithmetic oracle use separate implementations.
U step(int op,U a,U y){switch(op){case 0:return (a+1)&15;case 1:return a^y;case 2:return (a+y)&15;case 3:return ((a<<1)|(a>>3))&15;case 4:return a^5;case 5:return a&y;case 6:return (a+16-y)&15;case 7:return a^15;}throw runtime_error("op");}
U run(const Prog&p,int i){U a=i/16,y=i%16;for(int op:p)a=step(op,a,y);return a;}
Table oracle(const Prog&p){Table t{};for(int i=0;i<256;i++){int a=i/16,y=i%16;for(int op:p){int r=0;switch(op){case 0:r=a+1;break;case 1:case 4:case 5:for(int b=0;b<4;b++){int u=(a/(1<<b))%2,v=((op==4?5:y)/(1<<b))%2;r+=(op==5?u*v:(u+v)%2)*(1<<b);}break;case 2:r=a+y;break;case 3:r=2*(a%8)+a/8;break;case 6:r=a-y+16;break;case 7:r=15-a;break;}a=r%16;}t[i]=a;}return t;}
string repr(const Prog&p){string s;for(int a:p){if(!s.empty())s+=' ';s+=names[a];}return s.empty()?"IDENTITY":s;}
string digest(const string&s){unsigned char h[32];SHA256(reinterpret_cast<const unsigned char*>(s.data()),s.size(),h);ostringstream o;for(auto b:h)o<<hex<<setw(2)<<setfill('0')<<int(b);return o.str();}
// Input is a real 4x4x4 binary tensor, 16 observed outputs, four bit planes.
using Input=array<double,64>;
Input input(const Table&t){Input a{};for(int i=0;i<16;i++)for(int z=0;z<4;z++)a[(i%4)+4*(i/4)+16*z]=(t[probes[i]]>>z)&1;return a;}
// Shared 2x2x2 convolution, stride 2, four filters, 2^3 output positions.
// 36 conv params + 264 dense params = 300.
struct ANN{double w[H][8]{},b[H]{},v[K][F]{},c[K]{};mt19937 rng{913};
 ANN(){uniform_real_distribution<double>d(-.25,.25);for(auto &r:w)for(auto &q:r)q=d(rng);for(auto &r:v)for(auto&q:r)q=d(rng);}
 static int ix(int p,int j){return 2*(p%2)+(j%2)+4*(2*((p/2)%2)+((j/2)%2))+16*(2*(p/4)+j/4);}
 array<double,K> forward(const Input&a,array<double,F>&h)const{for(int p=0;p<8;p++)for(int k=0;k<H;k++){double s=b[k];for(int j=0;j<8;j++)s+=w[k][j]*a[ix(p,j)];h[p*H+k]=tanh(s);}array<double,K> q{};for(int k=0;k<K;k++){q[k]=c[k];for(int j=0;j<F;j++)q[k]+=v[k][j]*h[j];}double mx=*max_element(q.begin(),q.end()),sum=0;for(auto&x:q){x=exp(x-mx);sum+=x;}for(auto&x:q)x/=sum;return q;}
 void train(const Input&a,int label){array<double,F>h{},dh{};auto q=forward(a,h);q[label]-=1;constexpr double lr=.025;for(int k=0;k<K;k++){for(int j=0;j<F;j++){dh[j]+=q[k]*v[k][j];v[k][j]-=lr*q[k]*h[j];}c[k]-=lr*q[k];}double dw[H][8]{},db[H]{};for(int p=0;p<8;p++)for(int k=0;k<H;k++){double d=dh[p*H+k]*(1-h[p*H+k]*h[p*H+k]);db[k]+=d;for(int j=0;j<8;j++)dw[k][j]+=d*a[ix(p,j)];}for(int k=0;k<H;k++){b[k]-=lr*db[k];for(int j=0;j<8;j++)w[k][j]-=lr*dw[k][j];}}
 vector<int> order(const Table&t)const{array<double,F>h{};auto q=forward(input(t),h);vector<int> o(K);iota(o.begin(),o.end(),0);stable_sort(o.begin(),o.end(),[&](int a,int b){return q[a]>q[b];});return o;}
};
struct Result{bool ok=false;Prog p;int tested=0,checks=0,cex=0;bool reused=false;};
// Enumerative CEGIS: no candidate is accepted from examples alone.
// Counterexamples refine the example set; prior rejected candidates remain rejected.
Result synth(const Table&t,const vector<Prog>&ops,int depth,int budget){Result r;vector<int> obs(probes.begin(),probes.end());Prog p;set<Prog> seen;
 auto test=[&](bool macro){if(!seen.insert(p).second)return false;if(r.tested>=budget)return false;r.tested++;for(int i:obs)if(run(p,i)!=t[i])return false;r.checks++;for(int i=0;i<256;i++)if(run(p,i)!=t[i]){obs.push_back(i);r.cex++;return false;}r.ok=true;r.p=p;r.reused=macro;return true;};
 if(test(false))return r;
 auto dfs=[&](auto&&self,int left,bool macro)->bool{if(r.tested>=budget)return false;if(left==0)return test(macro);for(auto&o:ops){if(p.size()+o.size()>12)continue;auto n=p.size();p.insert(p.end(),o.begin(),o.end());if(self(self,left-1,macro||o.size()>1))return true;p.resize(n);if(r.tested>=budget)break;}return false;};
 for(int d=1;d<=depth&&!r.ok&&r.tested<budget;d++)dfs(dfs,d,false);return r;}
uint32_t morton(int x,int y,int z){if(x<0||x>=1024||y<0||y>=1024||z<0||z>=1024)throw runtime_error("address");uint32_t a=0;for(int b=0;b<10;b++)a|=((x>>b)&1u)<<(3*b)|((y>>b)&1u)<<(3*b+1)|((z>>b)&1u)<<(3*b+2);return a;}
array<int,3> unmorton(uint32_t a){array<int,3> p{};for(int b=0;b<10;b++)for(int k=0;k<3;k++)p[k]|=((a>>(3*b+k))&1u)<<b;return p;}
Tile transform(Tile t,bool inverse){auto pass=[&](int s){if(!inverse){for(int i=511;i>=0;i--)if((i/s)%8)t[i]^=t[i-s];}else{for(int i=0;i<512;i++)if((i/s)%8)t[i]^=t[i-s];}};if(inverse){pass(64);pass(8);pass(1);}else{pass(1);pass(8);pass(64);}return t;}
struct Store{map<uint32_t,Tile> tiles;string root=string(64,'0');vector<string> records;int committed=0;bool commit(int id,const Table&t,const Prog&p,bool fault=false){for(int i=0;i<256;i++)if(run(p,i)!=t[i])return false;Tile b{};copy(t.begin(),t.end(),b.begin());b[256]=p.size();for(size_t k=0;k<p.size();k++)b[257+k]=p[k];auto enc=transform(b,false);if(fault)enc[0]^=1;if(transform(enc,true)!=b)return false;auto key=morton((id%128)*8,((id/128)%128)*8,0);if(tiles.count(key))return false;string rec=to_string(id)+"|"+to_string(key)+"|"+digest(string(reinterpret_cast<char*>(b.data()),b.size()))+"|"+repr(p);root=digest(root+rec);records.push_back(rec);tiles.emplace(key,enc);committed++;return true;}
 bool audit()const{string h(64,'0');for(auto&r:records)h=digest(h+r);return h==root&&int(tiles.size())==committed;}
};
string emit(const Prog&p){string s="unsigned a=x&15u; y&=15u;";for(int op:p){static const array<string,K> code={"a=(a+1u)&15u;","a^=y;","a=(a+y)&15u;","a=((a<<1)|(a>>3))&15u;","a^=5u;","a&=y;","a=(a+16u-y)&15u;","a^=15u;"};s+=code[op];}return s+"return a;";}
int main(int argc,char**argv){vector<Prog> base;for(int i=0;i<K;i++)base.push_back({i});ANN ann;mt19937 rng(812);set<Prog> trainset;vector<pair<Input,int>> train; // train on length 1-3 only
 for(int n=0;n<1800;n++){Prog p(1+rng()%3);for(auto&x:p)x=rng()%K;trainset.insert(p);train.push_back({input(oracle(p)),p[0]});}
 for(int epoch=0;epoch<18;epoch++){shuffle(train.begin(),train.end(),rng);for(auto &e:train)ann.train(e.first,e.second);}
 vector<Prog> curriculum={{3,1},{2,3},{4,2},{6,4},{0,3},{3,7}};vector<Prog> lib;Store store;int cid=0;for(auto&p:curriculum){auto t=oracle(p);auto r=synth(t,base,2,BUDGET);if(!r.ok||!store.commit(cid++,t,r.p))return 2; auto restored=transform(store.tiles.at(morton(((cid-1)%128)*8,(((cid-1)/128)%128)*8,0)),true);Prog recovered;for(int j=0;j<restored[256];j++)recovered.push_back(restored[257+j]);if(recovered!=r.p)return 9;if(recovered.size()>1&&find(lib.begin(),lib.end(),recovered)==lib.end())lib.push_back(recovered);}
 if(argc>1){if(string(argv[1])!="--solve")return 10;Table t{};for(auto&x:t){int n;if(!(cin>>n)||n<0||n>15){cerr<<"Supply 256 integers in [0,15], x outer/y inner\n";return 11;}x=n;}auto order=ann.order(t);auto ops=lib;stable_sort(ops.begin(),ops.end(),[&](const Prog&a,const Prog&b){return find(order.begin(),order.end(),a[0])<find(order.begin(),order.end(),b[0]);});for(int a:order)ops.push_back({a});auto r=synth(t,ops,MAXDEPTH,BUDGET);cerr<<"verified="<<r.ok<<" candidates="<<r.tested<<" counterexamples="<<r.cex<<"\n";if(!r.ok)return 12;cout<<"unsigned generated(unsigned x,unsigned y){"<<emit(r.p)<<"}\n";return 0;}
 ofstream csv("benchmark.csv");csv<<"task,family,mode,verified,candidates,oracle_checks,counterexamples,macro_used,program\n";ofstream gen("generated.cpp");gen<<"#include <iostream>\n";ofstream truth("expected.txt");vector<Prog> tasks;vector<int> fam;set<Table> unique;for(auto&p:curriculum)unique.insert(oracle(p));
 // Three held-out composition families, lengths 4 and 5, disjoint from training lengths.
 set<Table> training_tables;for(auto &tr:trainset)training_tables.insert(oracle(tr));
 for(int family=0;family<3;family++){int goal=family==0?12:40;int count=0;for(int attempts=0;attempts<10000&&count<goal;attempts++){Prog p;if(family==0){auto a=curriculum[rng()%curriculum.size()],b=curriculum[rng()%curriculum.size()];p=a;p.insert(p.end(),b.begin(),b.end());}else if(family==1){p=curriculum[rng()%curriculum.size()];p.push_back(rng()%K);auto b=curriculum[rng()%curriculum.size()];p.insert(p.end(),b.begin(),b.end());}else{p.resize(5);for(auto&a:p)a=rng()%K;}auto t=oracle(p);if(!unique.insert(t).second)continue;if(training_tables.count(t))continue;tasks.push_back(p);fam.push_back(family);count++;}if(count!=goal){cerr<<"fixture shortage family="<<family<<" count="<<count<<"\n";return 3;}}
 array<long long,4> solved{},tests{},cex{},checks{},reused{};int faultpass=0;vector<int> generated;
 for(int i=0;i<int(tasks.size());i++){auto t=oracle(tasks[i]);auto order=ann.order(t);vector<Prog> neural;for(int a:order)neural.push_back({a});auto enriched=lib;stable_sort(enriched.begin(),enriched.end(),[&](const Prog&a,const Prog&b){return find(order.begin(),order.end(),a[0])<find(order.begin(),order.end(),b[0]);});enriched.insert(enriched.end(),neural.begin(),neural.end());array<Result,4> r={synth(t,base,1,BUDGET),synth(t,base,MAXDEPTH,BUDGET),synth(t,neural,MAXDEPTH,BUDGET),synth(t,enriched,MAXDEPTH,BUDGET)};
 for(int k=0;k<4;k++){auto&a=r[k];solved[k]+=a.ok;tests[k]+=a.tested;cex[k]+=a.cex;checks[k]+=a.checks;reused[k]+=a.reused;csv<<i<<','<<fam[i]<<','<<k<<','<<a.ok<<','<<a.tested<<','<<a.checks<<','<<a.cex<<','<<a.reused<<','<<repr(a.p)<<'\n';}
 if(r[3].ok){auto prev=store.root;auto n=store.tiles.size();if(!store.commit(cid,t,r[3].p,true)&&prev==store.root&&n==store.tiles.size())faultpass++;else return 4;if(!store.commit(cid++,t,r[3].p))return 5;gen<<"unsigned f"<<i<<"(unsigned x,unsigned y){"<<emit(r[3].p)<<"}\n";generated.push_back(i);for(auto x:t)truth<<int(x)<<' ';truth<<'\n';}}
 gen<<"int main(){\n";for(int i:generated)gen<<"for(unsigned x=0;x<16;x++)for(unsigned y=0;y<16;y++)std::cout<<f"<<i<<"(x,y)<<' ';std::cout<<'\\n';\n";gen<<"}\n";
 int addr=0;for(int i=0;i<10000;i++){int x=rng()%1024,y=rng()%1024,z=rng()%1024;if(unmorton(morton(x,y,z))==array<int,3>{x,y,z})addr++;}if(unmorton(morton(1023,1023,1023))!=array<int,3>{1023,1023,1023})return 6;
 ofstream led("receipts.txt");for(auto&r:store.records)led<<r<<'\n';ofstream snapshot("tiles.bin",ios::binary);for(auto&kv:store.tiles){uint32_t a=kv.first;for(int i=0;i<4;i++)snapshot.put(char(a>>(8*i)));snapshot.write(reinterpret_cast<const char*>(kv.second.data()),512);}
 // Audit every stored tile against its receipt payload digest, in addition to the receipt chain.
 int tileaudit=0;for(auto&r:store.records){auto a=r.find('|'),b=r.find('|',a+1),c=r.find('|',b+1);auto key=stoul(r.substr(a+1,b-a-1));auto it=store.tiles.find(key);if(it==store.tiles.end())return 7;auto t=transform(it->second,true);if(digest(string(reinterpret_cast<char*>(t.data()),t.size()))!=r.substr(b+1,c-b-1))return 8;tileaudit++;}
 cout<<"logical_byte_positions="<<(1ULL<<30)<<"\nANN_parameters=300\ntraining_updates="<<train.size()*18<<"\nheldout_tasks="<<tasks.size()<<"\nverified_library_macros="<<lib.size()<<'\n';for(auto&p:lib)cout<<"macro="<<repr(p)<<'\n';for(int k=0;k<4;k++)cout<<"mode="<<k<<" solved="<<solved[k]<<" candidates="<<tests[k]<<" full_checks="<<checks[k]<<" counterexamples="<<cex[k]<<" macro_used="<<reused[k]<<'\n';cout<<"committed="<<store.committed<<" resident_tile_bytes="<<store.tiles.size()*512<<" rollback_tests="<<faultpass<<" address_tests="<<addr<<" tile_audits="<<tileaudit<<" ledger_audit="<<store.audit()<<"\nroot="<<store.root<<"\ngenerated_functions="<<generated.size()<<"\n";return !store.audit();}
