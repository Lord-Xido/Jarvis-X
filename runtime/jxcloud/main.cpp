#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <algorithm>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
using namespace std;
using Key=array<uint32_t,3>;
Key morton(uint32_t x,uint32_t y,uint32_t z){Key k{};for(int b=0;b<32;b++)for(int d=0;d<3;d++){int j=3*b+d;uint32_t v=d==0?x:d==1?y:z;k[j/32]|=((v>>b)&1u)<<(j%32);}return k;}
array<uint32_t,3> unmorton(Key k){array<uint32_t,3> p{};for(int b=0;b<32;b++)for(int d=0;d<3;d++){int j=3*b+d;p[d]|=((k[j/32]>>(j%32))&1u)<<b;}return p;}
struct VM{
 static constexpr uint32_t PAGE=4096,MAX_PAGES=1024;
 map<Key,array<uint8_t,PAGE>> pages,checkpoint;
 uint64_t revision=0,commits=0,rollbacks=0;mutex mu;
 static pair<Key,uint32_t> locate(uint32_t x,uint32_t y,uint32_t z){Key k=morton(x,y,z);uint32_t off=k[0]&4095u;k[0]&=~4095u;return {k,off};}
 uint8_t get(uint32_t x,uint32_t y,uint32_t z){auto [k,i]=locate(x,y,z);auto it=pages.find(k);return it==pages.end()?0:it->second[i];}
 bool put(uint32_t x,uint32_t y,uint32_t z,uint8_t v){auto [k,i]=locate(x,y,z);auto it=pages.find(k);if(it==pages.end()){if(!v)return true;if(pages.size()>=MAX_PAGES)return false;it=pages.emplace(k,array<uint8_t,PAGE>{}).first;}it->second[i]=v;revision++;return true;}
 uint64_t digest()const{uint64_t h=14695981039346656037ull;for(auto&p:pages){for(auto w:p.first)for(int b=0;b<4;b++){h^=(w>>(8*b))&255;h*=1099511628211ull;}for(uint8_t v:p.second){h^=v;h*=1099511628211ull;}}return h;}
}vm;
bool number(const string&s,const string&key,uint32_t &v){auto p=s.find("\""+key+"\"");if(p==string::npos)return false;p=s.find(':',p);if(p==string::npos)return false;p++;while(p<s.size()&&s[p]==' ')p++;if(p==s.size()||s[p]<'0'||s[p]>'9')return false;uint64_t a=0;while(p<s.size()&&s[p]>='0'&&s[p]<='9'){a=a*10+s[p++]-'0';if(a>UINT32_MAX)return false;}v=uint32_t(a);return true;}
string process(const string&method,const string&path,const string&body,int&code,bool auth){lock_guard<mutex>g(vm.mu);code=200;
 if((path=="/v1/write"||path=="/v1/commit"||path=="/v1/rollback")&&!auth){code=403;return "{\"error\":\"write_auth_required\"}";}
 if(path=="/healthz")return "{\"status\":\"ok\",\"runtime\":\"native-cpp\"}";
 if(path=="/v1/status"){ostringstream s;s<<"{\"engine\":\"JARVIS-X Omega3\",\"version\":\"11.0\",\"logical_axis\":4294967296,\"logical_cells\":\"2^96\",\"allocated_pages\":"<<vm.pages.size()<<",\"max_pages\":"<<VM::MAX_PAGES<<",\"allocated_bytes\":"<<vm.pages.size()*VM::PAGE<<",\"revision\":"<<vm.revision<<",\"commits\":"<<vm.commits<<",\"rollbacks\":"<<vm.rollbacks<<",\"fnv1a64\":\""<<hex<<vm.digest()<<"\"}";return s.str();}
 if(path=="/v1/read"||path=="/v1/write"){if((path=="/v1/read"&&method!="GET"&&method!="POST")||(path=="/v1/write"&&method!="POST")){code=405;return "{\"error\":\"method\"}";}uint32_t x,y,z,v;if(!number(body,"x",x)||!number(body,"y",y)||!number(body,"z",z)){code=400;return "{\"error\":\"coordinates_required\"}";}if(path=="/v1/write"){if(!number(body,"value",v)||v>255){code=400;return "{\"error\":\"byte_required\"}";}if(!vm.put(x,y,z,uint8_t(v))){code=409;return "{\"error\":\"page_quota\"}";}}ostringstream s;s<<"{\"x\":"<<x<<",\"y\":"<<y<<",\"z\":"<<z<<",\"value\":"<<unsigned(vm.get(x,y,z))<<"}";return s.str();}
 if(path=="/v1/commit"&&method=="POST"){vm.checkpoint=vm.pages;vm.commits++;return "{\"committed\":true}";}
 if(path=="/v1/rollback"&&method=="POST"){vm.pages=vm.checkpoint;vm.rollbacks++;vm.revision++;return "{\"rolled_back\":true}";}
 if(path=="/v1/verify"){for(auto&p:vm.pages){auto xyz=unmorton(p.first);if(morton(xyz[0],xyz[1],xyz[2])!=p.first){code=409;return "{\"verified\":false}";}}return "{\"verified\":true,\"scope\":\"allocated_page_address_roundtrip\"}";}
 code=404;return "{\"error\":\"not_found\"}";}
int main(int argc,char**argv){if(argc>1&&string(argv[1])=="--selftest"){for(uint32_t i=0;i<10000;i++){uint32_t x=i*2654435761u,y=i*2246822519u,z=i*3266489917u;if(unmorton(morton(x,y,z))!=array<uint32_t,3>{x,y,z})return 2;}if(!vm.put(UINT32_MAX,0,0,123)||vm.get(UINT32_MAX,0,0)!=123)return 3;vm.checkpoint=vm.pages;vm.put(UINT32_MAX,0,0,42);vm.pages=vm.checkpoint;if(vm.get(UINT32_MAX,0,0)!=123)return 4;cout<<"PASS Morton96=10000 sparse_read_write=PASS rollback=PASS\n";return 0;}
 int port=10000;if(const char*p=getenv("PORT"))port=atoi(p);int fd=socket(AF_INET,SOCK_STREAM,0);if(fd<0)return 1;int one=1;setsockopt(fd,SOL_SOCKET,SO_REUSEADDR,&one,sizeof(one));sockaddr_in addr{};addr.sin_family=AF_INET;addr.sin_port=htons(port);addr.sin_addr.s_addr=INADDR_ANY;if(bind(fd,(sockaddr*)&addr,sizeof(addr))||listen(fd,64))return 1;while(true){int c=accept(fd,nullptr,nullptr);if(c<0)continue;char buf[16384];ssize_t n=recv(c,buf,sizeof(buf)-1,0);if(n<=0){close(c);continue;}buf[n]=0;string req(buf,n);auto e=req.find("\r\n");if(e==string::npos){close(c);continue;}istringstream first(req.substr(0,e));string method,path;first>>method>>path;string body;auto sep=req.find("\r\n\r\n");if(sep!=string::npos)body=req.substr(sep+4);if(method=="GET"){auto q=path.find('?');if(q!=string::npos){string qs=path.substr(q+1);path.resize(q);body="{";istringstream pairs(qs);string pair;bool firstpair=true;while(getline(pairs,pair,'&')){auto eq=pair.find('=');if(eq==string::npos)continue;string key=pair.substr(0,eq),value=pair.substr(eq+1);if(key!="x"&&key!="y"&&key!="z")continue;if(!firstpair)body+=",";firstpair=false;body+="\""+key+"\":"+value;}body+="}";}}const char*secret=getenv("JX_API_TOKEN");bool auth=secret&&strlen(secret)>=24&&req.find(string("X-JX-Token: ")+secret+"\r\n")!=string::npos;int code=200;string data=process(method,path,body,code,auth);ostringstream h;h<<"HTTP/1.1 "<<code<<(code==200?" OK":code==403?" Forbidden":" Error")<<"\r\nContent-Type: application/json\r\nCache-Control: no-store\r\nContent-Length: "<<data.size()<<"\r\nConnection: close\r\n\r\n"<<data;auto out=h.str();send(c,out.data(),out.size(),0);close(c);}}
