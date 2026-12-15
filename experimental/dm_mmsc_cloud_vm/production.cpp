#define main inherited_main
#include "model.cpp"
#undef main
#include "secure.hpp"
#include "sparse.hpp"
#include <sqlite3.h>
#include <sys/wait.h>
#include <cstdlib>
#ifdef DM_CUDA
extern bool gpu_eval(const uint32_t*,size_t,const uint32_t*,uint32_t*);
#endif
struct World { State core; Sparse field; };
World genesis(){World w{initial(20261215),{}};w.field.set(morton(0,0,0),17);w.field.set(morton(1,0,0),29);w.field.set(morton(999999,0,0),31);std::fill(w.core.grid.begin(),w.core.grid.end(),0);w.core.grid[0]=17;w.core.grid[1]=29;return w;}
Bytes pack_world(const World& w){auto a=encode_state(w.core),b=sparse_wire(w.field);Bytes out{'D','M','P','1'};put(out,a.size(),8);append(out,a);append(out,b);return out;}
World unpack_world(const Bytes& b){Reader r{b};require(r.take(4)==Bytes({'D','M','P','1'}),"world magic");auto n=r.get(8);require(n==144+4*SIZE+512,"core size");auto a=decode_state(r.take(n));auto s=sparse_decode(r.take(b.size()-r.p));World w{std::move(a),std::move(s)};require(pack_world(w)==b,"world canonical");return w;}
// Remote worker protocol uses private temporary files and an administrator-supplied dispatcher.
struct TempDir{fs::path path;TempDir(){char pattern[]="/tmp/dmshard-XXXXXX";auto p=mkdtemp(pattern);require(p,"temp directory");path=p;}~TempDir(){std::error_code ec;fs::remove_all(path,ec);}};
void remote_eval(const std::vector<U>& inputs,const Poly& p,std::vector<U>& out){
 const char* script=getenv("DM_DISPATCH");require(script&&fs::path(script).is_absolute(),"absolute DM_DISPATCH required");TempDir tmp;auto in=tmp.path/"in",result=tmp.path/"out";Bytes b;put(b,out.size(),4);for(auto x:p)put(b,x,4);for(auto x:inputs)put(b,x,4);write_atomic(tmp.path,in,b);
 auto pid=fork();require(pid>=0,"dispatcher fork");if(!pid){execlp("python3","python3",script,in.c_str(),result.c_str(),(char*)nullptr);_exit(127);}int status=0;pid_t r;do{r=waitpid(pid,&status,0);}while(r<0&&errno==EINTR);require(r==pid&&WIFEXITED(status)&&WEXITSTATUS(status)==0,"remote backend failed");auto raw=readfile(result,out.size()*4);require(raw.size()==out.size()*4,"remote result length");Reader rr{raw};for(auto& x:out)x=U(rr.get(4));
}
// Full logical torus; materialise only deviations and their exact frontier.
Sparse advance(const Sparse& s,const Poly& p,const Code& code,unsigned workers,const std::string& backend){
 std::set<W> keys;for(auto [m,v]:s.cells)for(auto n:neighbours(m)){keys.insert(n);require(keys.size()<=100000,"frontier quota");}
 std::vector<W> ids(keys.begin(),keys.end());std::vector<U> inputs(ids.size()*7),out(ids.size());
 for(size_t i=0;i<ids.size();++i){auto ns=neighbours(ids[i]);for(unsigned j=0;j<7;j++)inputs[7*i+j]=s.get(ns[j]);}
 if(backend=="remote"){remote_eval(inputs,p,out);}
 else if(backend=="cuda"){
#ifdef DM_CUDA
 require(gpu_eval(inputs.data(),ids.size(),p.data(),out.data()),"GPU execution failed");
#else
 throw std::runtime_error("CUDA backend not built");
#endif
 }else{auto job=[&](unsigned k){for(size_t i=k;i<ids.size();i+=workers){Input a{};std::copy_n(inputs.data()+7*i,7,a.begin());out[i]=fused(p,a);}};std::vector<std::future<void>> jobs;for(unsigned k=1;k<workers;k++)jobs.emplace_back(std::async(std::launch::async,job,k));job(0);for(auto& j:jobs)j.get();}
 Input uniform{};uniform.fill(s.background);Sparse next;next.background=vm(code,uniform);require(next.background==fused(p,uniform),"background mismatch");
 for(size_t i=0;i<ids.size();i++){Input a{};auto ns=neighbours(ids[i]);for(unsigned j=0;j<7;j++)a[j]=s.get(ns[j]);require(out[i]==vm(code,a),"frontier differential mismatch");next.set(ids[i],out[i]);}
 require(sparse_wire(next)==sparse_wire(sparse_step(s,p)),"frontier reference mismatch");return next;
}
World evolve_world(const World& old,const InputBundle& input,unsigned workers,const std::string& backend="cpu",bool fault=false){
 require(workers>=1&&workers<=8&&old.core.version<256,"execution quota");World w=old;auto p=program();validate_program(p);w.core.input=ingest(input);w.core.parent=hash256(pack_world(old));w.core.program=hash256(p);w.core.version++;
 auto expanded=generate(propose(w.core),2);auto coeff=normalize(expanded);auto compacted=compact(coeff);require(normalize(compacted)==coeff,"certificate");for(unsigned k=0;k<8;k++){Input a{};if(k)a[k-1]=1;require(vm(expanded,a)==fused(coeff,a)&&vm(compacted,a)==fused(coeff,a),"basis");}
 w.field=advance(old.field,coeff,expanded,workers,backend);
 // Dense view is derived from the persistent sparse field; not a second evolving lattice.
 for(unsigned z=0;z<N;z++)for(unsigned y=0;y<N;y++)for(unsigned x=0;x<N;x++)w.core.grid[idx(x,y,z)]=w.field.get(morton(x,y,z));
 require(jx::step(w.core.ann,int((w.core.input[2]+w.core.grid[0])%4)).committed,"ANN");auto m=synth(w.core,workers),ref=synth(w.core,1);require(m.x==ref.x&&m.y==ref.y&&m.rgba==ref.rgba&&m.pcm==ref.pcm,"media differential");w.core.media=media_id(m);
 auto b=pack_world(w),candidate=b;if(fault)candidate.at(160)^=1;require(candidate==b&&pack_world(unpack_world(candidate))==b,"candidate codec");return w;
}
struct DB{sqlite3* p=nullptr;explicit DB(const std::string& path){int rc=sqlite3_open_v2(path.c_str(),&p,SQLITE_OPEN_READWRITE|SQLITE_OPEN_CREATE,nullptr);if(rc!=SQLITE_OK){if(p)sqlite3_close(p);throw std::runtime_error("database open");}sqlite3_busy_timeout(p,10000);}~DB(){sqlite3_close(p);}void exec(const char* q){require(sqlite3_exec(p,q,nullptr,nullptr,nullptr)==SQLITE_OK,"database operation");}};
struct Stmt{sqlite3_stmt* s=nullptr;Stmt(DB& d,const char* q){require(sqlite3_prepare_v2(d.p,q,-1,&s,nullptr)==SQLITE_OK,"prepare");}~Stmt(){sqlite3_finalize(s);}void text(int i,const std::string& v){require(sqlite3_bind_text(s,i,v.data(),int(v.size()),SQLITE_TRANSIENT)==SQLITE_OK,"bind text");}void num(int i,uint64_t v){require(sqlite3_bind_int64(s,i,v)==SQLITE_OK,"bind integer");}void blob(int i,const Bytes& v){require(sqlite3_bind_blob(s,i,v.data(),int(v.size()),SQLITE_TRANSIENT)==SQLITE_OK,"bind blob");}bool row(){int rc=sqlite3_step(s);require(rc==SQLITE_ROW||rc==SQLITE_DONE,"SQL step");return rc==SQLITE_ROW;}Bytes get(int i){int n=sqlite3_column_bytes(s,i);require(n>0&&size_t(n)<=MAX_RECORD+40,"blob limit");auto p=(const uint8_t*)sqlite3_column_blob(s,i);return Bytes(p,p+n);}uint64_t number(int i){return uint64_t(sqlite3_column_int64(s,i));}};
struct Entry{std::string id;Digest request;World world;};
Bytes entry_wire(const Entry& e){Bytes b{'D','M','J','1'};put(b,e.id.size(),4);append(b,e.id);append(b,e.request);append(b,pack_world(e.world));return b;}
Entry entry_open(const Bytes& b,const Key& k){Bytes plain;require(open_record(b,k,plain),"record authentication");Reader r{plain};require(r.take(4)==Bytes({'D','M','J','1'}),"entry magic");auto n=r.get(4);require(n>0&&n<=64,"id length");auto id=r.take(n);auto h=r.digest();Entry e{std::string(id.begin(),id.end()),h,unpack_world(r.take(plain.size()-r.p))};return e;}
void schema(DB& db){db.exec("PRAGMA journal_mode=DELETE; PRAGMA synchronous=FULL; CREATE TABLE IF NOT EXISTS journal(version INTEGER PRIMARY KEY, id TEXT UNIQUE NOT NULL, record BLOB NOT NULL);");}
void report(const World& w,bool retry){auto m=synth(w.core,1);require(w.core.version==0||media_id(m)==w.core.media,"media identity");std::cout<<"version="<<w.core.version<<"\nstate_sha256="<<hex(hash256(pack_world(w)))<<"\nmedia_sha256="<<hex(w.core.media)<<"\ndeviations="<<w.field.cells.size()<<"\nidempotent_replay="<<(retry?1:0)<<'\n';}
void publish_media(const World& w,const fs::path& in){auto m=synth(w.core,1);require(media_id(m)==w.core.media,"published media");write_atomic(in,in/"rgba.out",m.rgba);write_atomic(in,in/"pcm.out",m.pcm);std::cout<<"x="<<m.x<<"\ny="<<m.y<<"\n";}
World audit(DB& db,const Key& k){World w=genesis();Stmt q(db,"SELECT version,id,record FROM journal ORDER BY version");while(q.row()){auto e=entry_open(q.get(2),k);auto id=(const char*)sqlite3_column_text(q.s,1);require(id&&e.id==id&&q.number(0)==e.world.core.version&&e.world.core.version==w.core.version+1&&e.world.core.parent==hash256(pack_world(w)),"journal chain mismatch");w=std::move(e.world);}return w;}
unsigned number(const char* p,unsigned max){std::string s=p;require(!s.empty()&&s.size()<=10&&s.find_first_not_of("0123456789")==std::string::npos,"numeric input");auto n=std::stoull(s);require(n<=max,"numeric quota");return unsigned(n);}
int main(int argc,char** argv){try{umask(077);require(argc>=4,"usage: production audit DIR KEY | run DIR KEY ID EXPECTED INPUTDIR WORKERS cpu|cuda|remote [fault|crash]");std::string cmd=argv[1];fs::path dir=argv[2];struct stat ds{};require(lstat(dir.c_str(),&ds)==0&&S_ISDIR(ds.st_mode)&&ds.st_uid==geteuid()&&(ds.st_mode&077)==0,"private state directory");auto key=loadkey(argv[3]);DB db((dir/"journal.sqlite").string());schema(db);db.exec("BEGIN IMMEDIATE");
 if(cmd=="audit"){require(argc==4,"audit args");auto w=audit(db,key);db.exec("COMMIT");report(w,false);return 0;}
 require(cmd=="run"&&(argc==9||argc==10),"run args");std::string id=argv[4],backend=argv[8],mode=argc==10?argv[9]:"";require(!id.empty()&&id.size()<=64&&id.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_")==std::string::npos,"request id");require(backend=="cpu"||backend=="cuda"||backend=="remote","backend");require(mode.empty()||mode=="fault"||mode=="crash","test mode");unsigned expected=number(argv[5],256),workers=number(argv[7],8);require(workers>0,"workers");fs::path in=argv[6];InputBundle input{readfile(in/"text",65536),readfile(in/"rgb",3072),readfile(in/"pcm",32000)};Bytes r;append(r,ingest(input));put(r,expected,8);auto req=hash256(r);auto old=audit(db,key);
 {Stmt q(db,"SELECT record FROM journal WHERE id=?");q.text(1,id);if(q.row()){auto e=entry_open(q.get(0),key);require(e.id==id&&e.request==req,"idempotency conflict");db.exec("COMMIT");report(e.world,true);publish_media(e.world,in);return 0;}}
 require(old.core.version==expected,"version conflict");auto next=evolve_world(old,input,workers,backend,mode=="fault");auto sealed=seal(entry_wire({id,req,next}),key);
 {Stmt q(db,"INSERT INTO journal VALUES(?,?,?)");q.num(1,next.core.version);q.text(2,id);q.blob(3,sealed);require(!q.row(),"insert");}if(mode=="crash")_exit(77);db.exec("COMMIT");report(next,false);publish_media(next,in);return 0;
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}}
