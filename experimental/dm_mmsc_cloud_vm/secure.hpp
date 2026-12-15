#pragma once
#include <openssl/evp.h>
#include <openssl/rand.h>
#include <memory>
#include <filesystem>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
namespace fs=std::filesystem;
using Key=std::array<uint8_t,32>;
using Ctx=std::unique_ptr<EVP_CIPHER_CTX,decltype(&EVP_CIPHER_CTX_free)>;
constexpr size_t MAX_RECORD=16*1024*1024;
Bytes seal(const Bytes& plain,const Key& key){
 require(plain.size()<=MAX_RECORD,"record quota");Bytes head{'D','M','G','1'};put(head,plain.size(),8);head.resize(24);require(RAND_bytes(head.data()+12,12)==1,"entropy");
 Ctx c(EVP_CIPHER_CTX_new(),EVP_CIPHER_CTX_free);require(bool(c),"cipher alloc");int n=0,m=0;Bytes out(plain.size()+16);require(EVP_EncryptInit_ex(c.get(),EVP_aes_256_gcm(),nullptr,nullptr,nullptr)==1 && EVP_EncryptInit_ex(c.get(),nullptr,nullptr,key.data(),head.data()+12)==1 && EVP_EncryptUpdate(c.get(),nullptr,&n,head.data(),24)==1 && EVP_EncryptUpdate(c.get(),out.data(),&n,plain.data(),int(plain.size()))==1 && EVP_EncryptFinal_ex(c.get(),out.data()+n,&m)==1,"encrypt");require(size_t(n+m)==plain.size(),"cipher length");out.resize(plain.size()+16);require(EVP_CIPHER_CTX_ctrl(c.get(),EVP_CTRL_GCM_GET_TAG,16,out.data()+plain.size())==1,"tag");append(head,out);return head;
}
bool open_record(const Bytes& b,const Key& key,Bytes& plain){
 plain.clear();if(b.size()<40||b.size()>MAX_RECORD+40||!std::equal(b.begin(),b.begin()+4,"DMG1"))return false;uint64_t sz=0;for(unsigned i=0;i<8;i++)sz|=uint64_t(b[4+i])<<(i*8);if(sz!=b.size()-40)return false;
 Ctx c(EVP_CIPHER_CTX_new(),EVP_CIPHER_CTX_free);if(!c)return false;Bytes tmp(sz+16);int n=0,m=0;
 if(EVP_DecryptInit_ex(c.get(),EVP_aes_256_gcm(),nullptr,nullptr,nullptr)!=1 || EVP_DecryptInit_ex(c.get(),nullptr,nullptr,key.data(),b.data()+12)!=1 || EVP_DecryptUpdate(c.get(),nullptr,&n,b.data(),24)!=1 || EVP_DecryptUpdate(c.get(),tmp.data(),&n,b.data()+24,int(sz))!=1 || EVP_CIPHER_CTX_ctrl(c.get(),EVP_CTRL_GCM_SET_TAG,16,const_cast<uint8_t*>(b.data()+24+sz))!=1 || EVP_DecryptFinal_ex(c.get(),tmp.data()+n,&m)!=1 || size_t(n+m)!=sz)return false;
 tmp.resize(sz);plain.swap(tmp);return true;
}
struct FD{int v;explicit FD(int x):v(x){require(v>=0,"open fd");}~FD(){close(v);}FD(const FD&)=delete;FD& operator=(const FD&)=delete;};
Bytes readfile(const fs::path& p,size_t limit){FD f(::open(p.c_str(),O_RDONLY|O_NOFOLLOW|O_CLOEXEC));struct stat s{};require(fstat(f.v,&s)==0&&S_ISREG(s.st_mode)&&s.st_size>=0&&uint64_t(s.st_size)<=limit,"file bounds");Bytes b(size_t(s.st_size));size_t off=0;while(off<b.size()){ssize_t n=read(f.v,b.data()+off,b.size()-off);if(n<0&&errno==EINTR)continue;require(n>0,"read");off+=n;}return b;}
Key loadkey(const fs::path& p){struct stat s{};require(lstat(p.c_str(),&s)==0&&S_ISREG(s.st_mode)&&(s.st_mode&077)==0&&s.st_uid==geteuid(),"private key permissions");auto b=readfile(p,32);require(b.size()==32,"key length");Key k{};std::copy(b.begin(),b.end(),k.begin());return k;}
void write_atomic(const fs::path& dir,const fs::path& dest,const Bytes& b,bool simulate=false){
 std::string name=(dir/".pending-XXXXXX").string();std::vector<char> tmp(name.begin(),name.end());tmp.push_back(0);FD f(mkstemp(tmp.data()));
 try{size_t off=0;while(off<b.size()){ssize_t n=write(f.v,b.data()+off,b.size()-off);if(n<0&&errno==EINTR)continue;require(n>0,"write");off+=n;}require(fsync(f.v)==0,"file sync");if(simulate)_exit(77);require(rename(tmp.data(),dest.c_str())==0,"atomic rename");FD d(::open(dir.c_str(),O_DIRECTORY|O_RDONLY|O_CLOEXEC));require(fsync(d.v)==0,"directory sync; commit outcome uncertain, reopen");}catch(...){unlink(tmp.data());throw;}
}
// Single-host local filesystem transaction; all writers must cooperate with flock.
struct Store{
 fs::path dir;Key key;FD lock;
 Store(fs::path d,Key k):dir(std::move(d)),key(k),lock(open((dir/"lock").c_str(),O_CREAT|O_RDWR|O_NOFOLLOW|O_CLOEXEC,0600)){require(flock(lock.v,LOCK_EX)==0,"lock");}
 State load(uint64_t seed){auto p=dir/"state.gcm";if(!fs::exists(p))return initial(seed);Bytes b;require(open_record(readfile(p,MAX_RECORD+40),key,b),"authentication failed");auto s=decode_state(b);require(encode_state(s)==b,"canonical checkpoint");return s;}
 void save(const State& s,const State& previous,bool crash=false){require(s.version==previous.version+1&&s.parent==hash256(encode_state(previous)),"parent/version mismatch");write_atomic(dir,dir/"state.gcm",seal(encode_state(s),key),crash);}
};
