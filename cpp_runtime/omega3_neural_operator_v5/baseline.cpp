#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <openssl/evp.h>
#include <zstd.h>

using B = std::vector<uint8_t>;
using Hash = std::array<uint8_t,32>;
constexpr uint32_t N=1000000, W=7680, H=4320, T=256, C=3;
constexpr uint32_t NX=(W+T-1)/T, NY=(H+T-1)/T;
void req(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
uint64_t addr(uint32_t x,uint32_t y,uint32_t z){
    req(x<N&&y<N&&z<N,"invalid XYZ");
    return (uint64_t(x)<<40)|(uint64_t(y)<<20)|z;
}
std::array<uint32_t,3> xyz(uint64_t a){
    req((a>>60)==0,"invalid address width");
    std::array<uint32_t,3> p{uint32_t(a>>40),uint32_t((a>>20)&0xfffff),uint32_t(a&0xfffff)};
    req(p[0]<N&&p[1]<N&&p[2]<N,"invalid XYZ address"); return p;
}
void write(std::ostream& o,const void* p,size_t n){o.write(static_cast<const char*>(p),n);req(bool(o),"write failed");}
void read(std::istream& i,void* p,size_t n){i.read(static_cast<char*>(p),n);req(bool(i),"truncated input");}
void put(std::ostream& o,uint64_t v,unsigned n){for(unsigned k=0;k<n;++k){uint8_t b=v>>(8*k);write(o,&b,1);}}
uint64_t get(std::istream& i,unsigned n){uint64_t v=0;for(unsigned k=0;k<n;++k){uint8_t b;read(i,&b,1);v|=uint64_t(b)<<(8*k);}return v;}
struct Digest{
    std::unique_ptr<EVP_MD_CTX,decltype(&EVP_MD_CTX_free)> ctx{EVP_MD_CTX_new(),EVP_MD_CTX_free};
    Digest(){req(ctx&&EVP_DigestInit_ex(ctx.get(),EVP_sha256(),nullptr)==1,"SHA init");}
    void update(const B& b){req(EVP_DigestUpdate(ctx.get(),b.data(),b.size())==1,"SHA update");}
    Hash finish(){Hash h{}; unsigned n=0;req(EVP_DigestFinal_ex(ctx.get(),h.data(),&n)==1&&n==h.size(),"SHA finish");return h;}
};
Hash hash(const B& b){Digest d;d.update(b);return d.finish();}
std::string hex(const Hash& h){const char* s="0123456789abcdef";std::string r;for(auto v:h){r+=s[v>>4];r+=s[v&15];}return r;}
// Layout: interleaved RGB, x stride 3, y stride 3*w, z stride 1.
// Descending traversal preserves the old predecessor in each forward lift.
void lift(B& a,uint32_t w,uint32_t h,bool inverse){
    const size_t row=size_t(w)*C;
    if(!inverse){
        for(uint32_t y=0;y<h;++y)for(uint32_t x=w-1;x>0;--x)for(uint32_t z=0;z<C;++z){size_t i=y*row+x*C+z;a[i]^=a[i-C];}
        for(uint32_t y=h-1;y>0;--y)for(size_t i=0;i<row;++i)a[y*row+i]^=a[(y-1)*row+i];
        for(size_t i=0;i<a.size();i+=C)for(uint32_t z=C-1;z>0;--z)a[i+z]^=a[i+z-1];
    }else{
        for(size_t i=0;i<a.size();i+=C)for(uint32_t z=1;z<C;++z)a[i+z]^=a[i+z-1];
        for(uint32_t y=1;y<h;++y)for(size_t i=0;i<row;++i)a[y*row+i]^=a[(y-1)*row+i];
        for(uint32_t y=0;y<h;++y)for(uint32_t x=1;x<w;++x)for(uint32_t z=0;z<C;++z){size_t i=y*row+x*C+z;a[i]^=a[i-C];}
    }
}
B compress(const B& in){B out(ZSTD_compressBound(in.size()));auto n=ZSTD_compress(out.data(),out.size(),in.data(),in.size(),3);req(!ZSTD_isError(n),"Zstd compression");out.resize(n);return out;}
B decompress(const B& in,size_t n){B out(n);auto k=ZSTD_decompress(out.data(),out.size(),in.data(),in.size());req(!ZSTD_isError(k)&&k==n,"Zstd decode");return out;}
B extract(const B& band,uint32_t x,uint32_t w,uint32_t h){B b(size_t(w)*h*C);for(uint32_t y=0;y<h;++y)std::memcpy(b.data()+size_t(y)*w*C,band.data()+(size_t(y)*W+x)*C,size_t(w)*C);return b;}
void insert(B& band,const B& b,uint32_t x,uint32_t w,uint32_t h){for(uint32_t y=0;y<h;++y)std::memcpy(band.data()+(size_t(y)*W+x)*C,b.data()+size_t(y)*w*C,size_t(w)*C);}
constexpr char MAGIC[]="JX8K0001";
void header(std::ostream& o,const Hash& h){write(o,MAGIC,8);for(uint32_t v:{W,H,T,C,NX*NY})put(o,v,4);write(o,h.data(),h.size());}
Hash check_header(std::istream& i){char m[8];read(i,m,8);req(std::memcmp(m,MAGIC,8)==0,"bad magic");for(uint32_t v:{W,H,T,C,NX*NY})req(get(i,4)==v,"bad geometry");Hash h{};read(i,h.data(),h.size());return h;}
void ppm_header(std::istream& i){std::string magic;uint32_t w,h,max;req(bool(i>>magic>>w>>h>>max),"bad PPM");req(magic=="P6"&&w==W&&h==H&&max==255&&i.get()=='\n',"expected canonical 8K RGB8 PPM");}
void encode(std::istream& i,std::ostream& o){
    ppm_header(i); header(o,Hash{}); Digest frame;
    std::array<uint32_t,3> count{}; std::array<uint64_t,3> payload{}; uint64_t raw_zstd_total=0,lift_zstd_total=0;
    for(uint32_t y=0;y<H;y+=T){uint32_t h=std::min(T,H-y);B band(size_t(W)*h*C);read(i,band.data(),band.size());frame.update(band);
        for(uint32_t x=0;x<W;x+=T){uint32_t w=std::min(T,W-x);B raw=extract(band,x,w,h);Hash digest=hash(raw);B folded=raw;lift(folded,w,h,false);
            B plain=compress(raw), geo=compress(folded);raw_zstd_total+=plain.size();lift_zstd_total+=geo.size();
            const B* best=&raw;unsigned mode=0;if(plain.size()<best->size()){best=&plain;mode=1;}if(geo.size()<best->size()){best=&geo;mode=2;}
            // Verify every geometric lift, irrespective of selected codec.
            lift(folded,w,h,true);req(folded==raw,"lift roundtrip");
            put(o,addr(x,y,0),8);put(o,mode,1);put(o,best->size(),4);write(o,digest.data(),digest.size());write(o,best->data(),best->size());++count[mode];payload[mode]+=best->size();
        }
    }
    req(i.peek()==EOF,"extra input bytes");Hash h=frame.finish();o.seekp(0);header(o,h);o.seekp(0,std::ios::end);
    std::cout<<"pixel_sha256="<<hex(h)<<"\nraw_tiles="<<count[0]<<" zstd_tiles="<<count[1]<<" xyz_zstd_tiles="<<count[2]<<"\nselected_payload="<<payload[0]+payload[1]+payload[2]<<" raw_zstd_payload="<<raw_zstd_total<<" xyz_zstd_payload="<<lift_zstd_total<<"\nall_510_xyz_roundtrips=PASS\n";
}
void decode(std::istream& i,std::ostream& o){
    Hash expected=check_header(i);Digest frame;o<<"P6\n"<<W<<' '<<H<<"\n255\n";
    for(uint32_t y=0;y<H;y+=T){uint32_t h=std::min(T,H-y);B band(size_t(W)*h*C);
        for(uint32_t x=0;x<W;x+=T){uint32_t w=std::min(T,W-x);size_t n=size_t(w)*h*C;
            auto a=get(i,8);req(xyz(a)==std::array<uint32_t,3>{x,y,0},"tile coverage or order");auto mode=get(i,1),size=get(i,4);req(mode<=2&&size>0&&size<=n,"bad tile codec or length");Hash expected_tile{};read(i,expected_tile.data(),expected_tile.size());B bytes(size);read(i,bytes.data(),bytes.size());
            B raw=mode?decompress(bytes,n):std::move(bytes);req(raw.size()==n,"bad raw size");if(mode==2)lift(raw,w,h,true);req(hash(raw)==expected_tile,"tile SHA mismatch");insert(band,raw,x,w,h);
        }frame.update(band);write(o,band.data(),band.size());
    }
    req(i.peek()==EOF,"extra ROM bytes");Hash h=frame.finish();req(h==expected,"frame SHA mismatch");std::cout<<"pixel_sha256="<<hex(h)<<"\nverified_tiles="<<NX*NY<<"\nframe_verification=PASS\n";
}
int main(int argc,char** argv){
    if(argc!=4){std::cerr<<"usage: jx8k encode input.ppm frame.bin | decode frame.bin output.ppm\n";return 2;}
    std::string mode=argv[1];std::filesystem::path src=argv[2],dst=argv[3],tmp=dst.string()+".partial";
    bool owns_tmp=false;
    try{req(mode=="encode"||mode=="decode","bad command");req(!std::filesystem::exists(dst)&&!std::filesystem::exists(tmp),"output already exists");std::ifstream in(src,std::ios::binary);req(bool(in),"open input");auto t=std::chrono::steady_clock::now();
        owns_tmp=true;
        {std::ofstream out(tmp,std::ios::binary);req(bool(out),"open output");if(mode=="encode")encode(in,out);else decode(in,out);out.close();req(bool(out),"close output");}
        std::filesystem::rename(tmp,dst);std::cout<<mode<<"_seconds="<<std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count()<<"\n";return 0;
    }catch(const std::exception& e){std::error_code ec;if(owns_tmp)std::filesystem::remove(tmp,ec);std::cerr<<e.what()<<'\n';return 1;}
}
