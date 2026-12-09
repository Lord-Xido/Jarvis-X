#include <png.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using U=std::uint64_t;
using RGB=std::array<std::uint8_t,3>;
struct Image {
    U w,h; std::vector<std::uint8_t> data;
    RGB get(U x,U y) const {
        if(x>=w||y>=h) throw std::out_of_range("source coordinate");
        auto i=3*(y*w+x); return {data[i],data[i+1],data[i+2]};
    }
};
Image load(const char* name){
    png_image p{}; p.version=PNG_IMAGE_VERSION;
    if(!png_image_begin_read_from_file(&p,name)) {std::string msg=p.message;png_image_free(&p);throw std::runtime_error(msg);}
    p.format=PNG_FORMAT_RGB;
    if(!p.width||!p.height||U(p.width)*p.height>100000000ULL){png_image_free(&p);throw std::runtime_error("source image size limit");}
    Image a{p.width,p.height,std::vector<std::uint8_t>(PNG_IMAGE_SIZE(p))};
    png_color bg{};
    if(!png_image_finish_read(&p,&bg,a.data.data(),0,nullptr)){std::string msg=p.message;png_image_free(&p);throw std::runtime_error(msg);}
    png_image_free(&p);return a;
}
void save(const Image& a,const char* name){
    png_image p{};p.version=PNG_IMAGE_VERSION;p.width=a.w;p.height=a.h;p.format=PNG_FORMAT_RGB;
    if(!png_image_write_to_file(&p,name,0,a.data.data(),0,nullptr)){std::string msg=p.message;png_image_free(&p);throw std::runtime_error(msg);}png_image_free(&p);
}
U ceildiv(U a,U b){return a/b+(a%b!=0);}
struct Virtual {
    const Image& src; U n,w,h,ox,oy;
    explicit Virtual(const Image& a,U side=80000):src(a),n(side){
        if(!n||n>80000||!a.w||!a.h)throw std::invalid_argument("dimensions");
        if(a.w>=a.h){w=n;h=std::max<U>(1,n*a.h/a.w);}else{h=n;w=std::max<U>(1,n*a.w/a.h);}
        ox=(n-w)/2;oy=(n-h)/2;
    }
    RGB pixel(U x,U y)const{
        if(x>=n||y>=n)throw std::out_of_range("virtual coordinate");
        if(x<ox||y<oy||x-ox>=w||y-oy>=h)return {0,0,0};
        return src.get((x-ox)*src.w/w,(y-oy)*src.h/h);
    }
    U address(U x,U y)const{if(x>=n||y>=n)throw std::out_of_range("coordinate");return y*n+x;}
    std::array<U,2> decode(U i)const{if(i>=n*n)throw std::out_of_range("address");return {i%n,i/n};}
    Image region(U x,U y,U width,U height,U stride=1)const{
        if(!width||!height||!stride||x>=n||y>=n||width>4096||height>4096||(width-1)>(n-1-x)/stride||(height-1)>(n-1-y)/stride)throw std::invalid_argument("region outside raster or >4096 per side");
        Image out{width,height,std::vector<std::uint8_t>(3*width*height)};
        for(U j=0;j<height;++j)for(U i=0;i<width;++i){auto c=pixel(x+i*stride,y+j*stride);std::copy(c.begin(),c.end(),out.data.begin()+3*(j*width+i));}
        return out;
    }
    Image preview(U side)const{
        if(!side||side>4096)throw std::invalid_argument("preview side 1..4096");
        Image out{side,side,std::vector<std::uint8_t>(3*side*side)};
        for(U j=0;j<side;++j)for(U i=0;i<side;++i){auto c=pixel((2*i+1)*n/(2*side),(2*j+1)*n/(2*side));std::copy(c.begin(),c.end(),out.data.begin()+3*(j*side+i));}
        return out;
    }
    struct Stats{U pixels=0,black_padding=0;std::array<U,3> sum{};std::array<std::array<U,256>,3> histogram{};};
    Stats stats()const{
        Stats r;r.pixels=n*n;r.black_padding=n*n-w*h;
        for(auto& a:r.histogram)a[0]=r.black_padding;
        for(U j=0;j<src.h;++j){U ny=ceildiv((j+1)*h,src.h)-ceildiv(j*h,src.h);
            for(U i=0;i<src.w;++i){U nx=ceildiv((i+1)*w,src.w)-ceildiv(i*w,src.w);U m=nx*ny;auto c=src.get(i,j);for(int k=0;k<3;++k){r.sum[k]+=m*c[k];r.histogram[k][c[k]]+=m;}}}return r;
    }
};
void require(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
void test(const Image& a){
    std::mt19937_64 rng(20261209);Virtual v(a);
    for(int i=0;i<10000;++i){U x=rng()%v.n,y=rng()%v.n;auto q=v.decode(v.address(x,y));require(q[0]==x&&q[1]==y,"address roundtrip");}
    for(U side:{1,7,31,127}){Virtual s(a,side);auto r=s.stats();std::array<U,3> sum{};std::array<std::array<U,256>,3> hist{};for(U y=0;y<side;++y)for(U x=0;x<side;++x){auto c=s.pixel(x,y);for(int k=0;k<3;++k){sum[k]+=c[k];hist[k][c[k]]++;}}require(sum==r.sum&&hist==r.histogram,"folded vs dense statistics");}
    auto tile=v.region(40000,40000,32,32);for(U y=0;y<32;++y)for(U x=0;x<32;++x)require(tile.get(x,y)==v.pixel(x+40000,y+40000),"tile equality");
    auto r=v.stats();for(auto& hist:r.histogram){U sum=0;for(auto count:hist)sum+=count;require(sum==v.n*v.n,"histogram conservation");}
    bool rejected=false;try{v.pixel(v.n,0);}catch(const std::out_of_range&){rejected=true;}require(rejected,"bounds");
    std::cout<<"PASS: 10000 address roundtrips; 4 dense/folded histogram comparisons; 1024 tile pixels; 3 full raster histogram counts; out-of-bounds rejected\n";
}
U number(const char* s){std::string t(s);if(t.empty()||t.find_first_not_of("0123456789")!=std::string::npos)throw std::invalid_argument("unsigned integer expected");return std::stoull(t);}
int main(int argc,char** argv){try{
    if(argc<3)throw std::invalid_argument("usage: virtual80k source.png stats|test|pixel X Y|tile X Y W H out.png|preview SIDE out.png");
    auto a=load(argv[1]);Virtual v(a);std::string cmd=argv[2];
    if(cmd=="stats"&&argc==3){auto start=std::chrono::steady_clock::now();auto s=v.stats();auto seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();std::cout<<"source="<<a.w<<"x"<<a.h<<"\nvirtual="<<v.n<<"x"<<v.n<<"\ncontent="<<v.w<<"x"<<v.h<<" offset="<<v.ox<<","<<v.oy<<"\npixels="<<s.pixels<<"\npadding="<<s.black_padding<<"\nRGB_sums="<<s.sum[0]<<","<<s.sum[1]<<","<<s.sum[2]<<"\nfolded_seconds="<<seconds<<"\n";}
    else if(cmd=="test"&&argc==3)test(a);
    else if(cmd=="pixel"&&argc==5){U x=number(argv[3]),y=number(argv[4]);auto c=v.pixel(x,y);std::cout<<"address="<<v.address(x,y)<<" RGB="<<int(c[0])<<","<<int(c[1])<<","<<int(c[2])<<"\n";}
    else if(cmd=="tile"&&argc==8)save(v.region(number(argv[3]),number(argv[4]),number(argv[5]),number(argv[6])),argv[7]);
    else if(cmd=="preview"&&argc==5)save(v.preview(number(argv[3])),argv[4]);
    else throw std::invalid_argument("invalid command or arguments");
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}}
