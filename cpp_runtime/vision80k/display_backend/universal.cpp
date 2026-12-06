// JARVIS-X universal display runtime, C++17. Shared ANN derived from Full Panel ANN v1.0.
#include "ann.hpp"
#include <chrono>
#include <fstream>
#include <iostream>
#include <iomanip>
#include <memory>
#include <string>
#include <thread>
#include <limits>
#include <cstdlib>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef JX_X11
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#endif
namespace jx {
using Clock=std::chrono::steady_clock;
void require(bool yes,const char* why){if(!yes)throw std::runtime_error(why);}
struct Size { int w,h; Size(int w_,int h_):w(w_),h(h_){require(w>0&&h>0&&w<=32768&&h<=32768,"dimension out of range");require(uint64_t(w)*h<=150000000,"pixel budget exceeded");} size_t pixels()const{return size_t(w)*h;} size_t bytes()const{return pixels()*3;} size_t addr(int x,int y,int c)const{require(x>=0&&x<w&&y>=0&&y<h&&c>=0&&c<3,"invalid coordinate");return (size_t(y)*w+x)*3+c;} };
enum class Format {RGB24,RGBA32,BGRA32,RGB565,Gray8};
Format parsefmt(const std::string&s){if(s=="rgb24")return Format::RGB24;if(s=="rgba32")return Format::RGBA32;if(s=="bgra32")return Format::BGRA32;if(s=="rgb565")return Format::RGB565;if(s=="gray8")return Format::Gray8;throw std::runtime_error("unknown format");}
int bpp(Format f){switch(f){case Format::RGB24:return 3;case Format::RGBA32:case Format::BGRA32:return 4;case Format::RGB565:return 2;case Format::Gray8:return 1;}throw std::runtime_error("invalid format");}
struct Surface {Size size; Format fmt; size_t stride; Bytes data;};
Size rotated(Size s,int rot){require(rot==0||rot==90||rot==180||rot==270,"rotation must be 0,90,180,270");return rot%180?Size(s.h,s.w):s;}
Surface pack(const Bytes& src,Size s,Format f,int rot=0,size_t align=1){require(src.size()==s.bytes(),"input size mismatch");require(align>0&&align<=4096,"stride alignment out of range");Size d=rotated(s,rot);size_t stride=(size_t(d.w)*bpp(f)+align-1)/align*align;Surface out{d,f,stride,Bytes(stride*d.h)};
 #pragma omp parallel for schedule(static)
 for(int y=0;y<d.h;++y)for(int x=0;x<d.w;++x){int a=x,b=y;if(rot==90){a=y;b=s.h-1-x;}else if(rot==180){a=s.w-1-x;b=s.h-1-y;}else if(rot==270){a=s.w-1-y;b=x;}const auto* p=&src[(size_t(b)*s.w+a)*3];auto* q=&out.data[size_t(y)*stride+x*bpp(f)];switch(f){case Format::RGB24:q[0]=p[0];q[1]=p[1];q[2]=p[2];break;case Format::RGBA32:q[0]=p[0];q[1]=p[1];q[2]=p[2];q[3]=255;break;case Format::BGRA32:q[0]=p[2];q[1]=p[1];q[2]=p[0];q[3]=255;break;case Format::RGB565:{uint16_t v=uint16_t((p[0]>>3)<<11|(p[1]>>2)<<5|(p[2]>>3));q[0]=uint8_t(v);q[1]=uint8_t(v>>8);break;}case Format::Gray8:q[0]=uint8_t((77*p[0]+150*p[1]+29*p[2]+128)>>8);break;}}
 return out;}
struct Engine {Size size;Fixed net;Bytes state,candidate,residual;std::vector<std::array<int,K>> xp;uint64_t epoch=0,rejects=0;int blend=255;const Bytes* input=nullptr;
 Engine(Size s,const Fixed& f):size(s),net(f),state(s.bytes()),candidate(s.bytes()),residual(s.bytes()),xp(s.w){for(int x=0;x<s.w;++x)for(int k=0;k<K;++k)xp[x][k]=net.a[k][0]*(s.w==1?0:x*Q/(s.w-1));}
 bool tick(bool inject=false){int phase=int(epoch%240);phase=(phase<=120?phase:240-phase)*Q/120;
 #pragma omp parallel for schedule(static)
 for(int y=0;y<size.h;++y){int row[K];for(int k=0;k<K;++k)row[k]=net.b[k]*Q+net.a[k][1]*(size.h==1?0:y*Q/(size.h-1))+net.a[k][2]*phase;for(int x=0;x<size.w;++x){size_t j=(size_t(y)*size.w+x)*3;auto* q=&candidate[j];if(input&&blend==0){for(int c=0;c<3;++c)q[c]=(*input)[j+c];}else{net.eval_panel(xp[x].data(),row,&state[j],q);if(input)for(int c=0;c<3;++c)q[c]=uint8_t((int(q[c])*blend+int((*input)[j+c])*(255-blend)+127)/255);}for(int c=0;c<3;++c)residual[j+c]=state[j+c]^q[c];}}
 if(inject)residual[size.bytes()/2]^=1;int mismatch=0;
 #pragma omp parallel for reduction(|:mismatch) schedule(static)
 for(long long j=0;j<(long long)size.bytes();++j)mismatch|=(state[j]^residual[j])!=candidate[j];
 if(mismatch){++rejects;return false;}state.swap(candidate);++epoch;return true;}
};
void saveppm(const std::string& p,Size s,const Bytes& b){std::ofstream f(p,std::ios::binary);f<<"P6\n"<<s.w<<' '<<s.h<<"\n255\n";f.write((const char*)b.data(),b.size());require(bool(f),"PPM write failed");}
Bytes loadraw(const std::string& p,Size s){std::ifstream f(p,std::ios::binary);Bytes b(s.bytes());f.read((char*)b.data(),b.size());require(bool(f)&&f.peek()==EOF,"input must be exact packed RGB24 dimensions");return b;}
// Backend interface: success reports submission, not physical panel scanout.
struct Backend {virtual ~Backend()=default;virtual bool active(){return true;}virtual void submit(const Bytes&,Size)=0;};
struct Headless:Backend {void submit(const Bytes&,Size)override{}};
#ifdef JX_X11
struct X11:Backend {Display* d=nullptr;Window w=0;GC gc=nullptr;XImage* im=nullptr;Atom close=0;bool running=true;Size size;int rot;
 X11(Size s,int r,bool full):size(rotated(s,r)),rot(r){try{d=XOpenDisplay(nullptr);require(d,"X11 display unavailable");int screen=DefaultScreen(d);if(full)require(DisplayWidth(d,screen)==size.w&&DisplayHeight(d,screen)==size.h,"fullscreen requires exact current display mode");w=XCreateSimpleWindow(d,RootWindow(d,screen),0,0,size.w,size.h,0,0,0);if(full){XSetWindowAttributes a{};a.override_redirect=True;XChangeWindowAttributes(d,w,CWOverrideRedirect,&a);}XStoreName(d,w,"JARVIS-X Universal Display");XSelectInput(d,w,KeyPressMask|StructureNotifyMask);close=XInternAtom(d,"WM_DELETE_WINDOW",False);XSetWMProtocols(d,w,&close,1);XMapRaised(d,w);gc=XCreateGC(d,w,0,nullptr);im=XCreateImage(d,DefaultVisual(d,screen),DefaultDepth(d,screen),ZPixmap,0,nullptr,size.w,size.h,32,0);require(im,"XImage allocation failed");require(im->bits_per_pixel==32&&im->byte_order==LSBFirst&&im->red_mask==0xff0000&&im->green_mask==0xff00&&im->blue_mask==0xff,"X11 requires little-endian XRGB8888 visual");im->data=(char*)std::calloc(size.h,im->bytes_per_line);require(im->data,"XImage data allocation failed");}catch(...){cleanup();throw;}}
 void cleanup(){if(im)XDestroyImage(im);if(gc)XFreeGC(d,gc);if(w)XDestroyWindow(d,w);if(d)XCloseDisplay(d);}~X11(){cleanup();}
 bool active()override{while(XPending(d)){XEvent e;XNextEvent(d,&e);if(e.type==DestroyNotify){w=0;running=false;}if(e.type==KeyPress||(e.type==ClientMessage&&Atom(e.xclient.data.l[0])==close))running=false;}return running;}
 void submit(const Bytes& b,Size s)override{auto p=pack(b,s,Format::BGRA32,rot);for(int y=0;y<size.h;++y)std::copy_n(p.data.data()+size_t(y)*p.stride,size.w*4,(uint8_t*)im->data+size_t(y)*im->bytes_per_line);XPutImage(d,w,gc,im,0,0,0,0,size.w,size.h);XSync(d,False);}
};
#endif
void tests(const Fixed& f){size_t checks=0;for(auto s:{Size(1,1),Size(17,9),Size(1920,1080)}){for(size_t a=0;a<s.bytes();++a){require(s.addr(int(a/3%s.w),int(a/3/s.w),int(a%3))==a,"address bijection failed");++checks;}}
 Size s(2,3);Bytes b{255,0,0,0,255,0,0,0,255,255,255,255,10,20,30,40,50,60};auto r=pack(b,s,Format::RGB24,90,8);require(r.size.w==3&&r.size.h==2&&r.stride==16&&r.data[0]==10&&r.data[3]==0&&r.data[5]==255&&r.data[6]==255,"rotation/stride failure");auto rr=pack(b,s,Format::RGB24,180);require(rr.data[0]==40&&rr.data[15]==255,"180 failure");rr=pack(b,s,Format::RGB24,270);require(rr.data[0]==0&&rr.data[1]==255&&rr.data[6]==40,"270 failure");auto q=pack(b,s,Format::RGB565);require(q.data[0]==0&&q.data[1]==248&&q.data[2]==224&&q.data[3]==7,"565 failure");q=pack(b,s,Format::BGRA32);require(q.data[0]==0&&q.data[2]==255&&q.data[3]==255,"BGRA failure");q=pack(b,s,Format::RGBA32);require(q.data[0]==255&&q.data[3]==255,"RGBA failure");q=pack(b,s,Format::Gray8);require(q.data[0]==77&&q.data[3]==255,"gray failure");Engine e(s,f);auto original=e.state;require(!e.tick(true)&&e.epoch==0&&e.state==original,"rollback failure");require(e.tick(),"tick failure");Engine e2(s,f);require(e2.tick()&&e2.state==e.state,"determinism failure");e2.input=&b;e2.blend=0;require(e2.tick()&&e2.state==b,"pass-through failure");std::cout<<"PASS address_roundtrips="<<checks<<" formats=5 rotations=4 stride rollback determinism passthrough\n";}
}
int main(int argc,char**argv){try{using namespace jx;int w=1920,h=1080,frames=12,train=120000,threads=4,rotation=0,fps=0,blend=255;std::string backend="headless",out="frame.ppm",rawout,input,fmt="rgb24";bool self=false,full=false;for(int i=1;i<argc;++i){std::string a=argv[i];auto val=[&](){require(++i<argc,"missing argument");return std::string(argv[i]);};auto num=[&](){auto v=val();size_t pos;int n=std::stoi(v,&pos);require(pos==v.size(),"invalid integer");return n;};if(a=="--width")w=num();else if(a=="--height")h=num();else if(a=="--frames")frames=num();else if(a=="--train")train=num();else if(a=="--threads")threads=num();else if(a=="--rotation")rotation=num();else if(a=="--fps")fps=num();else if(a=="--blend")blend=num();else if(a=="--backend")backend=val();else if(a=="--out")out=val();else if(a=="--raw-out")rawout=val();else if(a=="--input-rgb")input=val();else if(a=="--format")fmt=val();else if(a=="--self-test")self=true;else if(a=="--fullscreen")full=true;else if(a=="--help"){std::cout<<"--width W --height H --frames N --train N --threads N --backend headless|x11 --fullscreen --rotation 0|90|180|270 --fps N --input-rgb FILE --blend 0..255 --out PPM --raw-out FILE --format rgb24|rgba32|bgra32|rgb565|gray8 --self-test\n";return 0;}else throw std::runtime_error("unknown option: "+a);}
 require(frames>=0&&train>=0&&threads>0&&threads<=256&&fps>=0&&fps<=1000&&blend>=0&&blend<=255,"invalid option range");require(frames>0||backend!="headless","continuous headless disabled");Size s(w,h);rotated(s,rotation);auto format=parsefmt(fmt);
#ifdef _OPENMP
 omp_set_num_threads(threads);
#endif
 Model m;auto before=m.mse();m.train(train);Fixed f(m);std::cout<<std::fixed<<std::setprecision(6)<<"MSE before="<<before<<" after="<<f.mse()<<"\n";if(self){tests(f);return 0;}Engine e(s,f);Bytes ext;if(!input.empty()){ext=loadraw(input,s);e.input=&ext;e.blend=blend;}std::unique_ptr<Backend> b;if(backend=="headless")b=std::make_unique<Headless>();
#ifdef JX_X11
 else if(backend=="x11")b=std::make_unique<X11>(s,rotation,full);
#endif
 else throw std::runtime_error("unsupported or unbuilt backend");auto start=Clock::now();uint64_t submitted=0;while((frames==0||e.epoch<uint64_t(frames))&&b->active()){auto tick=Clock::now();require(e.tick(),"verification failed");b->submit(e.state,s);++submitted;if(fps)std::this_thread::sleep_until(tick+std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(1.0/fps)));}double seconds=std::chrono::duration<double>(Clock::now()-start).count();if(!out.empty()){auto p=pack(e.state,s,Format::RGB24,rotation);saveppm(out,p.size,p.data);}if(!rawout.empty()){auto p=pack(e.state,s,format,rotation);std::ofstream o(rawout,std::ios::binary);o.write((const char*)p.data.data(),p.data.size());require(bool(o),"raw write failed");std::cout<<"raw_stride="<<p.stride<<" raw_bytes="<<p.data.size()<<"\n";}std::cout<<"size="<<w<<'x'<<h<<" frames="<<submitted<<" rejected="<<e.rejects<<" elapsed_s="<<seconds<<" fps="<<submitted/std::max(seconds,1e-9)<<" RGB_bytes="<<s.bytes()<<" FNV1a64="<<std::hex<<hash(e.state)<<std::dec<<" backend="<<backend<<"\n";return 0;}catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<'\n';return 1;}}
