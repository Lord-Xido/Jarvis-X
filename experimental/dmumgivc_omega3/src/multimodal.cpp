#define DMIVC_GAME
#include "recursive.cpp"
#include "rom3d.hpp"
#include "game_rom.hpp"
#include <numeric>
void dump(const fs::path& p,const Bytes& b){std::ofstream f(p,std::ios::binary);f.write(reinterpret_cast<const char*>(b.data()),b.size());require(bool(f),"write bytes");}
struct Object{std::string name;Bytes raw;XYZ pos;};
int main(int argc,char**argv){try{
 fs::path out=argc>1?argv[1]:"run";fs::create_directories(out);ROM3D rom;
 std::string cmd="RENDER AUDIO REACTIVE 3D SCENE";Bytes text(cmd.begin(),cmd.end()),image,video,audio,geo(64,0);
 for(int z=0;z<8;++z)for(int x=0;x<8;++x){image.insert(image.end(),{B(35+22*x),B(65+18*z),B(145+8*((x+z)%8))});geo[x+8*z]=((x==0||x==7||z==0||z==7)?1:((x+2*z)%7==0?2:0));}geo[6+8*6]=3;
 for(int t=0;t<24;++t){for(int z=0;z<8;++z)for(int x=0;x<8;++x)video.insert(video.end(),{B(30+(x*21+t*8)%210),B(35+(z*23+t*3)%200),B(80+(t*11+x*z*3)%170)});for(int j=0;j<64;++j)audio.push_back(B(128+std::lround((22+75*(1+std::sin(t*.45))/2)*std::sin(j*6.283185307179586/16))));}
 // Typed byte objects at distinct far-apart points on the 10^12 torus.
 std::vector<Object> objects{{"text",text,{N-5,0,0}},{"image",image,{80,80,80}},{"audio",audio,{160,160,160}},{"video",video,{240,240,240}},{"geometry",geo,{320,320,320}}};
 std::ofstream manifest(out/"objects.csv");manifest<<"type,bytes,x,y,z,fnv64\n";U bytes=0;
 for(auto& o:objects){rom.install(o.pos,o.raw);auto r=rom.fetch(o.pos,o.raw.size());require(r==o.raw,"multimodal round trip");auto p=fold(r);require(unfold(p)==r,"object codec");dump(out/(o.name+".raw"),r);manifest<<o.name<<','<<r.size()<<','<<o.pos[0]<<','<<o.pos[1]<<','<<o.pos[2]<<','<<std::hex<<digest(r)<<std::dec<<'\n';bytes+=r.size();o.raw=std::move(r);}
 require(std::string(objects[0].raw.begin(),objects[0].raw.end())==cmd,"unsupported intent");
 // The template compiler emits an ANN dispatch, rendering and framebuffer feedback.
 Program program{{Op::ANN,3,1,2},{Op::RGB,0,3,4},{Op::LI,5,0,0,5},{Op::LI,6,0,0,0},{Op::STORE,4,5,6,6},{Op::LOAD,7,5,6,6},{Op::CHECK,4,7},{Op::HALT}};
 write_program(out/"program.bin",program);std::ifstream in(out/"program.bin",std::ios::binary);Bytes code((std::istreambuf_iterator<char>(in)),{});XYZ origin{N-7,N-1,N-1};rom.install(origin,code);auto decoded=rom.program(origin,code.size(),digest(code));require(decoded.size()==8,"program decode");
 std::ofstream log(out/"receipts.csv");log<<"frame,epoch,audio_level,image_feature,ann_path,phase_mod256,triangles,depth_writes,rgb_fnv64,state_fnv64,steps\n";Snapshot live;U steps=0,tris=0,frags=0;
 // 10^9000 + 3 repeated additions of 1 mod 256: 10^9000 is divisible by 256.
 U residue=1;for(int k=0;k<9000;++k)residue=(residue*10)%256;require(residue==0,"wide exponent remainder");U phase=(residue+3)%256;
 for(int t=0;t<24;++t){auto staged=live;staged.p=rom.program(origin,code.size(),digest(code));auto& m=staged.vm.s.ram;auto& r=staged.vm.s.r;
 U amplitude=0;for(int j=0;j<64;++j)amplitude+=std::abs(int(objects[2].raw[t*64+j])-128);amplitude/=64;U feature=objects[1].raw[3*(t%64)]%16;U path=ann(amplitude,feature);
 m.store({99,0,0},1);m.store({98,0,0},1);m.store({97,0,0},1);U shipx=1+(t/4)%6,shipz=1+(t/6)%6;m.store({0,0,0},shipx);m.store({1,0,0},shipz);m.store({2,0,0},shipx);m.store({3,0,0},shipz);
 for(int z=0;z<8;++z)for(int x=0;x<8;++x){int i=x+8*z;m.store({U(x),10,U(z)},objects[4].raw[i]);for(int q=0;q<4;++q){U rgb=0;for(int c=0;c<3;++c){int a=objects[1].raw[3*i+c],b=objects[3].raw[192*t+3*i+c];int v=path?(a+2*b)/3:(2*a+b)/3;v=std::clamp(v+int(amplitude)/2+int(phase)+q*4,0,255);rgb=(rgb<<8)|U(v);}m.store({U(x),U(20+q),U(z)},rgb);}}
 r[0]=t;r[1]=amplitude;r[2]=feature;auto a=inward(staged);require(a.ok,a.reason.c_str());require(staged.vm.s.r[3]==path,"ANN path mismatch");require(staged.vm.s.ram.load({5,0,0})==staged.vm.frame.hash(),"feedback");require(staged.vm.s.epoch==U(t+1),"epoch");live=std::move(staged);char name[32];std::snprintf(name,sizeof name,"frame_%03d.ppm",t);live.vm.frame.save(out/name);steps+=a.steps*2;tris+=live.vm.frame.triangles;frags+=live.vm.frame.fragments;log<<t<<','<<live.vm.s.epoch<<','<<amplitude<<','<<feature<<','<<path<<','<<phase<<','<<live.vm.frame.triangles<<','<<live.vm.frame.fragments<<','<<std::hex<<live.vm.frame.hash()<<','<<digest(serialize(live))<<std::dec<<','<<a.steps*2<<'\n';}
 auto before=serialize(live);for(int inject=1;inject<=5;++inject){auto a=inward(live,10000,inject);require(!a.ok&&serialize(live)==before,"fault rollback");}auto p=fold(before);require(unfold(p)==before,"final reconstruction");dump(out/"final_encoded.bin",p.data);dump(out/"final_raw.bin",before);auto tile=rom.tiles.begin()->second;dump(out/"sample_encoded.bin",tile.data);dump(out/"sample_decoded.bin",unfold(tile));
 std::cout<<"PASS objects=5 input_bytes="<<bytes<<" ROM_tiles="<<rom.tiles.size()<<" program_bytes="<<code.size()<<" frames=24 dual_steps="<<steps<<" triangles="<<tris<<" depth_writes="<<frags<<" faults_rejected=5 state_bytes="<<before.size()<<" Q=10^9000+3 residue="<<phase<<'\n';
 }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}return 0;}
