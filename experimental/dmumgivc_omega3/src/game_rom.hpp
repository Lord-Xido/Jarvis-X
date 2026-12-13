#pragma once
static U active_bank=0;
using Tile512=std::array<B,512>;
constexpr U SIDE=125, COUNT=SIDE*SIDE*SIDE, ROM_BYTES=COUNT*512;
constexpr auto morton_lanes=[](){std::array<int,512> m{};for(int i=0;i<512;++i)m[i]=mi(i);return m;}();
U mix64(U x){x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;return x^(x>>31);}
Tile512 asset(U id,const Bytes& code){Tile512 t{};if(!id){require(code.size()<=480,"program capacity");std::copy(code.begin(),code.end(),t.begin());const char tag[]="DMIGVC1TB-v1";std::copy(tag,tag+sizeof(tag),t.begin()+480);t[500]=B(active_bank);t[501]=B(active_bank>>8);return t;}
 U seed=mix64(id+active_bank*COUNT);int baseR=2+int(seed%4),baseG=3+int((seed>>5)%4),baseB=1+int((seed>>10)%3);for(int z=0;z<8;++z)for(int y=0;y<8;++y)for(int x=0;x<8;++x){int checker=((x/2+y/2+z/2)&1);int band=((x+y+int(seed&7))%8<3);int r=std::min(7,baseR+checker),g=std::min(7,baseG+band),b=std::min(3,baseB+checker);t[x+8*y+64*z]=B((r<<5)|(g<<2)|b);}return t;}
Tile512 encode_tile(Tile512 t){for(int s:{1,8,64})for(int i=511;i>=0;--i)if((i/s)%8)t[i]^=t[i-s];Tile512 out{};for(int i=0;i<512;++i)out[morton_lanes[i]]=t[i];return out;}
Tile512 decode_tile(const Tile512& t){Tile512 a{};for(int i=0;i<512;++i)a[i]=t[morton_lanes[i]];for(int s:{64,8,1})for(int i=0;i<512;++i)if((i/s)%8)a[i]^=a[i-s];return a;}
Tile512 ref_decode(const Tile512& t){Tile512 a{};for(int z=0;z<8;++z)for(int y=0;y<8;++y)for(int x=0;x<8;++x){int j=0;for(int b=0;b<3;++b)j|=(((x>>b)&1)<<(3*b))|(((y>>b)&1)<<(3*b+1))|(((z>>b)&1)<<(3*b+2));a[x+8*y+64*z]=t[j];}for(int z=0;z<8;++z)for(int y=0;y<8;++y)for(int x=1;x<8;++x){int i=x+8*y+64*z;a[i]^=a[i-1];}for(int z=0;z<8;++z)for(int y=1;y<8;++y)for(int x=0;x<8;++x){int i=x+8*y+64*z;a[i]^=a[i-8];}for(int z=1;z<8;++z)for(int y=0;y<8;++y)for(int x=0;x<8;++x){int i=x+8*y+64*z;a[i]^=a[i-64];}return a;}
struct DiskROM{std::ifstream f; const Bytes& code; U reads=0;DiskROM(const fs::path& p,const Bytes& c):f(p,std::ios::binary),code(c){require(bool(f)&&fs::file_size(p)==ROM_BYTES,"ROM file size");}
 Tile512 read(U id){require(id<COUNT,"tile range");Tile512 t{};f.seekg(std::streamoff(id*512));f.read(reinterpret_cast<char*>(t.data()),512);require(bool(f),"ROM read");++reads;return t;}
 Tile512 checked(U id){auto enc=read(id);auto t=decode_tile(enc);require(t==ref_decode(enc)&&t==asset(id,code),"asset mismatch");return t;}
 Program program(){auto t=checked(0);Bytes b(t.begin(),t.begin()+code.size());require(b==code&&(U(t[500])|(U(t[501])<<8))==active_bank,"program bytes and bank ID");Reader r{b};Program p;while(r.p<b.size()){B op=r.byte(),a=r.byte(),bb=r.byte(),c=r.byte();require(op<=B(Op::HALT)&&a<16&&bb<16&&c<16,"instruction fields");p.push_back({Op(op),a,bb,c,r.word()});}return p;}
};
// A key determines every procedural material byte; exact encoded representatives.
size_t material_class(U id){U s=mix64(id+active_bank*COUNT);return (((s%4)*4+((s>>5)%4))*3+((s>>10)%3))*8+(s&7);}
struct Dictionary{std::array<Tile512,384> tiles{};std::array<bool,384> seen{};Tile512 program;const Bytes& code;Dictionary(const Bytes& c):program(fast_encode(asset(0,c))),code(c){}
 const Tile512& get(U id){if(!id)return program;size_t k=material_class(id);if(!seen[k]){tiles[k]=fast_encode(asset(id,code));require(tiles[k]==encode_tile(asset(id,code)),"dictionary codec");seen[k]=true;}return tiles[k];}};
void create_rom(const fs::path& p,const Bytes& code){std::ofstream f(p,std::ios::binary|std::ios::trunc);require(bool(f),"ROM create");Dictionary d(code);std::vector<B> chunk(512*4096);for(U id=0;id<COUNT;){U n=std::min(U(4096),COUNT-id);for(U j=0;j<n;++j)std::memcpy(chunk.data()+512*j,d.get(id+j).data(),512);f.write(reinterpret_cast<const char*>(chunk.data()),n*512);id+=n;}f.close();require(bool(f)&&fs::file_size(p)==ROM_BYTES,"ROM write");}
void verify_rom(const fs::path& p,const Bytes& code){std::ifstream f(p,std::ios::binary);Dictionary d(code);std::vector<B> chunk(512*4096);for(U id=0;id<COUNT;){U n=std::min(U(4096),COUNT-id);f.read(reinterpret_cast<char*>(chunk.data()),n*512);require(bool(f),"ROM read");for(U j=0;j<n;++j)require(std::memcmp(chunk.data()+512*j,d.get(id+j).data(),512)==0,"full ROM verification");id+=n;}require(f.peek()==EOF,"ROM trailing data");}
U material(const Tile512& t,int q){U r=0,g=0,b=0;for(int z=0;z<8;++z)for(int y=0;y<4;++y)for(int x=0;x<4;++x){B v=t[x+4*(q&1)+8*(y+4*(q>>1))+64*z];r+=(v>>5)*255/7;g+=((v>>2)&7)*255/7;b+=(v&3)*85;}return ((r/128)<<16)|((g/128)<<8)|(b/128);}
U tile_id(int x,int z,int sector){if(x==7&&z==7&&sector==11)return COUNT-1;return 1+(U(sector)*163001+U(z*8+x)*24731)%(COUNT-1);}
