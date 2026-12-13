#pragma once
using FastTile=std::array<B,512>;
constexpr auto lanes=[](){std::array<int,512> m{};for(int i=0;i<512;++i)m[i]=mi(i);return m;}();
U getrow(const B* p){U v=0;std::memcpy(&v,p,8);return v;}
void putrow(B* p,U v){std::memcpy(p,&v,8);}
bool little(){U u=1;return *reinterpret_cast<const B*>(&u)==1;}
FastTile fast_encode(FastTile t){
 if(!little()){for(int s:{1,8,64})for(int i=511;i>=0;--i)if((i/s)%8)t[i]^=t[i-s];}
 else {for(int i=0;i<512;i+=8){U v=getrow(t.data()+i);putrow(t.data()+i,v^(v<<8));}
 for(int s:{8,64})for(int i=504;i>=0;i-=8)if((i/s)%8)putrow(t.data()+i,getrow(t.data()+i)^getrow(t.data()+i-s));}
 FastTile o{};for(int i=0;i<512;++i)o[lanes[i]]=t[i];return o;
}
FastTile fast_decode(const FastTile& t){FastTile a{};for(int i=0;i<512;++i)a[i]=t[lanes[i]];
 if(!little()){for(int s:{64,8,1})for(int i=0;i<512;++i)if((i/s)%8)a[i]^=a[i-s];}
 else {for(int s:{64,8})for(int i=0;i<512;i+=8)if((i/s)%8)putrow(a.data()+i,getrow(a.data()+i)^getrow(a.data()+i-s));
 for(int i=0;i<512;i+=8){U v=getrow(a.data()+i);v^=v<<8;v^=v<<16;v^=v<<32;putrow(a.data()+i,v);}}return a;
}
