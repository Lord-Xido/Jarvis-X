#pragma once
// Included after recursive.cpp. One byte per voxel; separate 64-bit word RAM.
struct ROM3D {
    std::map<Key,Packed> tiles;
    static XYZ tile(XYZ p) { for(auto& a:p) {require(a<N,"ROM coordinate");a/=8;} return p; }
    static size_t lane(XYZ p) {return p[0]%8+8*(p[1]%8)+64*(p[2]%8);}
    static void advance(XYZ& p) {for(auto& a:p) {if(++a<N)return;a=0;}}
    void install(XYZ p,const Bytes& code) {
        std::map<Key,Bytes> staging;
        for(B b:code) {auto k=encode(tile(p));auto it=staging.find(k);if(it==staging.end()){auto old=tiles.find(k);it=staging.emplace(k,old==tiles.end()?Bytes(512):unfold(old->second)).first;}it->second[lane(p)]=b;advance(p);}
        auto next=tiles;for(auto& [k,t]:staging){if(std::all_of(t.begin(),t.end(),[](B b){return b==0;}))next.erase(k);else {auto packed=fold(t);require(unfold(packed)==t,"ROM tile reconstruction");next[k]=std::move(packed);}}tiles.swap(next);
    }
    Bytes fetch(XYZ p,size_t count) const {
        require(count<=12000000,"ROM fetch limit");Bytes out;out.reserve(count);std::map<Key,Bytes> cache;
        for(size_t i=0;i<count;++i){auto k=encode(tile(p));auto it=cache.find(k);if(it==cache.end()){auto old=tiles.find(k);it=cache.emplace(k,old==tiles.end()?Bytes(512):unfold(old->second)).first;}out.push_back(it->second[lane(p)]);advance(p);}return out;
    }
    Program program(XYZ p,size_t count,U expected) const {
        require(count%12==0,"ROM instruction alignment");auto raw=fetch(p,count);require(digest(raw)==expected,"ROM program checksum");Reader r{raw};Program code;while(r.p<raw.size()){B op=r.byte(),a=r.byte(),b=r.byte(),c=r.byte();require(op<=B(Op::HALT)&&a<16&&b<16&&c<16,"ROM instruction fields");code.push_back({Op(op),a,b,c,r.word()});}return code;
    }
};
void hyper_tests(){
    require(N==1000000000000ULL,"axis size");
    U seed=47;for(int i=0;i<10000;i++){XYZ p;for(auto& x:p){seed=seed*6364136223846793005ULL+1;x=seed%N;}require(decode(encode(p))==p,"120-bit address");}
    XYZ far{N-1,N-1,N-1};auto k=encode(far);require(k.hi>>32&&decode(k)==far,"high Morton bits");
    ROM3D r; Bytes b(1027);for(size_t i=0;i<b.size();i++)b[i]=B(i*13+1);r.install(far,b);require(r.fetch(far,b.size())==b,"wrapped byte stream");require(r.fetch({12345,23456,34567},512)==Bytes(512),"zero default ROM");
    r.install(far,Bytes(b.size()));require(r.tiles.empty(),"zero tile deallocation");
    Snapshot s;s.p={{Op::LI,1,0,0,N-1},{Op::LI,2,0,0,0x123456789abcdef0ULL},{Op::STORE,2,1,1,1},{Op::LOAD,3,1,1,1},{Op::CHECK,2,3},{Op::HALT}};
    require(inward(s).ok&&s.vm.s.ram.load(far)==0x123456789abcdef0ULL,"high RAM bytecode transaction");
    require(deserialize(serialize(s)).vm.s.ram.load(far)==0x123456789abcdef0ULL,"high RAM snapshot");
    std::cout<<"PASS: 10000 120-bit roundtrips; high RAM transaction/snapshot; ROM wrap, zero-default and deallocation\n";
}
