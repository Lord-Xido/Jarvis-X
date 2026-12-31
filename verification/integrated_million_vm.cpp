// Single-process integration: include the generated million_instruction_vm.cpp and engine.cpp
// Build: g++ -std=c++17 -O2 integrated.cpp -lz -lcrypto -o integrated
// Requires the generated 1,000,033-line million_instruction_vm.cpp artifact.
#define main million_vm_original_main
#include "million_instruction_vm.cpp"
#undef main
#define main codec_original_main
#include "engine.cpp"
#undef main
int main(){
 try {
  Bytes input; input.reserve(COUNT*4);
  for(std::uint32_t w:instructions) for(int b=0;b<4;b++) input.push_back(Byte(w>>(8*b)));
  save("jx_million_payload.bin",input);
  encode("jx_million_payload.bin","jx_million_payload.jx3d");
  auto decoded=decode("jx_million_payload.jx3d");
  if(decoded!=input)throw std::runtime_error("roundtrip mismatch");
  std::uint64_t state=0x123456789abcdef0ULL;
  for(size_t i=0;i<COUNT;i++){
   std::uint32_t w=0;
   for(int b=0;b<4;b++)w|=std::uint32_t(decoded[4*i+b])<<(8*b);
   state=apply(state,w);
  }
  if(state!=10469318036826752937ULL)throw std::runtime_error("oracle mismatch");
  std::cout<<"INTEGRATED PASS instructions="<<COUNT<<" bytes="<<decoded.size()<<" state="<<state<<"\n";
  swarm(12,true);
  return 0;
 }catch(const std::exception& e){std::cerr<<"FAIL "<<e.what()<<"\n";return 1;}
}
