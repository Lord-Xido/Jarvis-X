#include <cstdint>
#include <iostream>
#include <vector>
#include <array>
static bool get(uint32_t& v){unsigned char b[4];if(!std::cin.read((char*)b,4))return false;v=uint32_t(b[0])|(uint32_t(b[1])<<8)|(uint32_t(b[2])<<16)|(uint32_t(b[3])<<24);return true;}
int main(){uint32_t n;if(!get(n)||n>100000)return 1;std::array<uint32_t,8> p;for(auto& x:p)if(!get(x))return 1;std::vector<uint32_t> out(n);for(auto& v:out){v=p[0];for(unsigned j=0;j<7;j++){uint32_t x;if(!get(x))return 1;v+=p[j+1]*x;}}if(std::cin.peek()!=EOF)return 1;for(auto v:out){unsigned char b[4];for(unsigned j=0;j<4;j++)b[j]=uint8_t(v>>(8*j));std::cout.write((char*)b,4);}return std::cout?0:1;}
