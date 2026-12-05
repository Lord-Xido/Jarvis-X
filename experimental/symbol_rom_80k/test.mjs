import {selftest,read} from "./symbol_rom.mjs";
import {writeFileSync} from "node:fs";
console.log(JSON.stringify(selftest(),null,2));
writeFileSync("generated.cpp",read(0n,64*128)+"static_assert(jx_0000000000000000 == 0x9e3779b97f4a7c15ULL);\nint main(){return jx_0000000000000001 == (jx_0000000000000000 ^ 1ULL) ? 0 : 1;}\n",{flag:"wx"});
