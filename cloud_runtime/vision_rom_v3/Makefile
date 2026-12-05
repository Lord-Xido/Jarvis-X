CXX ?= g++
all: libjx.so vision_quine
libjx.so: codec.cpp
	$(CXX) -std=c++17 -O3 -fPIC -shared $< -o $@
vision_quine: vision_quine.cpp
	$(CXX) -std=c++17 -O3 $< -o $@ $$(pkg-config --cflags --libs poppler-cpp poppler openssl zlib)
