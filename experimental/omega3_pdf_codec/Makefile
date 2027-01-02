CXX ?= g++
CXXFLAGS ?= -O2 -Wall -Wextra -Wpedantic -Werror
LDLIBS += -lz -lcrypto

jxpdf: jxpdf.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -std=c++17 $< $(LDFLAGS) $(LDLIBS) -o $@

.PHONY: test clean
test: jxpdf
	python3 test_codec.py ./jxpdf

clean:
	rm -f jxpdf
