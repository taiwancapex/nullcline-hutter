// Stand-in for upstream src/meld.h, which only prints an error code and exits.
#pragma once
#include <cstdio>
#include <cstdlib>
[[noreturn]] inline void msg_stop(int n) { std::fprintf(stderr, "E%d\n", n); std::exit(1); }
