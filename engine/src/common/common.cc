// Error reporting and logging (common.h, check.h).
#include "common.h"

#include <cstdarg>
#include <cstdio>

namespace q27 {

void fail(const std::string& msg) { throw std::runtime_error(msg); }

void log(const char* fmt, ...) {
  va_list ap;
  va_start(ap, fmt);
  fprintf(stderr, "[q27] ");
  vfprintf(stderr, fmt, ap);
  fprintf(stderr, "\n");
  va_end(ap);
}

}  // namespace q27
