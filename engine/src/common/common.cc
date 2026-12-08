// Error reporting and logging (common.h, check.h).
#include "common.h"

#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <set>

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

const char* qjet_env(const char* name, const char* legacy) {
  // (an empty value is unset: compose passes every documented variable, as NAME: ${NAME:-})
  if (const char* v = getenv(name); v && *v) return v;
  std::string old;
  if (legacy) {
    old = legacy;
  } else {
    if (strncmp(name, "QJET_", 5) != 0) return nullptr;
    old = std::string("Q27_") + (name + 5);
  }
  const char* v = getenv(old.c_str());
  if (v && !*v) v = nullptr;
  if (v) {
    static std::mutex mu;
    static std::set<std::string> warned;
    std::lock_guard<std::mutex> lock(mu);
    if (warned.insert(old).second) log("%s is deprecated, use %s (the old name will be removed)", old.c_str(), name);
  }
  return v;
}

}  // namespace q27
