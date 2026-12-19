// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.
#pragma once
#include <array>
#include <cstdint>
#include <ctime>
#include <stdexcept>

namespace rv_test {
// Local host latency only. Callers own admission, stream identity, diagnosis,
// and the full readback and retirement protocol. No transport or retry here.
struct Timing {
  int64_t resolution_ns{}, begin_ns{}, returned_ns{}, waited_ns{};
  std::array<int, 5> status{{-1, -1, -1, -1, -1}};
  unsigned entered{}, returned{};
};

inline int64_t raw_ns(bool resolution = false) {
  timespec t{};
  int rc = resolution ? clock_getres(CLOCK_MONOTONIC_RAW, &t)
                      : clock_gettime(CLOCK_MONOTONIC_RAW, &t);
  if (rc) throw std::runtime_error("monotonic clock unavailable");
  return int64_t(t.tv_sec) * 1000000000LL + t.tv_nsec;
}

template <class Start, class Sync, class Create, class Record, class Wait>
void measure(Timing& result, Start start, Sync sync, Create create, Record record, Wait wait) {
  if (result.entered || result.returned) throw std::logic_error("timer already consumed");
  result.resolution_ns = raw_ns(true);
  auto step = [&](unsigned i, auto action) {
    ++result.entered;
    if (i == 0) result.begin_ns = raw_ns();
    int rc = static_cast<int>(action());
    if (i == 0) result.returned_ns = raw_ns();
    if (i == 4) result.waited_ns = raw_ns();
    ++result.returned;
    result.status[i] = rc;
    if (rc != 0) throw std::runtime_error("host API failure");
  };
  step(0, start);
  step(1, sync);
  step(2, create);
  step(3, record);
  step(4, wait);
  if (result.resolution_ns < 1 || result.returned_ns < result.begin_ns ||
      result.waited_ns < result.returned_ns)
    throw std::runtime_error("clock order");
}
}  // namespace rv_test
