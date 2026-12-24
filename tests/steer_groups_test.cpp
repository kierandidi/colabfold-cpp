// Both sampling modes must keep even a singleton tail inside its own group.
#include "bioemu2/src/steer.h"
#include <cassert>
#include <numeric>

int main() {
  using namespace be2steer;
  for (const auto& cfg : {std::pair<int, int>{5, 2}, {4, 2}, {2, 5}, {1, 1}}) {
    const int particles = cfg.first, group = cfg.second;
    const int groups = (particles + group - 1) / group;
    Particles coords(particles, {0, 0, 0, 1, 0, 0, 0, 1, 0});
    Draws draws;
    int calls = 0;
    draws.x0 = [&] { return coords; };
    draws.step = [&](int, auto& rot, auto& trans, auto& eps) {
      rot.assign(particles, {1,0,0,0,1,0,0,0,1}); trans.assign(particles, {});
      eps.assign(particles, std::vector<double>(9));
    };
    draws.uniform = [&](int, int count) {
      assert(count == groups); ++calls; return std::vector<double>(count, 0.5);
    };
    const std::vector<double> mask(3, 1);
    SteerSettings o; o.steps = 3; o.groupSize = group; o.gdSteps = 0;
    std::vector<TraceRow> trace;
    steeredSample([](auto& x, double, auto*) { return x; }, {}, mask, particles, draws, o, {}, nullptr, &trace);
    assert(trace.size() == 3 && calls == 2);
    for (auto& row : trace) for (int i = 0; i < particles; ++i) {
      assert(row.idx[i] == i);
      assert(row.w[i] == 1.0 / std::min(group, particles - i / group * group));
    }
    calls = 0;
    FkcSettings fkc; fkc.steps = 3; fkc.groupSize = group;
    int nonFinite = -1;
    fkcSample([&](auto& x, double, auto*, double) {
      return DenoisedGrad{x, Particles(particles, std::vector<double>(9)), std::vector<double>(particles), 0};
    }, {}, mask, particles, draws, fkc, {}, nullptr, nullptr, &nonFinite);
    assert(calls == 1 && nonFinite == -1);  // uniform weights: ESS=1, only the last step resamples
  }
  auto weights = groupedSoftmax({0,1,.5,-.5,2}, 2);
  assert(weights[4] == 1 && weights[0] == weights[3] && weights[1] == weights[2]);
  assert((systematicResample(weights, 2, {.9,.9,.9}) == std::vector<int>{1,1,2,3,4}));
}
