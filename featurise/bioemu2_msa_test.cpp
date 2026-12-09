// Offline regression checks: no CCD, weights or GPU required.
// c++ -std=c++17 -O2 -ffp-contract=off -pthread featurise/bioemu2_msa_test.cpp -ldl -o /tmp/bioemu2_msa_test
#include "bioemu2_features.h"
#include "msa.h"
#include <cassert>
#include <iostream>

using namespace lf::bioemu2;
struct Input { std::string sequence, unpaired, paired; };

Features features(const std::vector<Input>& inputs, int cap = MAX_SEQS) {
  Features f;
  std::vector<detail::ChainInfo> chains;
  int tokens = 0;
  for (size_t i = 0; i < inputs.size(); ++i) {
    const auto& in = inputs[i];
    detail::ChainInfo c;
    c.kind = "protein";
    c.payload = in.sequence;
    c.from = tokens;
    c.to = tokens + (int)in.sequence.size();
    c.chain.id = std::string(1, 'A' + (char)i);
    c.chain.sequence = in.sequence;
    c.chain.hasUnpaired = true;
    c.chain.unpairedMsa = in.unpaired;
    c.chain.hasPaired = !in.paired.empty();
    c.chain.pairedMsa = in.paired;
    for (int r = 0; r < (int)in.sequence.size(); ++r) {
      f.tokenIdxAtAtom.push_back(tokens++);
      f.residueIdx.push_back(r);
    }
    chains.push_back(c);
  }
  msaFeatures(f, chains, tokens, cap);
  return f;
}

void rejects(const std::vector<Input>& inputs, const std::string& reason) {
  try { features(inputs); }
  catch (const std::runtime_error& e) {
    assert(std::string(e.what()).find(reason) != std::string::npos);
    return;
  }
  throw std::runtime_error("Expected refusal: " + reason);
}

void row(const Features& f, int at, const std::string& expected, int paired) {
  int width = (int)expected.size();
  for (int i = 0; i < width; ++i) {
    assert(f.ints.at("msa")[at * width + i] == protCode(expected[i]));
    assert(f.ints.at("msa_paired")[at * width + i] == paired);
  }
}

int main() {
  // Both native parsers retain their own alphabets and insertion counts.
  for (const std::string bad : {">q\nAA\n>hit\nA\n", ">q\nAA\n>hit\nAAA\n",
                          ">q\nA-A\n", ">q\nAV\n"})
    rejects({{"AA", bad, ""}}, bad.find("hit") == std::string::npos ? "not its sequence" : "aligned length");
  const auto inserted = features({{"AA", ">q\nAA\n>hit\nAggA\n", ""}});
  row(inserted, 1, "AA", 0);
  assert(inserted.ints.at("has_deletion")[3] == 1);
  assert(inserted.floats.at("deletion_value")[3] > 0);
  features({{"XJBZOU", ">q\nXJBZOU\n>hit\nXJbzBZOU\n", ""}});
  lf::validateA3mQuery(">q\nBZUJO\n>hit\nDggECXX\n", "DECXX");
  lf::validateA3mQuery(">q\nACGUN\n>hit\nACggGU-\n", "ACGUN", true);
  lf::Alignment mixed; mixed.present = true; mixed.single = ">q\nBUACGU\n";
  std::vector<std::string> kinds = {"protein", "protein", "rna", "rna", "rna", "rna"};
  std::string query = "DCACGU";
  const auto mixedRows = lf::af3MsaFromA3m(mixed, &kinds, 0, nullptr, false, false, false, -1, &query);
  assert((mixedRows.msa[0] == std::vector<int8_t>{3, 4, 22, 24, 23, 25}));
  for (const char* bad : {">q\nAV\n", ">q\nAA\n>hit\nA\n", ">q\nAA\n>hit\nAAA\n", ">q\nA-\n"}) {
    bool refused = false;
    try { lf::validateA3mQuery(bad, "AA"); } catch (const std::runtime_error&) { refused = true; }
    assert(refused);
  }
  const Input a{"AA", ">q\nAA\n", ">q\nAA\n>p\nAV\n"};
  const Input b{"GG", ">q\nGG\n", ">q\nGG\n>p\nGI\n"};
  rejects({a, {"GG", ">q\nGG\n", ""}}, "every protein chain");
  rejects({{"AA", a.unpaired, a.paired + ">p2\nAL\n"}, b}, "equal row counts");
  rejects({{"AA", a.unpaired, ">q\nVV\n>p\nAV\n"}, b}, "not its sequence");
  rejects({a}, "use unpaired MSAs");
  rejects({a, a}, "use unpaired MSAs");
  for (const char* bad : {">q\nAA\n>p\nA\n", ">q\nAA\n>p\nAAA\n"})
    rejects({{"AA", a.unpaired, bad}, b}, "aligned length");

  auto gaps = features({{"AA", a.unpaired, a.paired + ">p2\nAL\n"},
                        {"GG", b.unpaired, ">q\nGG\n>p1\n--\n>p2\nGI\n"}});
  assert(gaps.msaRows == 3);
  row(gaps, 0, "AAGG", 1);
  row(gaps, 1, "AV--", 0);
  row(gaps, 2, "ALGI", 1);

  Input ag{"AA", ">q\nAA\n>hit\nAG\n", ""};
  auto unequal = features({ag, {"AA", a.unpaired, ""}});
  assert(unequal.msaRows == 2);
  row(unequal, 1, "AG--", 0);
  auto distinct = features({ag, {"AA", ">q\nAA\n>hit\nAT\n", ""}});
  assert(distinct.msaRows == 3);
  row(distinct, 1, "AG--", 0);
  row(distinct, 2, "--AT", 0);
  auto identical = features({ag, ag});
  assert(identical.msaRows == 2);
  row(identical, 1, "AGAG", 1);

  std::string deep = a.unpaired;
  for (int i = 0; i < 999; ++i) deep += ">hit\nAG\n";
  auto retained = features({{"AA", deep, ""}, {"GG", b.unpaired, ""}});
  assert(retained.msaRows == 1000);
  row(retained, 999, "AG--", 0);
  auto capped = features({{"AA", deep, ""}, {"GG", b.unpaired + ">hit\nGL\n>hit2\nGI\n", ""}}, 5);
  assert(capped.msaRows == 5);
  row(capped, 1, "AG--", 0);
  row(capped, 2, "--GL", 0);
  row(capped, 3, "AG--", 0);
  row(capped, 4, "--GI", 0);
  std::cout << "BioEmu MSA contracts passed\n";
}
