// A chemical component from the CCD, as shared/af3/featurise/ccd-component.js reads one: its heavy atoms with
// ideal coordinates, its bonds, its parent - and the two reshapings the featuriser makes of one (a residue's
// leaving atoms dropped, several bonded components as one ligand chain). Fetched from the RCSB, as the page
// fetches it, into a cache (--ccd-dir=<dir>, default ~/.cache/localfold/ccd) - or, given a local CCD file
// (--ccd=<components.cif[.gz]>, wwPDB's whole dictionary; `fetch-weights ccd` downloads it), read from that alone.
#pragma once
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <array>
#include <map>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <regex>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <vector>

#include "cif_lines.h"
#include "jsnum.h"
#include "tables.h"
#include "ccd_metal.h"

namespace lf {

struct CompAtom {
  std::string name;
  int element = 0;
  double charge = 0;
  bool leaving = false;
  bool stereo = false;             // a CCD stereocentre, pdbx_stereo_config R or S (featurise.h chiralKeysOf)
  double x = 0, y = 0, z = 0;
  int componentSlot = -1;          // polymerResidue's: the atom's index in its component
};
struct CompBond { int from, to, order; };
// a bond the job declares (bondedAtomPairs), by chain (asym, from 0), residue (from 1) and atom name
struct BondEnd { int asym; int residue; bool hasAtom; std::string atom; };
struct DeclaredBond { BondEnd from, to; int linkOrder = 1; };   // (the job's bondedAtomOrders - rf3's link chemistry)
// the whole CCD bond graph, hydrogens included (rf3's declaredBondCharge; ccd-component.js graph)
struct CompGraph {
  std::vector<std::string> names, elements; std::vector<bool> leaving;
  std::vector<int> charges;                        // each atom's formal charge, int(float(c)), else 0 (rf3's link chemistry)
  std::vector<std::array<std::string, 3>> bonds;   // atom_id_1, atom_id_2, value_order (upper-cased)
  std::vector<bool> aromatic;                      // each bond's pdbx_aromatic_flag
  bool fromCcd = false;                            // read from a CCD entry (parseCcdComponent), not built
  bool hasConformer = false;                       // conformer: every atom's ideal coordinates, else its model ones,
  std::vector<std::array<double, 3>> conformer;    // else none (featurise.h componentStereoCentres; ccd-component.js)
};
struct CompPart { std::string code; int from, count; bool glycan = false; CompGraph graph; std::string type, oneLetter; bool fromUser = false; };
struct Component {
  std::string code;
  std::vector<CompAtom> atoms;
  std::vector<CompBond> bonds;
  std::string parent;              // "" is null
  std::string type;                // upper-cased _chem_comp.type; empty when unknown
  std::vector<CompPart> residues;  // ligandChain's; empty for one component
  bool smiles = false;             // built from a SMILES (shared/chem), not read from the dictionary
  std::string smilesText;          // ...and that SMILES, for a family that names its atoms by canonical rank
  bool glycan = false;             // _chem_comp.type names a saccharide (parseCcdComponent)
  std::string oneLetter;           // _chem_comp.one_letter_code, "" for ? or absent
  CompGraph graph;
  bool standard = false;           // a standard residue rf3 atomises for its ligand bond (featurise.js)
  bool fromUser = false;           // read from the job's userCCD
};

inline std::string trimWs(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && std::isspace((unsigned char)s[a])) ++a;
  while (b > a && std::isspace((unsigned char)s[b - 1])) --b;
  return s.substr(a, b - a);
}
inline std::string upper(std::string s) { for (auto& c : s) c = (char)std::toupper((unsigned char)c); return s; }
inline std::vector<std::string> splitLines(const std::string& text) {   // text.split(/\r?\n/)
  std::vector<std::string> out;
  size_t start = 0;
  for (size_t i = 0; i <= text.size(); ++i) {
    if (i == text.size() || text[i] == '\n') {
      size_t end = i;
      if (end > start && text[end - 1] == '\r') --end;
      out.push_back(text.substr(start, end - start));
      start = i + 1;
    }
  }
  return out;
}
// a quoted value's quotes (an unquoted C1' keeps its prime)
inline std::string stripQuotes(std::string v) {
  if (v.empty() || (v[0] != '\'' && v[0] != '"')) return v;
  v.erase(0, 1);
  if (!v.empty() && (v.back() == '\'' || v.back() == '"')) v.pop_back();
  return v;
}
// a line's values: a quoted one ends at the first such quote that a space follows ('C1'' is C1')
inline std::vector<std::string> cifFields(const std::string& line) {
  std::vector<std::string> out;
  size_t i = 0;
  while (i < line.size()) {
    char c = line[i];
    if (c == '\'' || c == '"') {
      size_t close = line.find(c, i + 1);
      while (close < line.size() - 1 && !std::isspace((unsigned char)line[close + 1])) close = line.find(c, close + 1);
      if (close != std::string::npos) { out.push_back(line.substr(i, close - i + 1)); i = close + 1; continue; }
    }
    if (std::isspace((unsigned char)c)) { ++i; continue; }
    size_t j = i;
    while (j < line.size() && !std::isspace((unsigned char)line[j])) ++j;
    out.push_back(line.substr(i, j - i));
    i = j;
  }
  return out;
}
inline std::vector<std::string> splitCifDataBlocks(const std::string& text) {
  std::vector<size_t> starts;
  bool inSemi = false;
  for (size_t at = 0; at < text.size();) {
    size_t nl = text.find('\n', at);
    size_t end = nl == std::string::npos ? text.size() : nl;
    bool semi = at < end && text[at] == ';';
    if (inSemi) {
      if (semi) inSemi = false;
    } else if (semi) {
      inSemi = true;
    } else {
      size_t p = at;
      while (p < end && (text[p] == ' ' || text[p] == '\t')) ++p;
      if (end - p >= 5 && cif_detail::ciStartsWith(std::string_view(text).substr(p, end - p), "data_"))
        starts.push_back(at);
    }
    at = nl == std::string::npos ? text.size() : nl + 1;
  }
  std::vector<std::string> out;
  for (size_t i = 0; i < starts.size(); ++i)
    out.push_back(text.substr(starts[i], (i + 1 < starts.size() ? starts[i + 1] : text.size()) - starts[i]));
  return out;
}
struct CifLoop { std::vector<std::string> columns; std::vector<std::vector<std::string>> rows; };
inline CifLoop loopOf(const std::string& text, const std::string& prefix) {
  CifLoop loop;
  std::vector<std::pair<std::string, std::string>> single;
  std::vector<std::string> fields;   // (the row so far: it may run over several lines)
  bool inHeader = false, inBody = false, loopHeader = false;
  auto cell = [&](const std::string& v) {
    inBody = true;
    fields.push_back(v);
    if (fields.size() == loop.columns.size()) { loop.rows.push_back(fields); fields.clear(); }
  };
  size_t pos = 0;
  const std::string tagPrefix = upper(prefix) + ".";
  auto isEnd = [&](std::string_view sv) {
    if (sv.empty()) return false;
    if (sv[0] == '_') return true;
    const auto kw = upper(std::string(sv.substr(0, std::min<size_t>(5, sv.size()))));
    const bool endWord = sv.size() == 5 || (sv.size() > 5 && std::isspace((unsigned char)sv[5]));
    const bool isGlobal = sv.size() >= 7 && upper(std::string(sv.substr(0, 7))) == "GLOBAL_" &&
                          (sv.size() == 7 || std::isspace((unsigned char)sv[7]));
    return kw == "DATA_" || kw == "SAVE_" || isGlobal ||
           (kw == "STOP_" && endWord) || (kw == "LOOP_" && endWord);
  };
  while (pos <= text.size()) {
    const auto raw = cif_detail::nextRawLine(text, pos);
    if (!raw.empty() && raw.front() == ';') {
      std::string block(raw.substr(1));
      if (!block.empty() && block.back() == '\r') block.pop_back();
      bool closed = false;
      std::string_view afterClose;
      while (pos <= text.size()) {
        const auto next = cif_detail::nextRawLine(text, pos);
        if (!next.empty() && next.front() == ';') {
          closed = true;
          afterClose = cif_detail::trimView(next.substr(1));
          break;
        }
        std::string lineStr(next);
        if (!lineStr.empty() && lineStr.back() == '\r') lineStr.pop_back();
        if (!block.empty()) block += '\n';
        block += lineStr;
      }
      if (!closed) throw std::runtime_error(prefix + " has an unterminated mmCIF text field");
      if (!inHeader) continue;
      if (loopHeader) {
        cell(trimWs(block));
        if (!afterClose.empty() && afterClose[0] != '#') {
          if (isEnd(afterClose)) break;
          for (const auto& f : cifFields(std::string(afterClose))) {
            if (f[0] == '#') break;
            cell(stripQuotes(f));
          }
        }
      } else {
        if (single.empty() || single.back().first != loop.columns.back())
          single.emplace_back(loop.columns.back(), trimWs(block));
        if (!afterClose.empty() && afterClose[0] != '#') {
          const auto afterStr = std::string(afterClose);
          if (upper(afterStr.substr(0, std::min(afterStr.size(), tagPrefix.size()))) == tagPrefix) {
            auto parts = cifFields(afterStr);
            if (!parts.empty()) {
              std::string col = parts[0].substr(tagPrefix.size());
              loop.columns.push_back(col);
              if (parts.size() > 1 && parts[1][0] != '#') single.emplace_back(col, stripQuotes(parts[1]));
            }
          } else if (isEnd(afterClose)) {
            break;
          }
        }
      }
      continue;
    }
    std::vector<std::string_view> tags;
    if (cif_detail::loopColumns(text, raw, pos, tags)) {
      if (!loop.columns.empty()) break;
      if (tags.empty() || !cif_detail::ciStartsWith(tags.front(), tagPrefix)) continue;
      for (auto tag : tags) {
        if (!cif_detail::ciStartsWith(tag, tagPrefix)) throw std::runtime_error(prefix + ": mixed categories in loop");
        loop.columns.emplace_back(tag.substr(tagPrefix.size()));
      }
      inHeader = true;
      loopHeader = true;
      continue;
    }
    std::string trimmed(cif_detail::trimView(raw));
    if (trimmed.empty() || trimmed[0] == '#') continue;   // (a blank line or a comment does not end a loop)
    if (trimmed.size() > prefix.size() && trimmed[prefix.size()] == '.' &&
        upper(trimmed.substr(0, prefix.size())) == upper(prefix)) {
      if (inBody) break;
      const auto parts = cifFields(trimmed.substr(prefix.size() + 1));
      if (parts.empty()) continue;
      loop.columns.push_back(parts[0]);
      loopHeader = false;
      inHeader = true;
      if (parts.size() > 1 && parts[1][0] != '#') {
        std::string joined;
        for (size_t k = 1; k < parts.size() && parts[k][0] != '#'; ++k) {
          if (k > 1) joined += ' ';
          joined += parts[k];
        }
        single.emplace_back(parts[0], stripQuotes(std::move(joined)));
      }
      continue;
    }
    if (!inHeader) continue;
    const auto keyword = upper(trimmed.substr(0, 5));
    const bool endWord = trimmed.size() == 5 || (trimmed.size() > 5 && std::isspace((unsigned char)trimmed[5]));
    if (trimmed[0] == '_' || keyword == "DATA_" || (keyword == "STOP_" && endWord)) break;
    if (!loopHeader && !single.empty() && single.back().first == loop.columns.back()) continue;
    for (const auto& f : cifFields(trimmed)) {
      if (f[0] == '#') break;
      if (!loopHeader) { single.emplace_back(loop.columns.back(), stripQuotes(f)); break; }
      cell(stripQuotes(f));
    }
  }
  if (!fields.empty())
    throw std::runtime_error(prefix + " row " + std::to_string(loop.rows.size() + 1) + " does not have one value for each of the " + std::to_string(loop.columns.size()) + " columns");
  if (loop.rows.empty() && !single.empty()) {
    std::vector<std::string> row;
    for (auto& item : loop.columns) {
      std::string v;
      for (auto& [k, val] : single) if (k == item) { v = val; break; }
      row.push_back(std::move(v));   // Quotes in a semicolon field are literal.
    }
    loop.rows.push_back(row);
  }
  return loop;
}
// Read a scalar value outside comments, loop headers and unrelated text fields, falling back to
// the first row of a `<prefix>` `loop_` table (matching shared/af3/featurise/ccd-component.js chemCompValue).
inline std::string cifValue(const std::string& text, const std::string& key) {
  for (size_t pos = 0; pos <= text.size(); ) {
    const auto raw = cif_detail::nextRawLine(text, pos);
    if (!raw.empty() && raw.front() == ';') { cif_detail::skipTextField(text, pos); continue; }
    std::vector<std::string_view> tags;
    if (cif_detail::loopColumns(text, raw, pos, tags)) continue;
    const auto line = cif_detail::trimView(raw);
    if (line.empty() || line[0] == '#' || !cif_detail::ciStartsWith(line, key)) continue;
    if (line.size() > key.size() && !std::isspace((unsigned char)line[key.size()])) continue;
    const auto fields = cifFields(std::string(line.substr(key.size())));
    if (!fields.empty() && fields[0][0] != '#') return stripQuotes(fields[0]);
    while (pos <= text.size()) {
      const auto next = cif_detail::nextRawLine(text, pos);
      if (!next.empty() && next.front() == ';') {
        std::string block(next.substr(1));
        if (!block.empty() && block.back() == '\r') block.pop_back();
        bool closed = false;
        while (pos <= text.size()) {
          const auto nl = cif_detail::nextRawLine(text, pos);
          if (!nl.empty() && nl.front() == ';') { closed = true; break; }
          std::string lineStr(nl);
          if (!lineStr.empty() && lineStr.back() == '\r') lineStr.pop_back();
          if (!block.empty()) block += '\n';
          block += lineStr;
        }
        if (!closed) throw std::runtime_error(key + " has an unterminated mmCIF semicolon text block");
        return trimWs(block);
      }
      const auto nextTrimmed = cif_detail::trimView(next);
      if (nextTrimmed.empty() || nextTrimmed[0] == '#') continue;
      const auto nextKw = upper(std::string(nextTrimmed.substr(0, 5)));
      const bool nextLoop = nextKw == "LOOP_" && (nextTrimmed.size() == 5 || std::isspace((unsigned char)nextTrimmed[5]));
      if (nextTrimmed[0] == '_' || nextLoop || nextKw == "DATA_") break;
      const auto nextFields = cifFields(std::string(nextTrimmed));
      if (!nextFields.empty() && nextFields[0][0] != '#') return stripQuotes(nextFields[0]);
      break;
    }
  }
  const size_t dot = key.find('.');
  if (dot != std::string::npos && dot > 0 && dot + 1 < key.size()) {
    const std::string prefix = key.substr(0, dot);
    const std::string fieldUpper = upper(key.substr(dot + 1));
    const CifLoop loop = loopOf(text, prefix);
    if (!loop.rows.empty()) {
      for (size_t idx = 0; idx < loop.columns.size(); ++idx)
        if (upper(loop.columns[idx]) == fieldUpper) return loop.rows[0][idx];
    }
  }
  return "";
}

inline int elementNumber(const std::string& symbol) {      // ELEMENT_SYMBOLS.indexOf(symbol) + 1
  const auto& s = elementSymbols();
  for (size_t i = 0; i < s.size(); ++i) if (s[i] == symbol) return (int)i + 1;
  return 0;
}

inline void rejectDeclaredCcdMetalBonds(const std::string& text) {
  const auto metalBonds = loopOf(text, "_chem_comp_bond");
  for (const auto& row : metalBonds.rows) {
    auto flag = [&](const std::string& name) {
      for (size_t i = 0; i < metalBonds.columns.size(); ++i)
        if (metalBonds.columns[i] == name) return upper(row.at(i));
      return std::string();
    };
    rejectDeclaredCcdMetalBond(flag("pdbx_metal_coordination_flag"), flag("pdbx_metal_pi_flag"),
                              cifValue(text, "_chem_comp.id"));
  }
}

enum class CcdCoordinates { CentredRounded, RawIdeal };
inline Component parseCcdComponent(const std::string& text, bool annotated = false,
                                   CcdCoordinates coordinates = CcdCoordinates::CentredRounded) {
  if (annotated) rejectDeclaredCcdMetalBonds(text);
  Component c;
  c.code = cifValue(text, "_chem_comp.id");
  if (c.code.empty() || c.code == "?" || c.code == ".") throw std::runtime_error("this mmCIF has no _chem_comp.id");
  CifLoop atomLoop = loopOf(text, "_chem_comp_atom");
  auto col = [&](const std::string& name) {
    for (size_t i = 0; i < atomLoop.columns.size(); ++i) if (atomLoop.columns[i] == name) return (int)i;
    return -1;
  };
  auto at = [&](const std::vector<std::string>& row, const std::string& name, bool& present) -> std::string {
    int i = col(name);
    present = i >= 0;
    return i < 0 ? std::string() : row[i];
  };
  auto atOr = [&](const std::vector<std::string>& row, const std::string& name, const std::string& fallback) {
    bool p; std::string v = at(row, name, p); return p ? v : fallback;
  };
  // parseFloat of a column, NaN where the column is absent (Number.parseFloat(undefined))
  auto num = [&](const std::vector<std::string>& row, const std::string& name) {
    bool p; std::string v = at(row, name, p); return p ? jsParseFloat(v) : NAN;
  };
  auto isHydrogen = [&](const std::vector<std::string>& row) {
    std::string s = upper(atOr(row, "type_symbol", ""));
    return s == "H" || s == "D";
  };
  std::vector<const std::vector<std::string>*> heavy;
  for (auto& row : atomLoop.rows) if (!isHydrogen(row)) heavy.push_back(&row);
  if (heavy.empty()) throw std::runtime_error(c.code + " has no heavy atoms");
  bool monatomic = heavy.size() == 1;
  bool ideal = true;
  for (auto* row : heavy)
    for (const char* axis : {"x", "y", "z"})
      if (!std::isfinite(num(*row, std::string("pdbx_model_Cartn_") + axis + "_ideal"))) ideal = false;
  double centre[3] = {0, 0, 0};
  if (!monatomic) {   // (the ideal coordinates too: some lie far from the origin, rifaximin's by 147 A)
    const char* axes[3] = {"x", "y", "z"};
    for (int a = 0; a < 3; ++a) {
      double sum = 0;
      for (auto* row : heavy) sum += num(*row, ideal ? std::string("pdbx_model_Cartn_") + axes[a] + "_ideal" : std::string("model_Cartn_") + axes[a]);
      centre[a] = sum / (double)heavy.size();
    }
  }
  auto coordinate = [&](const std::vector<std::string>& row, int axis) {
    const char* axes[3] = {"x", "y", "z"};
    std::string column = ideal ? std::string("pdbx_model_Cartn_") + axes[axis] + "_ideal" : std::string("model_Cartn_") + axes[axis];
    double parsed = num(row, column);
    if (monatomic) return 0.0;
    if (ideal && coordinates == CcdCoordinates::RawIdeal) return parsed;
    if (std::isfinite(parsed)) return jsRound((parsed - centre[axis]) * 1000) / 1000;
    throw std::runtime_error(c.code + " has no usable " + axes[axis] + " coordinate");
  };
  std::map<std::string, int> byName;
  for (auto& row : atomLoop.rows) {
    if (isHydrogen(row)) continue;
    CompAtom a;
    a.name = atOr(row, "atom_id", "");
    byName[a.name] = (int)c.atoms.size();
    a.element = elementNumber(upper(atOr(row, "type_symbol", "")));
    if (annotated && !a.element && upper(atOr(row, "type_symbol", "")) != "X") throw std::runtime_error(c.code + ": no atomic number for element " + atOr(row, "type_symbol", ""));
    double q = jsParseFloat(atOr(row, "charge", "0"));
    a.charge = (std::isnan(q) || q == 0) ? 0 : q;
    a.leaving = upper(atOr(row, "pdbx_leaving_atom_flag", "N")) == "Y";
    { std::string st = upper(atOr(row, "pdbx_stereo_config", "N")); a.stereo = st == "R" || st == "S"; }
    a.x = coordinate(row, 0); a.y = coordinate(row, 1); a.z = coordinate(row, 2);
    c.atoms.push_back(a);
  }
  if (c.atoms.empty()) throw std::runtime_error(c.code + " has no heavy atoms");
  CifLoop bondLoop = loopOf(text, "_chem_comp_bond");
  auto bcol = [&](const std::string& name) {
    for (size_t i = 0; i < bondLoop.columns.size(); ++i) if (bondLoop.columns[i] == name) return (int)i;
    return -1;
  };
  for (auto& row : bondLoop.rows) {
    int i1 = bcol("atom_id_1"), i2 = bcol("atom_id_2");
    if (i1 < 0 || i2 < 0) continue;
    auto f = byName.find(row[i1]), t = byName.find(row[i2]);
    if (f == byName.end() || t == byName.end()) continue;
    int ia = bcol("pdbx_aromatic_flag"), io = bcol("value_order");
    bool aromatic = upper(ia < 0 ? "N" : row[ia]) == "Y";
    std::string order = io < 0 ? "SING" : upper(row[io]);
    int o = order == "SING" ? 1 : order == "DOUB" ? 2 : order == "TRIP" ? 3 : order == "QUAD" ? 4 : 1;   // AROM and the rest: 1
    c.bonds.push_back({f->second, t->second, aromatic ? 4 : o});
  }
  std::string named = cifValue(text, "_chem_comp.mon_nstd_parent_comp_id");
  if (!named.empty() && named != "?" && named != ".") c.parent = upper(named.substr(0, named.find(',')));
  const std::string type = cifValue(text, "_chem_comp.type");
  if (!type.empty() && type != "?" && type != ".") c.type = upper(type);
  c.graph.fromCcd = true;
  {   // (each atom's coordinates as Python's float() reads them: colabfold-jax _cif_centres, ccd-component.js conformerOf)
    auto pythonFloat = [](std::string t, double& out) {
      const size_t b = t.find_first_not_of(" \t"), e = t.find_last_not_of(" \t");
      if (b == std::string::npos) return false;
      t = t.substr(b, e - b + 1);
      static const std::regex number(R"(^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$)");
      if (!std::regex_match(t, number)) return false;
      out = std::strtod(t.c_str(), nullptr);
      return std::isfinite(out);
    };
    for (const char* pattern : {"pdbx_model_Cartn_%_ideal", "model_Cartn_%"}) {
      std::vector<std::array<double, 3>> xyz;
      bool ok = true;
      for (auto& row : atomLoop.rows) {
        std::array<double, 3> p{};
        for (int a = 0; a < 3 && ok; ++a) {
          std::string column(pattern);
          column.replace(column.find('%'), 1, std::string(1, "xyz"[a]));
          bool present; const std::string v = at(row, column, present);
          ok = present && pythonFloat(v, p[a]);
        }
        if (!ok) break;
        xyz.push_back(p);
      }
      if (ok) { c.graph.conformer = xyz; c.graph.hasConformer = true; break; }
    }
  }
  for (auto& row : atomLoop.rows) {
    c.graph.names.push_back(atOr(row, "atom_id", "")); c.graph.elements.push_back(atOr(row, "type_symbol", ""));
    c.graph.leaving.push_back(upper(atOr(row, "pdbx_leaving_atom_flag", "N")) == "Y");
    // (atomworks' parse_ccd_cif, unknown_charge_policy "zero": Python's int(float(c)), and 0 where that fails)
    const std::string q = atOr(row, "charge", "0");
    char* end = nullptr;
    const bool numeric = !q.empty() && q.find_first_not_of("+-0123456789.eE") == std::string::npos;
    const double v = numeric ? std::strtod(q.c_str(), &end) : NAN;
    const bool okCharge = end != nullptr && *end == '\0' && std::isfinite(v) &&
                          v >= -99.0 && v <= 99.0;
    c.graph.charges.push_back(okCharge ? (int)std::trunc(v) : 0);
  }
  for (auto& row : bondLoop.rows) {
    int i1 = bcol("atom_id_1"), i2 = bcol("atom_id_2"), io = bcol("value_order");
    c.graph.bonds.push_back({i1 < 0 ? std::string() : row[i1], i2 < 0 ? std::string() : row[i2],
                             upper(io < 0 ? std::string("SING") : row[io])});
    const int ia = bcol("pdbx_aromatic_flag");
    c.graph.aromatic.push_back(upper(ia < 0 ? std::string("N") : row[ia]) == "Y");
  }
  std::string letter = cifValue(text, "_chem_comp.one_letter_code");
  if (!letter.empty() && letter != "?" && letter != ".") c.oneLetter = upper(letter);
  // a glycan by its dictionary type, /\bsaccharide\b/ on the lowercased value (quoted, usually)
  if (!type.empty() && type != "?" && type != ".") {
    std::string v = type;
    for (auto& ch : v) ch = (char)std::tolower((unsigned char)ch);
    auto word = [](char ch) { return std::isalnum((unsigned char)ch) || ch == '_'; };
    for (size_t s = v.find("saccharide"); s != std::string::npos; s = v.find("saccharide", s + 1))
      if ((s == 0 || !word(v[s - 1])) && (s + 10 >= v.size() || !word(v[s + 10]))) { c.glycan = true; break; }
  }
  return c;
}

// several bonded components as ONE ligand chain (a glycan), one residue each
inline Component ligandChain(const std::vector<Component>& components) {
  if (components.size() == 1) return components[0];
  Component out;
  for (auto& comp : components) {
    int from = (int)out.atoms.size();
    out.residues.push_back({comp.code, from, (int)comp.atoms.size(), comp.glycan, comp.graph, comp.type, comp.oneLetter, comp.fromUser});
    out.atoms.insert(out.atoms.end(), comp.atoms.begin(), comp.atoms.end());
    for (auto& b : comp.bonds) out.bonds.push_back({b.from + from, b.to + from, b.order});
    out.code += (out.code.empty() ? "" : "-") + comp.code;
    out.fromUser |= comp.fromUser;
  }
  return out;
}

// a modified residue's parent as its chain's letter, or 0
inline char parentLetter(const std::string& parent, const std::string& kind) {
  if (parent.empty()) return 0;
  if (kind == "protein") {
    static const std::map<std::string, char> amino = {{"ALA", 'A'}, {"ARG", 'R'}, {"ASN", 'N'}, {"ASP", 'D'},
      {"CYS", 'C'}, {"GLN", 'Q'}, {"GLU", 'E'}, {"GLY", 'G'}, {"HIS", 'H'}, {"ILE", 'I'}, {"LEU", 'L'}, {"LYS", 'K'},
      {"MET", 'M'}, {"PHE", 'F'}, {"PRO", 'P'}, {"SER", 'S'}, {"THR", 'T'}, {"TRP", 'W'}, {"TYR", 'Y'}, {"VAL", 'V'}};
    auto it = amino.find(parent);
    return it == amino.end() ? 0 : it->second;
  }
  if (kind == "dna") {
    static const std::map<std::string, char> deoxy = {{"DA", 'A'}, {"DC", 'C'}, {"DG", 'G'}, {"DT", 'T'}};
    auto it = deoxy.find(parent);
    return it == deoxy.end() ? 0 : it->second;
  }
  return parent == "A" || parent == "C" || parent == "G" || parent == "U" ? parent[0] : 0;
}

// a component as a residue of a chain: its leaving atoms gone but the terminal one at the chain's end
inline Component polymerResidue(const Component& comp, bool isTerminal, const std::string& terminalAtom) {
  Component out;
  out.code = comp.code;
  out.parent = comp.parent;
  out.type = comp.type;
  out.oneLetter = comp.oneLetter;
  out.graph = comp.graph; out.standard = comp.standard;
  std::vector<int> renumbered(comp.atoms.size(), -1);
  int next = 0;
  for (size_t i = 0; i < comp.atoms.size(); ++i) {
    bool keep = !comp.atoms[i].leaving || (isTerminal && comp.atoms[i].name == terminalAtom);
    if (!keep) continue;
    renumbered[i] = next++;
    CompAtom a = comp.atoms[i];
    a.componentSlot = (int)i;
    out.atoms.push_back(a);
  }
  for (auto& b : comp.bonds)
    if (renumbered[b.from] >= 0 && renumbered[b.to] >= 0) out.bonds.push_back({renumbered[b.from], renumbered[b.to], b.order});
  return out;
}

// ccdUrl's check, then the dictionary entry: the cache, else the RCSB
inline std::string ccdCode(const std::string& code) {
  std::string u = upper(trimWs(code));
  bool ok = !u.empty() && u.size() <= 5;
  for (char ch : u) if (!std::isalnum((unsigned char)ch)) ok = false;
  if (!ok) throw std::runtime_error(code + " is not a CCD code: expected 1-5 letters or digits");
  return u;
}
inline std::string readFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}
// an alignment's text, its line ends '\n' (a file saved on Windows: its markers, ">101" among them, were not recognised)
inline std::string readAlignment(const std::string& path) {
  std::string s = readFile(path);
  for (size_t at = s.find("\r\n"), to = at, from = at; at != std::string::npos;) {      // (in one pass: an alignment can be gigabytes)
    from = at + 1; at = s.find("\r\n", from);
    const size_t end = at == std::string::npos ? s.size() : at;
    std::copy(s.begin() + from, s.begin() + end, s.begin() + to); to += end - from;
    if (at == std::string::npos) s.resize(to);
  }
  return s;
}
inline std::string ccdQuote(const std::string& s) {     // a path for /bin/sh, whatever it holds
  std::string out = "'";
  for (char c : s) { if (c == '\'') out += "'\\''"; else out += c; }
  return out + "'";
}
// where fetched components are cached: a command's --ccd-dir=<dir> (set once, at startup, before any featurisation),
// else ~/.cache/localfold/ccd
inline std::string& ccdCacheDir() { static std::string dir; return dir; }
inline void setCcdCacheDir(const std::string& dir) {
  if (dir.empty()) throw std::runtime_error("--ccd-dir= names no directory");
  ccdCacheDir() = dir;
}
inline std::string ccdText(const std::string& code, bool fetch = true) {
  std::string u = ccdCode(code);
  std::string dir = !ccdCacheDir().empty() ? ccdCacheDir()
                    : std::string(std::getenv("HOME") ? std::getenv("HOME") : "/tmp") + "/.cache/localfold/ccd";
  std::string path = dir + "/" + u + ".cif";
  struct stat st;
  if (stat(path.c_str(), &st) == 0 && st.st_size > 0) return readFile(path);
  if (!fetch) return {}; // Optional metadata recovery must not fetch custom component names.
  std::string mk = "mkdir -p -- " + ccdQuote(dir);
  if (std::system(mk.c_str()) != 0) throw std::runtime_error("cannot create " + dir);
  std::string part = path + ".part" + std::to_string(::getpid());
  std::string cmd = "curl -sS -L --proto =https,http --proto-redir =https,http -o " + ccdQuote(part) +
                    " -w '%{http_code}' -- https://files.rcsb.org/ligands/download/" + u + ".cif";
  FILE* p = popen(cmd.c_str(), "r");
  if (!p) throw std::runtime_error("could not fetch " + u + ": curl did not start");
  char status[16] = {0};
  size_t got = fread(status, 1, sizeof status - 1, p);
  int rc = pclose(p);
  std::string code3(status, got);
  if (rc != 0 || code3 != "200") {
    std::remove(part.c_str());
    throw std::runtime_error("could not fetch " + u + ": " + (code3.empty() ? "no answer" : code3));
  }
  std::rename(part.c_str(), path.c_str());
  return readFile(path);
}

// A local CCD - wwPDB's components.cif, plain (mapped) or gzipped (decompressed once) - indexed by its data_ lines on
// first use and kept for the process (a resident server reads it once). A code it lacks is refused: a run that names
// a dictionary folds from that dictionary, never from the network behind it, and its blocks never enter the cache
// above, so a custom dictionary cannot leak into a later run without it.
struct CcdFile {
  const char* data = nullptr; size_t size = 0;
  std::string inflated;                              // (a .gz's text)
  std::map<std::string, std::pair<size_t, size_t>> at;   // code -> [start, end) of its block
};
inline const CcdFile& ccdFile(const std::string& path) {
  static std::mutex mu;
  static std::map<std::string, CcdFile> open;
  std::lock_guard<std::mutex> lock(mu);
  char resolved[PATH_MAX];
  const std::string key = ::realpath(path.c_str(), resolved) ? std::string(resolved) : path;
  auto it = open.find(key);
  if (it != open.end()) return it->second;
  CcdFile f;
  bool mapped = false;
  // A FIFO without a writer must not block every reader behind the index lock.
  int fd = ::open(key.c_str(), O_RDONLY | O_NONBLOCK);
  struct stat st;
  char magic[2] = {};
  if (fd < 0 || fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) ||
      (st.st_size >= 2 && ::read(fd, magic, 2) != 2)) {
    if (fd >= 0) ::close(fd);
    throw std::runtime_error("cannot read the CCD " + path);
  }
  // A symlink can hide the gzip suffix. Keep rejecting malformed .gz files.
  if (std::memcmp(magic, "\x1f\x8b", 2) == 0 || (key.size() > 3 && key.compare(key.size() - 3, 3, ".gz") == 0)) {
    ::close(fd);
    FILE* p = popen(("gzip -dc < " + ccdQuote(key)).c_str(), "r");
    if (!p) throw std::runtime_error("cannot read " + path);
    char buf[1 << 16]; size_t n;
    while ((n = fread(buf, 1, sizeof buf, p)) > 0) f.inflated.append(buf, n);
    if (pclose(p) != 0) throw std::runtime_error(path + " did not decompress");
    f.data = f.inflated.data(); f.size = f.inflated.size();
  } else {
    f.size = (size_t)st.st_size;
    void* m = f.size ? mmap(nullptr, f.size, PROT_READ, MAP_PRIVATE, fd, 0) : nullptr;
    ::close(fd);
    if (m == MAP_FAILED) throw std::runtime_error("cannot map the CCD " + path);
    f.data = (const char*)m;
    mapped = f.size != 0;
  }
  std::string last; size_t lastAt = 0;
  bool inText = false;
  for (size_t i = 0; i + 5 <= f.size;) {
    const bool start = i == 0 || f.data[i - 1] == '\n';
    if (start && f.data[i] == ';') inText = !inText;
    if (start && !inText &&
        (f.data[i] == 'd' || f.data[i] == 'D') &&
        (f.data[i + 1] == 'a' || f.data[i + 1] == 'A') &&
        (f.data[i + 2] == 't' || f.data[i + 2] == 'T') &&
        (f.data[i + 3] == 'a' || f.data[i + 3] == 'A') &&
        f.data[i + 4] == '_') {
      size_t e = i + 5;
      while (e < f.size && f.data[e] != ' ' && (unsigned)((unsigned char)f.data[e] - '\t') > 4) ++e;
      if (!last.empty()) f.at[last] = {lastAt, i};
      last = std::string(f.data + i + 5, e - i - 5);
      for (char& ch : last) if (ch >= 'a' && ch <= 'z') ch = (char)(ch - 'a' + 'A');
      lastAt = i;
      i = e;
    } else {
      const void* nl = std::memchr(f.data + i, '\n', f.size - i);
      if (!nl) break;
      i = (const char*)nl - f.data + 1;
    }
  }
  if (!last.empty()) f.at[last] = {lastAt, f.size};
  if (f.at.empty()) {
    if (mapped && f.data) munmap((void*)f.data, f.size);
    throw std::runtime_error(path + " holds no data_ blocks: not a CCD (wwPDB's components.cif)");
  }
  auto& entry = open.emplace(key, std::move(f)).first->second;
  if (!entry.inflated.empty()) entry.data = entry.inflated.data();
  return entry;
}
inline std::string ccdFileText(const std::string& path, const std::string& code) {
  std::string u = ccdCode(code);
  const CcdFile& f = ccdFile(path);
  auto it = f.at.find(u);
  if (it == f.at.end()) throw std::runtime_error(u + " is not in the CCD " + path);
  return std::string(f.data + it->second.first, it->second.second - it->second.first);
}

}  // namespace lf
