// A BioEmu2 `--potentials` file, natively: shared/bioemu2/potentials-yaml.js's parseSimpleYaml (the YAML subset the
// vendor's preset files use, anything else refused by name) into an lf::Json tree, then potentials.js's
// potentialSpecs. Both transcribed; the refusals say the same things.
#pragma once
#include <regex>
#include <string>
#include <vector>

#include "../../featurise/json.h"
#include "steer.h"

namespace be2steer {

inline std::string yamlTrim(const std::string& s) {
  size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
  return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}
inline lf::Json yamlNumber(double v) { lf::Json j; j.kind = lf::Json::Number; j.n = v; return j; }
inline lf::Json yamlString(const std::string& v) { lf::Json j; j.kind = lf::Json::String; j.s = v; return j; }

inline constexpr int MAX_YAML_DEPTH = 256;

inline std::vector<std::string> yamlSplitFlow(const std::string& inner, const std::string& where) {
  std::vector<std::string> parts;
  size_t start = 0;
  int depth = 0;
  char quote = 0;
  for (size_t i = 0; i < inner.size(); ++i) {
    const char c = inner[i];
    if (quote) {
      if (quote == '"' && c == '\\') { ++i; continue; }
      if (c == quote) {
        if (quote == '\'' && i + 1 < inner.size() && inner[i + 1] == '\'') { ++i; continue; }
        quote = 0;
      }
      continue;
    }
    if (c == '"' || c == '\'') { quote = c; continue; }
    if (c == '[' || c == '{') ++depth;
    else if (c == ']' || c == '}') {
      --depth;
      if (depth < 0) throw std::runtime_error(where + ": unmatched \"" + std::string(1, c) + "\" in flow collection");
    } else if (c == ',' && depth == 0) {
      parts.push_back(inner.substr(start, i - start));
      start = i + 1;
    }
  }
  if (quote) throw std::runtime_error(where + ": an unclosed quoted string");
  if (depth != 0) throw std::runtime_error(where + ": an unclosed flow collection");
  parts.push_back(inner.substr(start));
  return parts;
}

inline size_t yamlFindFlowColon(const std::string& part) {
  int depth = 0;
  char quote = 0;
  for (size_t i = 0; i < part.size(); ++i) {
    const char c = part[i];
    if (quote) {
      if (quote == '"' && c == '\\') { ++i; continue; }
      if (c == quote) {
        if (quote == '\'' && i + 1 < part.size() && part[i + 1] == '\'') { ++i; continue; }
        quote = 0;
      }
      continue;
    }
    if (c == '"' || c == '\'') { quote = c; continue; }
    if (c == '[' || c == '{') ++depth;
    else if (c == ']' || c == '}') --depth;
    else if (c == ':' && depth == 0) return i;
  }
  return std::string::npos;
}

inline bool yamlUnquoteScalar(const std::string& t, std::string& out) {
  if (t.size() >= 2 && t.front() == '"' && t.back() == '"') {
    out.clear();
    out.reserve(t.size() - 2);
    for (size_t i = 1; i + 1 < t.size(); ++i) {
      if (t[i] == '\\' && i + 2 < t.size() && (t[i + 1] == '"' || t[i + 1] == '\\')) {
        out.push_back(t[i + 1]);
        ++i;
      } else {
        out.push_back(t[i]);
      }
    }
    return true;
  }
  if (t.size() >= 2 && t.front() == '\'' && t.back() == '\'') {
    out.clear();
    out.reserve(t.size() - 2);
    for (size_t i = 1; i + 1 < t.size(); ++i) {
      if (t[i] == '\'' && i + 2 < t.size() && t[i + 1] == '\'') {
        out.push_back('\'');
        ++i;
      } else {
        out.push_back(t[i]);
      }
    }
    return true;
  }
  return false;
}

inline lf::Json yamlScalar(const std::string& text, const std::string& where, int depth = 0) {
  if (depth >= MAX_YAML_DEPTH) throw std::runtime_error(where + ": YAML nesting depth limit exceeded");
  const std::string t = yamlTrim(text);
  lf::Json j;
  if (t == "" || t == "~" || t == "null" || t == "Null" || t == "NULL") return j;
  if (t == "true" || t == "True" || t == "TRUE") { j.kind = lf::Json::Bool; j.b = true; return j; }
  if (t == "false" || t == "False" || t == "FALSE") { j.kind = lf::Json::Bool; j.b = false; return j; }
  static const std::regex number(R"(^[-+]?(\d+\.?\d*|\.\d+)([eE][-+]?\d+)?$)"), inf(R"(^[-+]?\.(inf|Inf|INF)$)");
  if (std::regex_match(t, number)) {
    const double v = std::strtod(t.c_str(), nullptr);
    if (!std::isfinite(v)) throw std::runtime_error(where + ": \"" + t + "\" overflows float64");
    return yamlNumber(v);
  }
  if (std::regex_match(t, inf)) return yamlNumber(t[0] == '-' ? -INF : INF);
  std::string unquoted;
  if (yamlUnquoteScalar(t, unquoted)) return yamlString(unquoted);
  if (t[0] == '[') {
    if (t.back() != ']') throw std::runtime_error(where + ": an unclosed flow list");
    const std::string inner = yamlTrim(t.substr(1, t.size() - 2));
    j.kind = lf::Json::Array;
    if (inner.empty()) return j;
    for (const std::string& part : yamlSplitFlow(inner, where))
      j.a.push_back(yamlScalar(part, where, depth + 1));
    return j;
  }
  if (t[0] == '{') {
    if (t.back() != '}') throw std::runtime_error(where + ": an unclosed flow mapping");
    const std::string inner = yamlTrim(t.substr(1, t.size() - 2));
    j.kind = lf::Json::Object;
    if (inner.empty()) return j;
    for (const std::string& part : yamlSplitFlow(inner, where)) {
      const size_t colon = yamlFindFlowColon(part);
      if (colon == std::string::npos) throw std::runtime_error(where + ": \"" + yamlTrim(part) + "\" in a flow mapping is not \"key: value\"");
      const std::string rawKey = yamlTrim(part.substr(0, colon));
      std::string key;
      if (!yamlUnquoteScalar(rawKey, key)) key = rawKey;
      if (j.get(key)) throw std::runtime_error(where + ": " + key + " given twice");
      j.o.push_back({key, yamlScalar(part.substr(colon + 1), where, depth + 1)});
    }
    return j;
  }
  if (std::string("&*!|>").find(t[0]) != std::string::npos)
    throw std::runtime_error(where + ": \"" + t + "\" is a YAML construct a potentials file does not use");
  return yamlString(t);
}

inline std::string yamlUncomment(const std::string& line) {
  char quote = 0;
  for (size_t i = 0; i < line.size(); ++i) {
    const char c = line[i];
    if (quote) {
      if (quote == '"' && c == '\\') { ++i; continue; }
      if (c == quote) {
        if (quote == '\'' && i + 1 < line.size() && line[i + 1] == '\'') { ++i; continue; }
        quote = 0;
      }
      continue;
    }
    if (c == '"' || c == '\'') quote = c;
    else if (c == '#' && (i == 0 || isspace((unsigned char)line[i - 1]))) return line.substr(0, i);
  }
  return line;
}

inline lf::Json parseSimpleYaml(const std::string& text) {
  struct Line { int indent; std::string text; int number; };
  std::vector<Line> lines;
  int number = 0;
  size_t at0 = 0;
  while (at0 <= text.size()) {
    size_t end = text.find('\n', at0);
    std::string raw = text.substr(at0, end == std::string::npos ? std::string::npos : end - at0);
    if (!raw.empty() && raw.back() == '\r') raw.pop_back();
    ++number;
    if (raw.find('\t') != std::string::npos) throw std::runtime_error("line " + std::to_string(number) + ": a tab; YAML indents with spaces");
    std::string line = yamlUncomment(raw);
    while (!line.empty() && isspace((unsigned char)line.back())) line.pop_back();
    const std::string trimmed = yamlTrim(line);
    if (!(trimmed.empty() || trimmed == "---")) {
      int indent = (int)(line.size() - line.substr(line.find_first_not_of(' ')).size());
      lines.push_back({indent, trimmed, number});
    }
    if (end == std::string::npos) break;
    at0 = end + 1;
  }
  size_t at = 0;
  auto where = [](const Line& l) { return "line " + std::to_string(l.number); };
  static const std::regex colonRe(R"(:(\s|$))");
  auto startsDash = [](const std::string& s) { return s.rfind("- ", 0) == 0 || s == "-"; };
  std::function<lf::Json(int)> block, mapping, sequence;
  auto keyValue = [&](const Line& line, const std::string& t) {
    std::smatch m;
    if (!std::regex_search(t, m, colonRe)) throw std::runtime_error(where(line) + ": expected \"key: value\", got \"" + t + "\"");
    const size_t colon = m.position(0);
    const std::string rawKey = yamlTrim(t.substr(0, colon));
    std::string key;
    if (!yamlUnquoteScalar(rawKey, key)) key = rawKey;
    return std::pair<std::string, std::string>{key, yamlTrim(t.substr(colon + 1))};
  };
  int depth = 0;
  struct DepthGuard {
    int& d;
    explicit DepthGuard(int& depthRef) : d(depthRef) {
      if (++d > MAX_YAML_DEPTH) { --d; throw std::runtime_error("YAML nesting depth limit exceeded"); }
    }
    ~DepthGuard() { --d; }
  };
  block = [&](int indent) -> lf::Json {
    DepthGuard guard(depth);
    if (at >= lines.size()) return lf::Json();
    const Line& first = lines[at];
    if (first.indent < indent) return lf::Json();
    if (startsDash(first.text)) return sequence(first.indent);
    return mapping(first.indent);
  };
  mapping = [&](int indent) -> lf::Json {
    DepthGuard guard(depth);
    lf::Json out; out.kind = lf::Json::Object;
    while (at < lines.size() && lines[at].indent == indent && lines[at].text.rfind("- ", 0) != 0) {
      const Line line = lines[at];
      auto [key, rest] = keyValue(line, line.text);
      ++at;
      if (out.get(key)) throw std::runtime_error(where(line) + ": " + key + " given twice");
      // a block below it - or a sequence at the key's own indent (`potentials:` then `- _target_: ...`), as the JavaScript reads it
      if (rest.empty()) out.o.push_back({key, at < lines.size() && lines[at].indent > indent ? block(lines[at].indent)
                                             : at < lines.size() && lines[at].indent == indent && startsDash(lines[at].text) ? sequence(indent)
                                                                                                                     : lf::Json()});
      else out.o.push_back({key, yamlScalar(rest, where(line))});
    }
    if (at < lines.size() && lines[at].indent > indent) throw std::runtime_error(where(lines[at]) + ": unexpected indentation");
    return out;
  };
  sequence = [&](int indent) -> lf::Json {
    DepthGuard guard(depth);
    lf::Json out; out.kind = lf::Json::Array;
    while (at < lines.size() && lines[at].indent == indent && startsDash(lines[at].text)) {
      const Line line = lines[at];
      const std::string rest = line.text == "-" ? "" : yamlTrim(line.text.substr(2));
      if (rest.empty()) {
        ++at;
        out.a.push_back(at < lines.size() && lines[at].indent > indent ? block(lines[at].indent) : lf::Json());
      } else if (std::regex_search(rest, colonRe) && rest[0] != '[' && rest[0] != '{' && rest[0] != '"' && rest[0] != '\'') {
        const std::string after = line.text.substr(2);
        const int childIndent = indent + 2 + (int)(after.size() - after.substr(after.find_first_not_of(' ')).size());
        lines[at] = {childIndent, rest, line.number};
        out.a.push_back(mapping(childIndent));
      } else {
        ++at;
        out.a.push_back(yamlScalar(rest, where(line)));
      }
    }
    return out;
  };
  lf::Json result = block(0);
  if (at < lines.size()) throw std::runtime_error(where(lines[at]) + ": unexpected \"" + lines[at].text + "\"");
  if (result.kind == lf::Json::Null) { result.kind = lf::Json::Object; }
  return result;
}

// potentials.js potentialSpecs over the parsed file
inline std::vector<Spec> potentialSpecs(const lf::Json& raw) {
  const lf::Json* list = raw.get("potentials");
  if (raw.kind != lf::Json::Object || !list) throw std::runtime_error("no potentials: list");
  if (list->kind != lf::Json::Array || list->a.empty()) throw std::runtime_error("the potentials list is empty; use the edm sampler");
  static const std::map<std::string, std::vector<std::string>> required = {
      {"SymmetricChainCOMPotential", {"buffer"}}, {"InterChainVDWOverlapPotential", {"buffer"}},
      {"IntraChainVDWOverlapPotential", {"buffer"}}, {"PoseBustersPotential", {"bond_buffer", "angle_buffer", "clash_buffer"}},
      {"ChiralAtomPotential", {"buffer"}}, {"StereoBondPotential", {"buffer"}}, {"PlanarBondPotential", {"buffer"}},
      {"PolymerLocalClashPotential", {"minimum_distance"}}};
  auto numberOf = [](const lf::Json& v, const std::string& what) {
    if (v.kind == lf::Json::Number && std::isfinite(v.n)) return v.n;
    throw std::runtime_error(what + " must be a finite number");
  };
  std::vector<Spec> out;
  for (auto& entry : list->a) {
    if (entry.kind != lf::Json::Object) throw std::runtime_error("each potential entry must be a mapping");
    const lf::Json* target = entry.get("_target_");
    if (!target || target->kind != lf::Json::String || yamlTrim(target->s).empty())
      throw std::runtime_error("a potential without _target_");
    const std::string kind = target->s.substr(target->s.rfind('.') + 1);
    if (std::find(types().begin(), types().end(), kind) == types().end()) {
      std::string all;
      for (auto& t : types()) all += (all.empty() ? "" : ",") + t;
      throw std::runtime_error(kind + " is not one of BioEmu2's ported potentials " + all);
    }
    Spec s; s.kind = kind;
    const lf::Json* params = entry.get("parameters");
    if (params && params->kind != lf::Json::Null && params->kind != lf::Json::Object)
      throw std::runtime_error(kind + " parameters must be a mapping");
    if (params && params->kind == lf::Json::Object)
      for (auto& kv : params->o) {
        const std::string& k = kv.first;
        const lf::Json& v = kv.second;
        if (v.kind == lf::Json::Object) {
          const lf::Json* sched = v.get("_target_");
          const std::string name = sched && sched->kind == lf::Json::String ? sched->s.substr(sched->s.rfind('.') + 1) : "";
          auto arg = [&](const char* a) {
            const lf::Json* x = v.get(a);
            if (!x) throw std::runtime_error(name + " needs " + a);
            return numberOf(*x, std::string(a));
          };
          auto list = [&](const char* a) {
            const lf::Json* x = v.get(a);
            if (!x || x->kind != lf::Json::Array) throw std::runtime_error(name + " needs a list " + a);
            std::vector<double> o; for (auto& y : x->a) o.push_back(numberOf(y, a)); return o;
          };
          if (name == "ExponentialInterpolation") s.params[k] = Param::exponential(arg("start"), arg("end"), arg("alpha"));
          else if (name == "PiecewiseStepFunction") {
            auto thresholds = list("thresholds"), values = list("values");
            if (values.size() != thresholds.size() + 1)
              throw std::runtime_error("PiecewiseStepFunction needs values.size() == thresholds.size() + 1");
            s.params[k] = Param::piecewise(std::move(thresholds), std::move(values));
          }
          else if (name == "LinearInterpolation") {
            Param p; p.kind = Param::LINEAR; p.startT = arg("start_t"); p.endT = arg("end_t");
            p.startVal = arg("start_val"); p.endVal = arg("end_val"); s.params[k] = p;
          } else throw std::runtime_error("unknown schedule " + name);
        } else {
          s.params[k] = Param::constant(numberOf(v, kind + "." + k));
        }
      }
    auto need = required.find(kind);
    if (need != required.end())
      for (auto& r : need->second) if (!s.has(r)) throw std::runtime_error(kind + " needs parameters[" + r + "]");
    const lf::Json* tol = entry.get("sigma_tolerance");
    if ((kind == "BondLengthPotential" || kind == "BondAnglePotential") && !tol) throw std::runtime_error(kind + " needs sigma_tolerance");
    if (tol) {
      if (tol->kind != lf::Json::Number || std::isnan(tol->n))
        throw std::runtime_error(kind + " sigma_tolerance must be a number");
      s.sigmaTolerance = tol->n;
    }
    for (auto& [k, v] : entry.o)
      if (k != "_target_" && k != "parameters" && k != "sigma_tolerance") throw std::runtime_error(kind + " takes no " + k);
    out.push_back(s);
  }
  return out;
}

}  // namespace be2steer
