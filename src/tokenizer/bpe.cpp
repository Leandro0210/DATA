#include "data/bpe.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <fstream>
#include <iterator>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>
namespace data::bpe {
namespace {
using Clock = std::chrono::steady_clock;
double elapsed(Clock::time_point a) {
  return std::chrono::duration<double>(Clock::now() - a).count();
}
void require(bool ok, const char *msg) {
  if (!ok)
    throw std::runtime_error(msg);
}
std::string read_bytes(const std::string &p) {
  std::ifstream f(p, std::ios::binary);
  require(bool(f), "cannot open input file");
  std::string s((std::istreambuf_iterator<char>(f)), {});
  require(!f.bad(), "read error");
  return s;
}
std::vector<std::string> fields(std::string line) {
  if (!line.empty() && line.back() == '\r')
    line.pop_back();
  std::vector<std::string> out;
  std::istringstream s(line);
  std::string v;
  while (std::getline(s, v, '\t'))
    out.push_back(v);
  return out;
}
std::uint64_t number(const std::string &s) {
  std::uint64_t n = 0;
  auto r = std::from_chars(s.data(), s.data() + s.size(), n);
  require(!s.empty() && r.ec == std::errc{} && r.ptr == s.data() + s.size(),
          "invalid integer in TSV");
  return n;
}
} // namespace
Sequence bytes_to_tokens(const std::string &bytes) {
  Sequence out;
  out.reserve(bytes.size());
  for (unsigned char c : bytes)
    out.push_back(c);
  return out;
}
Corpus load_documents(const std::string &text_path,
                      const std::string &offsets_path) {
  auto text = read_bytes(text_path);
  std::ifstream f(offsets_path, std::ios::binary);
  require(bool(f), "cannot open offsets");
  std::string line;
  require(bool(std::getline(f, line)) &&
              fields(line) == std::vector<std::string>{"page_id", "revision_id",
                                                       "start_byte",
                                                       "length_bytes",
                                                       "sha256"},
          "invalid offsets header");
  Corpus docs;
  std::set<std::uint64_t> pages, revs;
  std::size_t end = 0;
  while (std::getline(f, line)) {
    auto v = fields(line);
    require(v.size() == 5, "invalid offsets row");
    auto p = number(v[0]), r = number(v[1]), start = number(v[2]),
         len = number(v[3]);
    require(p > 0 && r > 0 && pages.insert(p).second && revs.insert(r).second,
            "duplicate/invalid document ID");
    require(v[4].size() == 64 &&
                v[4].find_first_not_of("0123456789abcdef") == std::string::npos,
            "invalid SHA256 field");
    require(start <= text.size() && len > 0 && len <= text.size() - start,
            "range outside text");
    if (docs.empty())
      require(start == 0, "first document must start at zero");
    else
      require(start >= end && start - end == 2 &&
                  text.compare(end, 2, "\n\n") == 0,
              "invalid document separator");
    docs.push_back(bytes_to_tokens(text.substr(static_cast<std::size_t>(start),
                                               static_cast<std::size_t>(len))));
    end = static_cast<std::size_t>(start + len);
  }
  require(!f.bad() && !docs.empty() && end == text.size(),
          "incomplete document coverage");
  return docs;
}
std::uint64_t count_tokens(const Corpus &docs) {
  std::uint64_t n = 0;
  for (auto &d : docs)
    n += d.size();
  return n;
}
void histogram(const Corpus &docs, unsigned vocab,
               std::vector<std::uint64_t> &counts) {
  require(vocab >= base_vocab && vocab <= max_vocab, "invalid vocabulary");
  counts.assign(max_vocab * max_vocab, 0);
  for (const auto &d : docs) {
    for (auto t : d)
      require(t < vocab, "token outside vocabulary");
    for (std::size_t j = 1; j < d.size(); ++j)
      ++counts[static_cast<std::size_t>(d[j - 1]) * max_vocab + d[j]];
  }
}
Merge select_pair(const std::vector<std::uint64_t> &counts, unsigned vocab) {
  require(vocab >= base_vocab && vocab < max_vocab &&
              counts.size() == max_vocab * max_vocab,
          "invalid histogram");
  Merge best{0, 0, static_cast<Token>(vocab), 0};
  for (unsigned a = 0; a < vocab; ++a)
    for (unsigned b = 0; b < vocab; ++b) {
      auto n = counts[a * max_vocab + b];
      if (n > best.count)
        best = {static_cast<Token>(a), static_cast<Token>(b),
                static_cast<Token>(vocab), n};
    }
  return best;
}
void merge_in_place(Sequence &d, const Merge &m) {
  std::size_t w = 0;
  for (std::size_t r = 0; r < d.size();) {
    if (r + 1 < d.size() && d[r] == m.left && d[r + 1] == m.right) {
      d[w++] = m.id;
      r += 2;
    } else
      d[w++] = d[r++];
  }
  d.resize(w);
}
TrainingResult train(Corpus docs, unsigned target) {
  require(target >= base_vocab && target <= max_vocab,
          "target must be 256..1024");
  TrainingResult result;
  result.input_tokens = count_tokens(docs);
  require(result.input_tokens > 0, "empty training corpus");
  for (auto &d : docs)
    for (auto t : d)
      require(t < base_vocab, "training must start from bytes");
  std::vector<std::uint64_t> counts;
  for (unsigned v = base_vocab; v < target; ++v) { // aqi
    auto start = Clock::now();
    histogram(docs, v, counts);
    result.histogram_seconds += elapsed(start);
    start = Clock::now();
    auto m = select_pair(counts, v);
    result.argmax_seconds += elapsed(start);
    require(m.count > 0, "corpus exhausted before requested vocabulary");
    start = Clock::now();
    for (auto &d : docs)
      merge_in_place(d, m);
    result.compact_seconds += elapsed(start);
    result.merges.push_back(m);
  }
  result.output_tokens = count_tokens(docs);
  return result;
}
void validate_merges(const std::vector<Merge> &merges) {
  require(merges.size() <= max_vocab - base_vocab, "too many merges");
  std::set<std::pair<Token, Token>> seen;
  for (std::size_t i = 0; i < merges.size(); ++i) {
    auto m = merges[i];
    require(m.id == base_vocab + i && m.left < m.id && m.right < m.id &&
                m.count > 0,
            "invalid merge");
    require(seen.emplace(m.left, m.right).second, "duplicate merge pair");
  }
}
void save_merges(const std::string &p, const std::vector<Merge> &merges) {
  validate_merges(merges);
  std::ofstream f(p, std::ios::binary | std::ios::trunc);
  require(bool(f), "cannot write model");
  f << "id\tleft\tright\tcount\n";
  for (auto m : merges)
    f << m.id << '\t' << m.left << '\t' << m.right << '\t' << m.count << '\n';
  f.close();
  require(bool(f), "model write failed");
}
std::vector<Merge> load_merges(const std::string &p) {
  std::ifstream f(p, std::ios::binary);
  std::string line;
  require(bool(std::getline(f, line)) &&
              fields(line) ==
                  std::vector<std::string>{"id", "left", "right", "count"},
          "invalid model header");
  std::vector<Merge> out;
  while (std::getline(f, line)) {
    auto v = fields(line);
    require(v.size() == 4, "invalid model row");
    auto id = number(v[0]), a = number(v[1]), b = number(v[2]),
         n = number(v[3]);
    require(id < max_vocab && a < max_vocab && b < max_vocab,
            "model ID out of range");
    out.push_back({static_cast<Token>(a), static_cast<Token>(b),
                   static_cast<Token>(id), n});
  }
  require(!f.bad(), "model read error");
  validate_merges(out);
  return out;
}
Sequence encode(const std::string &bytes, const std::vector<Merge> &merges) {
  validate_merges(merges);
  auto out = bytes_to_tokens(bytes);
  for (auto m : merges)
    merge_in_place(out, m);
  return out;
}
std::string decode(const Sequence &tokens, const std::vector<Merge> &merges) {
  validate_merges(merges);
  std::string out;
  Sequence stack;
  for (auto t : tokens) {
    require(t < base_vocab + merges.size(), "decode token outside vocabulary");
    stack.push_back(t);
    while (!stack.empty()) {
      auto v = stack.back();
      stack.pop_back();
      if (v < base_vocab) {
        unsigned char c = static_cast<unsigned char>(v);
        out.append(reinterpret_cast<const char *>(&c), 1);
      } else {
        auto m = merges[v - base_vocab];
        stack.push_back(m.right);
        stack.push_back(m.left);
      }
    }
  }
  return out;
}
} // namespace data::bpe
