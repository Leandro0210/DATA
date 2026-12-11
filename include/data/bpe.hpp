#pragma once
#include <cstdint>
#include <string>
#include <vector>
namespace data::bpe {
using Token = std::uint16_t;
using Sequence = std::vector<Token>;
using Corpus = std::vector<Sequence>;
constexpr unsigned base_vocab = 256, max_vocab = 1024;
struct Merge { Token left, right, id; std::uint64_t count; };
struct TrainingResult {
    std::vector<Merge> merges;
    std::uint64_t input_tokens = 0, output_tokens = 0;
    double histogram_seconds = 0, argmax_seconds = 0, compact_seconds = 0;
};
Sequence bytes_to_tokens(const std::string& bytes);
Corpus load_documents(const std::string& text_path, const std::string& offsets_path);
std::uint64_t count_tokens(const Corpus& docs);
// Fixed stride max_vocab, row-major index (left * max_vocab + right).
void histogram(const Corpus& docs, unsigned vocab, std::vector<std::uint64_t>& counts);
Merge select_pair(const std::vector<std::uint64_t>& counts, unsigned vocab);
void merge_in_place(Sequence& tokens, const Merge& merge);
TrainingResult train(Corpus docs, unsigned vocab_target);
void validate_merges(const std::vector<Merge>& merges);
void save_merges(const std::string& path, const std::vector<Merge>& merges);
std::vector<Merge> load_merges(const std::string& path);
Sequence encode(const std::string& bytes, const std::vector<Merge>& merges);
std::string decode(const Sequence& tokens, const std::vector<Merge>& merges);
}
