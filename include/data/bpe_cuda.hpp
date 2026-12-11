#pragma once
#include "data/bpe.hpp"
namespace data::bpe {
// Global-atomic histogram, packed deterministic reduction, hierarchical scan.
TrainingResult train_cuda_naive(const Corpus& docs, unsigned target);
}
