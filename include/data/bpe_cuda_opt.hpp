#pragma once
#include "data/bpe.hpp"
namespace data::bpe {
TrainingResult train_cuda_optimized(const Corpus& docs, unsigned target);
}
