#pragma once
#include "data/bpe.hpp"
namespace data::bpe {
// Persistent workers; histogram reduction is included in histogram_seconds.
// Pool construction/destruction is included in the CLI training_seconds.
TrainingResult train_mt(Corpus docs, unsigned target, unsigned workers);
}
