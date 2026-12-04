#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

using Tokens = std::vector<llama_token>;

struct Query {
  int position;
  Tokens targets;
};

struct Path {
  Tokens tokens;
  std::vector<Query> queries;
};

static std::vector<Path> read_paths(uint32_t count, int context_size, int vocab_size) {
  std::vector<Path> paths;
  while (paths.size() < count) {
    int length;
    int rows;
    if (!(std::cin >> length >> rows) || length < 1 || length > context_size ||
        rows < 1 || rows > length) {
      throw std::runtime_error("invalid path dimensions");
    }
    Path path;
    path.tokens.resize(length);
    for (auto &token : path.tokens) {
      if (!(std::cin >> token) || token < 0 || token >= vocab_size)
        throw std::runtime_error("invalid path token");
    }
    int previous = -1;
    for (int i = 0; i < rows; ++i) {
      Query query;
      int targets;
      if (!(std::cin >> query.position >> targets) || query.position <= previous ||
          query.position >= length || targets < 0 || targets > vocab_size) {
        throw std::runtime_error("invalid logits request");
      }
      previous = query.position;
      query.targets.resize(targets);
      for (auto &token : query.targets) {
        if (!(std::cin >> token) || token < 0 || token >= vocab_size)
          throw std::runtime_error("invalid target token");
      }
      path.queries.push_back(std::move(query));
    }
    paths.push_back(std::move(path));
  }
  return paths;
}

static void write_log_probabilities(const float *logits, int vocab, const Tokens &targets) {
  if (!logits)
    throw std::runtime_error("missing logits row");
  const float maximum = *std::max_element(logits, logits + vocab);
  double sum = 0;
  for (int i = 0; i < vocab; ++i)
    sum += std::exp(logits[i] - maximum);
  const double denominator = maximum + std::log(sum);
  if (!std::isfinite(denominator))
    throw std::runtime_error("invalid logsumexp");
  std::vector<float> result;
  result.reserve(targets.empty() ? vocab : targets.size());
  if (targets.empty()) {
    for (int i = 0; i < vocab; ++i)
      result.push_back(static_cast<float>(logits[i] - denominator));
  } else {
    for (const int token : targets)
      result.push_back(static_cast<float>(logits[token] - denominator));
  }
  std::cout.write(reinterpret_cast<const char *>(result.data()), result.size() * sizeof(float));
}

int main(int argc, char **argv) {
  if (argc != 4) {
    std::cerr << "usage: rime-distill-logits MODEL PARALLEL CONTEXT_PER_SEQUENCE\n";
    return 2;
  }
  try {
    const int parallel = std::stoi(argv[2]);
    const int per_sequence = std::stoi(argv[3]);
    if (parallel < 1 || parallel > 64 || per_sequence < 8 || per_sequence > 4096)
      throw std::runtime_error("invalid parallelism or context length");
    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = std::numeric_limits<int>::max();
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], model_params), llama_model_free);
    if (!model)
      throw std::runtime_error("model load failed");
    auto context_params = llama_context_default_params();
    context_params.n_ctx = parallel * per_sequence;
    context_params.n_batch = parallel * per_sequence;
    context_params.n_ubatch = std::min(context_params.n_batch, 128u);
    context_params.n_seq_max = parallel;
    context_params.n_threads = 8;
    context_params.n_threads_batch = 8;
    std::unique_ptr<llama_context, decltype(&llama_free)> context(
        llama_init_from_model(model.get(), context_params), llama_free);
    if (!context)
      throw std::runtime_error("context allocation failed");
    const auto *vocabulary = llama_model_get_vocab(model.get());
    const int vocab_size = llama_vocab_n_tokens(vocabulary);
    auto memory = llama_get_memory(context.get());
    auto batch = llama_batch_init(context_params.n_batch, 0, 1);
    std::cout << vocab_size << '\n' << std::flush;
    std::string command;
    uint32_t count;
    while (std::cin >> command >> count) {
      if (command == "tokenize") {
        std::cin.get();
        std::string input(count, '\0');
        if (!std::cin.read(input.data(), count))
          throw std::runtime_error("incomplete tokenize request");
        Tokens tokens(count + 4);
        const int length = llama_tokenize(vocabulary, input.data(), count, tokens.data(),
                                          tokens.size(), false, false);
        if (length < 0)
          throw std::runtime_error("tokenize failed");
        std::cout << length;
        for (int i = 0; i < length; ++i)
          std::cout << ' ' << tokens[i];
        std::cout << '\n' << std::flush;
        continue;
      }
      if (command != "score" || count > static_cast<uint32_t>(parallel))
        throw std::runtime_error("invalid command");
      auto paths = read_paths(count, per_sequence, vocab_size);
      llama_memory_clear(memory, false);
      batch.n_tokens = 0;
      std::vector<std::pair<int, const Tokens *>> output;
      for (size_t seq = 0; seq < paths.size(); ++seq) {
        const auto &path = paths[seq];
        auto query = path.queries.begin();
        for (size_t pos = 0; pos < path.tokens.size(); ++pos) {
          const int row = batch.n_tokens++;
          batch.token[row] = path.tokens[pos];
          batch.pos[row] = pos;
          batch.n_seq_id[row] = 1;
          batch.seq_id[row][0] = seq;
          batch.logits[row] = query != path.queries.end() && query->position == static_cast<int>(pos);
          if (batch.logits[row]) {
            output.emplace_back(row, &query->targets);
            ++query;
          }
        }
      }
      if (llama_decode(context.get(), batch) != 0)
        throw std::runtime_error("llama_decode failed");
      for (const auto &[row, targets] : output)
        write_log_probabilities(llama_get_logits_ith(context.get(), row), vocab_size, *targets);
      std::cout << std::flush;
    }
    llama_batch_free(batch);
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
