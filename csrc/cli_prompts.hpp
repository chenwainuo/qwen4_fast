#pragma once
// Shared direct-CLI prompt parsing/validation for engine_iq.cu and
// metal/engine_metal.mm. Self-contained: relies only on model_format_iq.hpp
// (q4iq::VOCAB_SIZE) and the C++17 standard library.
#include <charconv>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "model_format_iq.hpp"

// Strict CSV for direct-CLI token lists: std::stoll alone would silently
// accept "12x" as 12 and throw (abort) on "x" / overflow. Surrounding
// whitespace (comma-space lists, CRLF line endings) is trimmed per item;
// empty items (",,") stay skipped, matching parse_i64_csv. Returns false
// on any malformed or out-of-range item, reporting the offending item.
static inline bool parse_i64_csv_strict(const std::string& s, std::vector<int64_t>& out) {
    out.clear();
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        const size_t b = item.find_first_not_of(" \t\r");
        if (b == std::string::npos) continue;
        const size_t e = item.find_last_not_of(" \t\r") + 1;
        const char* begin = item.data() + b;
        const char* end = item.data() + e;
        int64_t value = 0;
        const auto parsed = std::from_chars(begin, end, value);
        if (parsed.ec != std::errc{} || parsed.ptr != end) {
            std::fprintf(stderr, "ERROR: malformed token id '%s'\n", item.substr(b, e - b).c_str());
            return false;
        }
        out.push_back(value);
    }
    return true;
}

// Direct-CLI prompt loading/validation, run before engine init so invalid
// input fails fast with a clear error instead of reaching prefill. Mirrors
// the serve-path guards (--serve-stdin already rejects empty/too-long
// requests and caps max_new to the remaining context): only the prompt
// itself must fit --max-seq; an oversized --max-new just truncates at
// max_seq in the decode loops (and extra overshoot is harmless). Applies
// unchanged to dump-logits, which only prefills.
static inline bool load_cli_prompts(const std::string& ids_file, const std::string& ids_list_str,
                                    const std::string& ids_str, bool use_list, bool list_given, bool ids_given,
                                    std::vector<std::vector<int64_t>>& out, std::string& source) {
    if (!ids_file.empty()) {
        source = "--ids-file";
        std::ifstream ifs(ids_file);
        if (!ifs) { std::fprintf(stderr, "Cannot open ids-file %s\n", ids_file.c_str()); return false; }
        std::string line;
        size_t lno = 0;
        while (std::getline(ifs, line)) {
            ++lno;
            if (!line.empty() && line.back() == '\r') line.pop_back();  // CRLF files
            if (line.empty()) continue;  // blank lines are separators, not prompts
            std::vector<int64_t> p;
            if (!parse_i64_csv_strict(line, p)) return false;
            if (p.empty()) {
                std::fprintf(stderr, "ERROR: --ids-file: line %zu has no token ids ('%s')\n",
                             lno, line.c_str());
                return false;
            }
            out.push_back(std::move(p));
        }
    } else if (use_list && list_given) {
        source = "--ids-list";
        if (ids_list_str.empty()) {
            std::fprintf(stderr, "ERROR: --ids-list: empty prompt list\n");
            return false;
        }
        std::stringstream ss(ids_list_str);
        std::string item;
        size_t idx = 0;
        while (std::getline(ss, item, ';')) {
            std::vector<int64_t> p;
            if (!parse_i64_csv_strict(item, p)) return false;
            if (p.empty()) {
                std::fprintf(stderr, "ERROR: --ids-list: prompt %zu is empty\n", idx);
                return false;
            }
            out.push_back(std::move(p));
            ++idx;
        }
    } else {
        source = "--ids";
        if (ids_given && ids_str.empty()) {
            std::fprintf(stderr, "ERROR: --ids: empty prompt\n");
            return false;
        }
        std::vector<int64_t> p;
        if (!parse_i64_csv_strict(ids_str, p)) return false;
        out.push_back(std::move(p));
    }
    return true;
}

static inline bool validate_cli_prompts(const std::vector<std::vector<int64_t>>& prompts,
                                        long long max_seq, const std::string& source) {
    if (prompts.empty()) {
        std::fprintf(stderr, "ERROR: %s: no prompts (empty input)\n", source.c_str());
        return false;
    }
    for (size_t i = 0; i < prompts.size(); ++i) {
        const auto& pr = prompts[i];
        if (pr.empty()) {
            std::fprintf(stderr, "ERROR: %s: prompt %zu is empty\n", source.c_str(), i);
            return false;
        }
        for (int64_t id : pr) {
            if (id < 0 || id >= q4iq::VOCAB_SIZE) {
                std::fprintf(stderr, "ERROR: %s: prompt %zu has token id %lld outside [0, %d)\n",
                             source.c_str(), i, (long long)id, q4iq::VOCAB_SIZE);
                return false;
            }
        }
        if ((long long)pr.size() > max_seq) {
            std::fprintf(stderr, "ERROR: %s: prompt %zu is too long: %zu tokens exceeds --max-seq %lld\n",
                         source.c_str(), i, pr.size(), max_seq);
            return false;
        }
    }
    return true;
}
