// CPU harness for csrc/cli_prompts.hpp (shared IQ + Metal direct-CLI parser).
// Build in a private temp dir, e.g.:
//   g++ -std=c++17 -Icsrc tests/test_cli_prompts_harness.cpp -o "$TMPDIR/harness"
// Run with a caller-supplied fixture path inside a private temp folder:
//   "$TMPDIR/harness" "$TMPDIR/cli_prompts_harness_ids.txt"
// Exits non-zero on any failure. No GPU / weights needed.
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>
#include "cli_prompts.hpp"
static int fails = 0;
#define CHECK(cond, msg) do { if (!(cond)) { std::printf("FAIL %s\n", msg); ++fails; } else std::printf("ok %s\n", msg); } while (0)
static bool parse_ok(const std::string& s, std::vector<int64_t> want) {
    std::vector<int64_t> out;
    return parse_i64_csv_strict(s, out) && out == want;
}
int main(int argc, char** argv) {
    CHECK(parse_ok("1,2,3", {1,2,3}), "plain csv");
    CHECK(parse_ok("1, 2, 3", {1,2,3}), "comma-space accepted");
    CHECK(parse_ok(" 1 ,2\t,3\r", {1,2,3}), "trim space/tab/CR");
    CHECK(parse_ok("1,,3", {1,3}), "empty items skipped");
    CHECK(parse_ok("", {}), "empty -> empty (caller rejects)");
    CHECK(!parse_ok("1,x,3", {}), "garbage rejected");
    CHECK(!parse_ok("12x,3", {}), "garbage suffix rejected");
    CHECK(!parse_ok("99999999999999999999", {}), "overflow rejected");
    CHECK(!parse_ok("1,2;3", {}), "semicolon in single list rejected");
    CHECK(parse_ok("-1,2", {-1,2}), "negative parses (validate rejects range)");
    // ids-file: CRLF + comma-space + blank lines.
    // The fixture path is caller-supplied via argv[1] (a private temp
    // folder); without it this subsection is skipped but the strict
    // parser tests above and the ids-list test below still run.
    if (argc == 2) {
        const char* f = argv[1];
        std::vector<std::vector<int64_t>> prompts; std::string src;
        { std::ofstream o(f, std::ios::binary); o << "1, 2\r\n\r\n4,5\r\n"; }
        CHECK(load_cli_prompts(f, "", "", false, false, false, prompts, src)
              && prompts == std::vector<std::vector<int64_t>>({{1,2},{4,5}}), "CRLF ids-file");
        CHECK(validate_cli_prompts(prompts, 10, src), "validate ok");
        CHECK(!validate_cli_prompts(prompts, 1, src), "prompt>max_seq rejected");
        prompts = {{-1}}; CHECK(!validate_cli_prompts(prompts, 10, src), "negative id rejected");
        prompts = {{q4iq::VOCAB_SIZE}}; CHECK(!validate_cli_prompts(prompts, 10, src), "VOCAB id rejected");
    }
    std::vector<std::vector<int64_t>> prompts; std::string src;
    // ids-list with comma-space members
    prompts.clear();
    CHECK(load_cli_prompts("", "1, 2; 3,4", "", true, true, false, prompts, src)
          && prompts == std::vector<std::vector<int64_t>>({{1,2},{3,4}}), "ids-list comma-space");
    std::printf(fails ? "FAILURES %d\n" : "ALL PASS\n", fails);
    return fails ? 1 : 0;
}
