// Linux-portable gate check for q4metal::find_gguf_first_tensor_offset
// (csrc/metal/nvme_store.hpp). Build with clang++ -fblocks and a minimal
// dispatch/dispatch.h stub (Metal's dispatch_apply/blocks are unavailable
// off macOS); the parser under test is the real shared-header code path.
// Exits non-zero if the Metal gate wrongly accepts a fixture.
#include "csrc/metal/nvme_store.hpp"
#include <cstdio>
#include <string>
#include <unistd.h>
#include <sys/wait.h>
#include <sys/types.h>
int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <fixture-dir>\n", argv[0]); return 2; }
    std::string dir = argv[1];
    int fails = 0;
    auto expect_reject = [&](const char* name) {
        fflush(stdout);  // parent has no buffered output pending across fork
        pid_t pid = fork();
        if (pid == 0) {
            uint64_t n = 0;
            (void)q4metal::find_gguf_first_tensor_offset(dir + "/" + name, n);
            _exit(0);  // accepted -> wrong
        }
        int st = 0; waitpid(pid, &st, 0);
        bool rejected = WIFEXITED(st) && WEXITSTATUS(st) == 1;
        printf("%s: %s\n", name, rejected ? "REJECTED (expected)" : "ACCEPTED (BUG)");
        if (!rejected) ++fails;
    };
    expect_reject("synth_IQ4_NL.gguf");     // 4096 rows != PLE_N_ROWS
    expect_reject("synth_Q8_0.gguf");       // type != IQ4_NL
    expect_reject("synth_BF16.gguf");       // type != IQ4_NL
    expect_reject("two_overlap_start.gguf"); // shared parser overlap rejection
    printf(fails ? "metal gate: %d FAILURES\n" : "metal gate: ALL REJECTS PASS\n", fails);
    return fails ? 1 : 0;
}
