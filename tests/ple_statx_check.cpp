#include "csrc/ple_table_iq.hpp"

#if defined(__linux__) && defined(STATX_DIOALIGN) && defined(AT_EMPTY_PATH)
#include <cassert>

struct ProbeCase {
    uint32_t mem, off, mask;
    int rc;
    uint32_t block;
    const char* error = "";
};
static ProbeCase probe;

extern "C" int __wrap_statx(int fd, const char* path, int flags, unsigned int request, struct statx* out) {
    assert(fd >= 0 && *path == '\0' && flags == AT_EMPTY_PATH && request == STATX_DIOALIGN);
    out->stx_mask = probe.mask;
    out->stx_dio_mem_align = probe.mem;
    out->stx_dio_offset_align = probe.off;
    return probe.rc;
}

int main(int argc, char** argv) {
    assert(argc == 2);
    q4iq::PleGgufInfo info;
    assert(q4iq::ple_parse_gguf(argv[1], info, true));
    const ProbeCase cases[] = {
        {4, 512, STATX_DIOALIGN, 0, 4096},
        {8192, 512, STATX_DIOALIGN, 0, 8192},
        {4096, 16384, STATX_DIOALIGN, 0, 16384},
        {131072, 512, STATX_DIOALIGN, 0, 0, "unsupported direct-I/O alignment"},
        {4096, 768, STATX_DIOALIGN, 0, 0, "unsupported direct-I/O alignment"},
        {131072, 512, 0, 0, 4096},
        {0, 0, STATX_DIOALIGN, -1, 4096},
        {0, 0, STATX_DIOALIGN, 0, 0, "does not support direct I/O"},
        {8, 0, STATX_DIOALIGN, 0, 0, "inconsistent direct-I/O alignment"},
        {0, 512, STATX_DIOALIGN, 0, 0, "inconsistent direct-I/O alignment"},
    };
    int failures = 0;
    for (const auto& c : cases) {
        probe = c;
        std::string err;
        q4iq::PleDirect reader;
        const bool opened = reader.open(argv[1], info, err);
        if (!opened && err.find("open(O_DIRECT) failed") == 0) {
            printf("SKIP statx mock: %s\n", err.c_str());
            return 0;
        }
        const bool pass = c.block ? opened && reader.alg == c.block
                                  : !opened && err.find(c.error) != std::string::npos && err.find(argv[1]) != std::string::npos;
        printf("%s statx rc=%d mask=0x%x mem=%u offset=%u: %s\n", pass ? "PASS" : "FAIL",
               c.rc, c.mask, c.mem, c.off, opened ? std::to_string(reader.alg).c_str() : err.c_str());
        if (!pass) ++failures;
    }
    return failures ? 1 : 0;
}
#else
int main() { puts("SKIP statx mock: STATX_DIOALIGN unavailable at build time"); }
#endif
