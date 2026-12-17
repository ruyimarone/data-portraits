/* Reference oracle: prints RedisBloom's (a, b) hash pair for each input key.
 *
 * Links the actual MurmurHash2.c from the pinned RedisBloom v2.4.3 tree so the
 * comparison is against the real code, not a transcription of it.
 *
 * Reads one key per line from stdin as a hex string (so arbitrary bytes,
 * including NULs and newlines, can be tested). Prints "<a> <b>" in hex.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

uint64_t MurmurHash64A_Bloom(const void *key, int len, uint64_t seed);

/* bloom_calc_hash64, verbatim from deps/bloom/bloom.c */
static void calc_hash64(const void *buffer, int len, uint64_t *a, uint64_t *b) {
    *a = MurmurHash64A_Bloom(buffer, len, 0xc6a4a7935bd1e995ULL);
    *b = MurmurHash64A_Bloom(buffer, len, *a);
}

static int unhex(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

int main(void) {
    char *line = NULL;
    size_t cap = 0;
    ssize_t n;
    unsigned char *buf = NULL;
    size_t bufcap = 0;

    while ((n = getline(&line, &cap, stdin)) != -1) {
        while (n > 0 && (line[n - 1] == '\n' || line[n - 1] == '\r')) line[--n] = 0;
        size_t len = (size_t)n / 2;
        if (len + 1 > bufcap) {
            bufcap = len + 1;
            buf = realloc(buf, bufcap);
        }
        for (size_t i = 0; i < len; i++) {
            buf[i] = (unsigned char)((unhex(line[2 * i]) << 4) | unhex(line[2 * i + 1]));
        }
        uint64_t a, b;
        calc_hash64(buf, (int)len, &a, &b);
        printf("%016llx %016llx\n", (unsigned long long)a, (unsigned long long)b);
    }

    free(line);
    free(buf);
    return 0;
}
