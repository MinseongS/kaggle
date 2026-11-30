// H5: flip-graph random walk for bilinear decompositions of a GF(2) tensor (n x n x n, n <= 16).
// Input (stdin): n r, then r lines "a b c" (decimal masks). Output: improved decompositions to stdout.
// Usage: ./flipgraph seed seconds plateau maxextra < start.txt
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

#define MAXR 256
typedef struct { uint16_t f[3]; } term;
static term T[MAXR], best[MAXR];
static int r, bestr, n;
static uint64_t s0, s1;
static inline uint64_t rnd(void) { // xorshift128+
  uint64_t a = s0, b = s1; s0 = b; a ^= a << 23; s1 = a ^ b ^ (a >> 17) ^ (b >> 26); return s1 + b;
}
static inline void del(int i) { T[i] = T[--r]; }

// merge/remove pass around index i; returns 1 if rank decreased
static int reduce_at(int i) {
  if (i >= r) return 0;
  if (!T[i].f[0] || !T[i].f[1] || !T[i].f[2]) { del(i); return 1; }
  for (int k = 0; k < r; k++) {
    if (k == i) continue;
    int eq = (T[k].f[0] == T[i].f[0]) + (T[k].f[1] == T[i].f[1]) + (T[k].f[2] == T[i].f[2]);
    if (eq >= 2) {
      int m = T[k].f[0] != T[i].f[0] ? 0 : (T[k].f[1] != T[i].f[1] ? 1 : 2);
      if (eq == 3) { // identical -> both cancel
        int hi = i > k ? i : k, lo = i > k ? k : i; del(hi); del(lo); return 1;
      }
      T[k].f[m] ^= T[i].f[m];
      del(i);
      if (!T[k < r ? k : 0].f[m]) {}
      // k may have moved if it was the last element; recheck zero terms globally (cheap)
      for (int z = 0; z < r; z++) if (!T[z].f[0] || !T[z].f[1] || !T[z].f[2]) { del(z); z--; }
      return 1;
    }
  }
  return 0;
}

int main(int argc, char **argv) {
  uint64_t seed = argc > 1 ? strtoull(argv[1], 0, 10) : 1;
  double secs = argc > 2 ? atof(argv[2]) : 60;
  long plateau = argc > 3 ? atol(argv[3]) : 1000000;
  int maxextra = argc > 4 ? atoi(argv[4]) : 3;
  s0 = 0x9E3779B97F4A7C15ULL ^ seed * 0xD1B54A32D192ED03ULL; s1 = seed * 0xABCDEF1234567ULL + 77; for (int i = 0; i < 20; i++) rnd();
  if (scanf("%d %d", &n, &r) != 2) return 1;
  for (int i = 0; i < r; i++) { unsigned a, b, c; if (scanf("%u %u %u", &a, &b, &c) != 3) return 1; T[i].f[0] = a; T[i].f[1] = b; T[i].f[2] = c; }
  memcpy(best, T, sizeof(T)); bestr = r;
  uint16_t mask = (uint16_t)((1u << n) - 1);
  clock_t t0 = clock(); long steps = 0, since = 0, plus = 0;
  fprintf(stderr, "start rank %d\n", r);
  while (1) {
    steps++; since++;
    if ((steps & 0xFFFFF) == 0) {
      double el = (double)(clock() - t0) / CLOCKS_PER_SEC;
      if (el > secs) break;
      if ((steps & 0xFFFFFFF) == 0) fprintf(stderr, "steps %ld rank %d best %d plus %ld %.0fs\n", steps, r, bestr, plus, el);
    }
    if (since > plateau || r > bestr + maxextra) {
      if (r > bestr + maxextra) { memcpy(T, best, sizeof(T)); r = bestr; }
      // plus transition: (a,b,c)+(a',b',c') -> (a+a',b,c)+(a',b,c)+(a',b',c')  (random mode roles)
      int i = rnd() % r, j = rnd() % r; if (i == j || r >= MAXR - 1) continue;
      int m = rnd() % 3;
      term ti = T[i];
      T[r] = ti; T[r].f[m] = T[j].f[m];
      T[i].f[m] ^= T[j].f[m];
      r++; plus++; since = 0;
      reduce_at(r - 1); reduce_at(i);
      continue;
    }
    int i = rnd() % r, m = rnd() % 3;
    // find j with same factor in mode m (random start scan)
    int st = rnd() % r, j = -1;
    for (int t = 0; t < r; t++) { int k = (st + t) % r; if (k != i && T[k].f[m] == T[i].f[m]) { j = k; break; } }
    if (j < 0) continue;
    int o1 = (m + 1) % 3, o2 = (m + 2) % 3; if (rnd() & 1) { int tt = o1; o1 = o2; o2 = tt; }
    T[i].f[o1] ^= T[j].f[o1];
    T[j].f[o2] ^= T[i].f[o2];
    int before = r;
    // reductions
    int hi = i > j ? i : j, lo = i > j ? j : i;
    reduce_at(hi); reduce_at(lo);
    (void)mask;
    if (r < before) {
      since = 0;
      if (r < bestr) {
        bestr = r; memcpy(best, T, sizeof(T));
        double el = (double)(clock() - t0) / CLOCKS_PER_SEC;
        fprintf(stderr, "NEW best %d at step %ld (%.0fs)\n", bestr, steps, el);
        printf("%d %d\n", n, bestr); for (int k = 0; k < bestr; k++) printf("%u %u %u\n", best[k].f[0], best[k].f[1], best[k].f[2]); fflush(stdout);
      }
    }
  }
  fprintf(stderr, "end steps %ld best %d plus %ld\n", steps, bestr, plus);
  return 0;
}
