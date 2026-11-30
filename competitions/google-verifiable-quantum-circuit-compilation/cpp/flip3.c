// H13: GF(2) 3-텐서 (모드 크기 <= 128) 의 rank-1 분해에 대한 flip-graph 무작위 보행 (Kauers-Moosbauer 식).
// 목적: (1) 항 수 r 최소, (2) 같은 모드-0 인자 (출력 조합 c) 를 공유하는 항을 짝지어 AND 수 = sum_c ceil(n_c/2) 최소.
// 입력 (stdin): r 다음 r 줄 "c_hex a_hex w_hex". 출력 (stdout): 최선 분해 (같은 형식) — 기준: AND 수.
// Usage: ./flip3 seed seconds [plus_every] < start.txt > best.txt
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

typedef unsigned __int128 u128;
#define MAXR 2048
typedef struct { u128 f[3]; } term;
static term T[MAXR], B[MAXR];
static int r, br, bestand;
static uint64_t s0, s1;
static inline uint64_t rnd(void) { uint64_t a = s0, b = s1; s0 = b; a ^= a << 23; s1 = a ^ b ^ (a >> 17) ^ (b >> 26); return s1 + b; }
static inline void del(int i) { T[i] = T[--r]; }
static u128 parse(const char *s) { u128 v = 0; for (; *s; s++) { int d = (*s >= 'a') ? *s - 'a' + 10 : (*s >= 'A' ? *s - 'A' + 10 : *s - '0'); v = (v << 4) | (u128)d; } return v; }
static void pr(FILE *f, u128 v) { char buf[40]; int n = 0; if (!v) { fputc('0', f); return; } while (v) { int d = (int)(v & 15); buf[n++] = d < 10 ? '0' + d : 'a' + d - 10; v >>= 4; } while (n) fputc(buf[--n], f); }

static int andcost(void) {
  // 같은 c 를 공유하는 항 수 n_c → ceil(n_c/2). (정렬 대신 O(r^2) 표시)
  static char seen[MAXR]; memset(seen, 0, r); int cost = 0;
  for (int i = 0; i < r; i++) { if (seen[i]) continue; int n = 0; for (int k = i; k < r; k++) if (!seen[k] && T[k].f[0] == T[i].f[0]) { seen[k] = 1; n++; } cost += (n + 1) / 2; }
  return cost;
}
// i 주변 축약: 두 인자가 같은 항과 합치기, 0 인자 제거. 축약되면 1.
static int reduce_at(int i) {
  if (i >= r) return 0;
  if (!T[i].f[0] || !T[i].f[1] || !T[i].f[2]) { del(i); return 1; }
  for (int k = 0; k < r; k++) {
    if (k == i) continue;
    int e0 = T[k].f[0] == T[i].f[0], e1 = T[k].f[1] == T[i].f[1], e2 = T[k].f[2] == T[i].f[2];
    if (e0 + e1 + e2 >= 2) {
      if (e0 + e1 + e2 == 3) { int hi = i > k ? i : k, lo = i > k ? k : i; del(hi); del(lo); return 1; }
      int m = !e0 ? 0 : (!e1 ? 1 : 2);
      T[k].f[m] ^= T[i].f[m]; del(i);
      for (int z = 0; z < r; z++) if (!T[z].f[0] || !T[z].f[1] || !T[z].f[2]) { del(z); z--; }
      return 1;
    }
  }
  return 0;
}
int main(int argc, char **argv) {
  uint64_t seed = argc > 1 ? strtoull(argv[1], 0, 10) : 1;
  double secs = argc > 2 ? atof(argv[2]) : 60;
  long plus_every = argc > 3 ? atol(argv[3]) : 2000000;
  s0 = 0x9E3779B97F4A7C15ULL ^ (seed * 0xD1B54A32D192ED03ULL); s1 = seed * 0xABCDEF1234567ULL + 77; for (int i = 0; i < 20; i++) rnd();
  if (scanf("%d", &r) != 1) return 1;
  char a[64], b[64], c[64];
  for (int i = 0; i < r; i++) { if (scanf("%63s %63s %63s", a, b, c) != 3) return 1; T[i].f[0] = parse(a); T[i].f[1] = parse(b); T[i].f[2] = parse(c); }
  for (int i = 0; i < r; i++) while (reduce_at(i)) {}
  memcpy(B, T, sizeof(term) * r); br = r; bestand = andcost();
  fprintf(stderr, "start rank %d and %d\n", r, bestand);
  clock_t t0 = clock(); long steps = 0, since = 0;
  int idx[MAXR];
  while (1) {
    steps++; since++;
    if ((steps & 0xFFFF) == 0) {
      double el = (double)(clock() - t0) / CLOCKS_PER_SEC;
      if (el > secs) break;
      if ((steps & 0x3FFFFF) == 0) fprintf(stderr, "steps %ld rank %d best rank %d best and %d %.0fs\n", steps, r, br, bestand, el);
    }
    if ((steps & 0xFFF) == 0) { int ac = andcost(); if (ac < bestand) { memcpy(B, T, sizeof(term) * r); br = r; bestand = ac; } }
    int i = (int)(rnd() % (uint64_t)r);
    int mode = (int)(rnd() % 3);
    int n = 0;
    for (int k = 0; k < r; k++) if (k != i && T[k].f[mode] == T[i].f[mode]) idx[n++] = k;
    if (!n) {
      if (since > plus_every && r + 1 < MAXR) { // plus 전이: 항 하나를 둘로 쪼갬
        int m2 = (mode + 1 + (int)(rnd() % 2)) % 3; u128 rv = ((u128)rnd() << 64 | rnd()) & T[i].f[m2];
        if (rv && rv != T[i].f[m2]) { T[r] = T[i]; T[r].f[m2] = rv; T[i].f[m2] ^= rv; r++; since = 0; }
      }
      continue;
    }
    int k = idx[rnd() % (uint64_t)n];
    int m1 = (mode + 1) % 3, m2 = (mode + 2) % 3; if (rnd() & 1) { int t = m1; m1 = m2; m2 = t; }
    // T[i] + T[k] (공유 mode) -> (x, y_i + y_k, z_i), (x, y_k, z_k + z_i)
    T[i].f[m1] ^= T[k].f[m1];
    T[k].f[m2] ^= T[i].f[m2];
    int red = 0; red |= reduce_at(i < r ? i : 0); if (k < r) red |= reduce_at(k);
    if (red) {
      since = 0;
      int ac = andcost();
      if (r < br || (r == br && ac < bestand) || ac < bestand) {
        if (ac <= bestand) { memcpy(B, T, sizeof(term) * r); br = r; bestand = ac; }
      }
    }
  }
  r = br; memcpy(T, B, sizeof(term) * r);
  fprintf(stderr, "final rank %d and %d\n", br, bestand);
  printf("%d\n", br);
  for (int t = 0; t < br; t++) { pr(stdout, B[t].f[0]); putchar(' '); pr(stdout, B[t].f[1]); putchar(' '); pr(stdout, B[t].f[2]); putchar('\n'); }
  return 0;
}
