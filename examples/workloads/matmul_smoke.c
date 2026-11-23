#include <stdint.h>

void tisa_matmul(const int8_t* a, const int8_t* b, int32_t* c);

int main(void) {
  _Alignas(64) static const int8_t a[] = {1, 2, 3, 4, -1, 0, 1, 2};
  _Alignas(64) static const int8_t b[] = {1, 0, 0, 1, 2, 1, 1, -1};
  _Alignas(64) static int32_t c[] = {99, 99, 99, 99, 123};
  static const int32_t expected[] = {11, 1, 3, -1, 123};
  for (int trial = 0; trial < 2; ++trial) {
    tisa_matmul(a, b, c);
    for (unsigned i = 0; i < sizeof(expected) / sizeof(expected[0]); ++i) {
      if (c[i] != expected[i]) {
        return 1;
      }
    }
  }
  return 0;
}
