#include <math.h>
#include <stdint.h>

#include "layer_plan.h"

#if GATHER_IM2COL
#include "layer_gather.h"
#endif

void GEMMINI_MAIN(const int8_t* a, const int8_t* b, int32_t* c);

#if LAYER_ATTENTION

enum { kTokens = 4, kHead = 4, kValueWidth = 2 };

#if TRIM_MASKED
void GEMMINI_TRIM(const int8_t* a, const int8_t* b, int32_t* c);
#endif

static void softmax_row(const int32_t* scores, int active, int8_t* weights) {
  int32_t max = scores[0];
  for (int col = 1; col < active; ++col)
    if (scores[col] > max) max = scores[col];

  double exponentials[kTokens];
  double total = 0.0;
  for (int col = 0; col < active; ++col) {
    exponentials[col] = exp((scores[col] - max) * SOFTMAX_SCALE);
    total += exponentials[col];
  }
  for (int col = 0; col < active; ++col)
    weights[col] = (int8_t)(127.0 * exponentials[col] / total + 0.5);
  for (int col = active; col < kTokens; ++col) weights[col] = 0;
}

// Input matrices and output are row-major. Callers supply disjoint buffers.
void tisa_attention(const int8_t* q, const int8_t* k, const int8_t* v,
                    int32_t* output) {
  _Alignas(64) int8_t packed_keys[kTokens / 2][kHead * 2];
  _Alignas(64) int32_t scores[TILE_ROWS * kTokens];
  _Alignas(64) int32_t score_tile[TILE_ROWS * 2];
  _Alignas(64) int8_t weights[TILE_ROWS * kTokens];

  for (int j = 0; j < kTokens; j += 2)
    for (int d = 0; d < kHead; ++d)
      for (int lane = 0; lane < 2; ++lane)
        packed_keys[j / 2][d * 2 + lane] = k[(j + lane) * kHead + d];

  for (int first = 0; first < kTokens; first += TILE_ROWS) {
    for (int j = 0; j < kTokens; j += 2) {
#if SKIP_MASKED
      // No row in this batch can attend to this tile.
      if (j >= first + TILE_ROWS) break;
#endif
      const int start_row = TRIM_MASKED ? j : 0;
#if TRIM_MASKED
      if (start_row != 0)
        GEMMINI_TRIM(q + (first + start_row) * kHead,
                     packed_keys[j / 2], score_tile);
      else
#endif
        GEMMINI_MAIN(q + first * kHead, packed_keys[j / 2], score_tile);
      for (int row = start_row; row < TILE_ROWS; ++row)
        for (int lane = 0; lane < 2; ++lane)
          scores[row * kTokens + j + lane] =
              score_tile[(row - start_row) * 2 + lane];
    }
    for (int row = 0; row < TILE_ROWS; ++row)
      softmax_row(scores + row * kTokens, first + row + 1,
                  weights + row * kTokens);
    GEMMINI_MAIN(weights, v, output + first * kValueWidth);
  }
}

#else

enum { kHeight = 4, kWidth = 4, kChannels = 2, kPixels = kHeight * kWidth };
enum { kFilter = 3, kReduction = kFilter * kFilter * kChannels };
#ifdef GEMMINI_TAIL
void GEMMINI_TAIL(const int8_t* a, const int8_t* b, int32_t* c);
#endif

// Pack a range of output pixels and reduction lanes directly from NHWC input.
static void pack_panel(int8_t* panel, const int8_t* x, int first, int count,
                       int reduction, int depth) {
  for (int row = 0; row < count; ++row) {
    const int pixel = first + row;
    for (int lane = 0; lane < depth; ++lane) {
#if GATHER_IM2COL
      const int index = input_offsets[pixel][reduction + lane];
      panel[row * depth + lane] = index < 0 ? 0 : x[index];
#else
      const int filter = (reduction + lane) / kChannels;
      const int channel = (reduction + lane) % kChannels;
      const int y = pixel / kWidth + filter / kFilter - 1;
      const int col = pixel % kWidth + filter % kFilter - 1;
      panel[row * depth + lane] =
          y >= 0 && y < kHeight && col >= 0 && col < kWidth
              ? x[(y * kWidth + col) * kChannels + channel]
              : 0;
#endif
    }
  }
}

static void conv3x3(const int8_t* x, const int8_t* weights, const int8_t* skip,
                    int divisor, int8_t* output) {
  _Alignas(64) int8_t panel[MATERIALIZE ? kPixels * kReduction
                                       : TILE_ROWS * TILE_DEPTH];
  _Alignas(64) int32_t partial[TILE_ROWS * kChannels];
  int32_t sum[TILE_ROWS * kChannels];
  if (MATERIALIZE) {
    for (int start = 0; start < kReduction; start += TILE_DEPTH) {
      const int remaining = kReduction - start;
      const int depth = remaining < TILE_DEPTH ? remaining : TILE_DEPTH;
      pack_panel(panel + start * kPixels, x, 0, kPixels, start, depth);
    }
  }
  for (int first = 0; first < kPixels; first += TILE_ROWS) {
    for (int i = 0; i < TILE_ROWS * kChannels; ++i) sum[i] = 0;
    for (int start = 0; start < kReduction; start += TILE_DEPTH) {
      const int remaining = kReduction - start;
      const int depth = remaining < TILE_DEPTH ? remaining : TILE_DEPTH;
      const int8_t* a = panel;
      if (MATERIALIZE)
        a += start * kPixels + first * depth;
      else
        pack_panel(panel, x, first, TILE_ROWS, start, depth);
      const int8_t* b = weights + start * kChannels;
#ifdef GEMMINI_TAIL
      if (depth != TILE_DEPTH)
        GEMMINI_TAIL(a, b, partial);
      else
#endif
        GEMMINI_MAIN(a, b, partial);
      for (int i = 0; i < TILE_ROWS * kChannels; ++i) sum[i] += partial[i];
    }
    for (int i = 0; i < TILE_ROWS * kChannels; ++i) {
      const int index = first * kChannels + i;
      const int value = sum[i] / divisor + (skip ? skip[index] : 0);
      output[index] = value < 0 ? 0 : value > 127 ? 127 : value;
    }
  }
}

// Two zero-padded 3x3 convolutions and an identity skip connection.
void tisa_resnet_block(const int8_t* x, const int8_t* w1, const int8_t* w2,
                       int8_t* output) {
  _Alignas(64) int8_t hidden[kPixels * kChannels];
  conv3x3(x, w1, 0, FIRST_DIVISOR, hidden);
  conv3x3(hidden, w2, x, SECOND_DIVISOR, output);
}

#endif
