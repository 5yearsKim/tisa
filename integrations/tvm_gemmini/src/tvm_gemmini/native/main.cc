#include <stdint.h>
#include <stdio.h>

#ifdef GEMMINI_PACKED_MATMUL
#include <tvm/ffi/c_api.h>

extern "C" int GEMMINI_PACKED_MATMUL(void*, const TVMFFIAny*, int32_t, TVMFFIAny*);
extern "C" int __tvm_ffi_relu(void*, const TVMFFIAny*, int32_t, TVMFFIAny*);

extern "C" void TVMFFIErrorSetRaisedFromCStr(const char* kind, const char* message) {
  printf("%s: %s\n", kind, message);
}

extern "C" void TVMFFIErrorSetRaisedFromCStrParts(const char* kind, const char** parts,
                                                int32_t count) {
  printf("%s: ", kind);
  for (int32_t i = 0; i < count; ++i) {
    if (parts[i] != nullptr) {
      printf("%s", parts[i]);
    }
  }
  puts("");
}

static TVMFFIAny tensor_arg(DLTensor* tensor) {
  TVMFFIAny arg{};
  arg.type_index = kTVMFFIDLTensorPtr;
  arg.v_ptr = tensor;
  return arg;
}
#else
extern "C" void gemmini_matmul_2x2(const int8_t* a, const int8_t* b, int32_t* c);
#endif

static bool matches_reference(const char* stage, const int32_t* actual, const int32_t* expected,
                              int count) {
  for (int i = 0; i < count; ++i) {
    if (actual[i] != expected[i]) {
      printf("%s mismatch at index %d: expected %d, got %d\n", stage, i, expected[i], actual[i]);
      return false;
    }
  }
  return true;
}

int main() {
#ifdef GEMMINI_PACKED_MATMUL
  constexpr int m = GEMMINI_M, k = GEMMINI_K, n = GEMMINI_N;
  // The prefix exercises nonzero DLTensor byte offsets.
  alignas(64) int8_t a[1 + m * k]{};
  alignas(64) int8_t b[1 + k * n]{};
  alignas(64) int32_t product[m * n]{};
  alignas(64) int32_t output[m * n]{};
  int32_t expected_product[m * n]{};
  int32_t expected_output[m * n]{};
  for (int i = 0; i < m * k; ++i) {
    a[1 + i] = (i * 13 + 16) % 41 - 20;
  }
  for (int i = 0; i < k * n; ++i) {
    b[1 + i] = (i * 11 + 9) % 29 - 14;
  }
  for (int i = 0; i < m; ++i) {
    for (int j = 0; j < n; ++j) {
      int32_t sum = 0;
      for (int p = 0; p < k; ++p) {
        sum += a[1 + i * k + p] * b[1 + p * n + j];
      }
      expected_product[i * n + j] = sum;
      expected_output[i * n + j] = sum < 0 ? 0 : sum;
    }
  }

  int64_t a_shape[] = {m, k}, b_shape[] = {k, n}, c_shape[] = {m, n};
  int64_t a_strides[] = {k, 1}, b_strides[] = {n, 1};
  DLTensor lhs = {a, {kDLCPU, 0}, 2, {kDLInt, 8, 1}, a_shape, a_strides, 1};
  DLTensor rhs = {b, {kDLCPU, 0}, 2, {kDLInt, 8, 1}, b_shape, b_strides, 1};
  DLTensor intermediate = {product, {kDLCPU, 0}, 2, {kDLInt, 32, 1}, c_shape, nullptr, 0};
  DLTensor relu = {output, {kDLCPU, 0}, 2, {kDLInt, 32, 1}, c_shape, nullptr, 0};
  TVMFFIAny matmul_args[] = {tensor_arg(&lhs), tensor_arg(&rhs), tensor_arg(&intermediate)};
  TVMFFIAny relu_args[] = {tensor_arg(&intermediate), tensor_arg(&relu)};
  TVMFFIAny result{};

  if (GEMMINI_PACKED_MATMUL(nullptr, matmul_args, 3, &result) != 0 ||
      !matches_reference("Gemmini matmul", product, expected_product, m * n)) {
    return 1;
  }
  if (__tvm_ffi_relu(nullptr, relu_args, 2, &result) != 0 ||
      !matches_reference("TVM ReLU", output, expected_output, m * n)) {
    return 1;
  }
  puts("TVM Gemmini matmul + ReLU passed");
#else
  alignas(64) int8_t a[] = {99, 16, -3, -20, 4};
  alignas(64) int8_t b[] = {99, 12, -9, 2, 5};
  alignas(64) int32_t product[4]{};
  const int32_t expected_product[] = {186, -159, -232, 200};
  gemmini_matmul_2x2(a + 1, b + 1, product);
  if (!matches_reference("Gemmini matmul", product, expected_product, 4)) {
    return 1;
  }
  puts("Gemmini matmul passed");
#endif
  return 0;
}
