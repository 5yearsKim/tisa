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

static bool matches_reference(const char* stage, const int32_t* actual, const int32_t* expected) {
  for (int i = 0; i < 4; ++i) {
    if (actual[i] != expected[i]) {
      printf("%s mismatch at index %d: expected %d, got %d\n", stage, i, expected[i], actual[i]);
      return false;
    }
  }
  return true;
}

int main() {
  // The prefix exercises nonzero DLTensor byte offsets.
  alignas(64) int8_t a[] = {99, 16, -3, -20, 4};
  alignas(64) int8_t b[] = {99, 12, -9, 2, 5};
  alignas(64) int32_t product[4]{};
  const int32_t expected_product[] = {186, -159, -232, 200};

#ifdef GEMMINI_PACKED_MATMUL
  alignas(64) int32_t output[4]{};
  int64_t shape[] = {2, 2};
  int64_t strides[] = {2, 1};
  DLTensor lhs = {a, {kDLCPU, 0}, 2, {kDLInt, 8, 1}, shape, strides, 1};
  DLTensor rhs = {b, {kDLCPU, 0}, 2, {kDLInt, 8, 1}, shape, strides, 1};
  DLTensor intermediate = {product, {kDLCPU, 0}, 2, {kDLInt, 32, 1}, shape, strides, 0};
  DLTensor relu = {output, {kDLCPU, 0}, 2, {kDLInt, 32, 1}, shape, strides, 0};
  TVMFFIAny matmul_args[] = {tensor_arg(&lhs), tensor_arg(&rhs), tensor_arg(&intermediate)};
  TVMFFIAny relu_args[] = {tensor_arg(&intermediate), tensor_arg(&relu)};
  TVMFFIAny result{};

  if (GEMMINI_PACKED_MATMUL(nullptr, matmul_args, 3, &result) != 0 ||
      !matches_reference("Gemmini matmul", product, expected_product)) {
    return 1;
  }
  const int32_t expected_output[] = {186, 0, 0, 200};
  if (__tvm_ffi_relu(nullptr, relu_args, 2, &result) != 0 ||
      !matches_reference("TVM ReLU", output, expected_output)) {
    return 1;
  }
  puts("TVM Gemmini matmul + ReLU passed");
#else
  gemmini_matmul_2x2(a + 1, b + 1, product);
  if (!matches_reference("Gemmini matmul", product, expected_product)) {
    return 1;
  }
  puts("Gemmini matmul passed");
#endif
  return 0;
}
