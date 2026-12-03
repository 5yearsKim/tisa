// Chipyard HTIF entry point for the two functions exported by TVM.
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

#include <tvm/ffi/c_api.h>

extern "C" {
int __tvm_ffi_fused_relax_matmul_tisa(void*, const TVMFFIAny*, int32_t, TVMFFIAny*);
int __tvm_ffi_relu(void*, const TVMFFIAny*, int32_t, TVMFFIAny*);

void TVMFFIErrorSetRaisedFromCStr(const char* kind, const char* message) {
  printf("%s: %s\n", kind, message);
}

void TVMFFIErrorSetRaisedFromCStrParts(const char* kind, const char** parts, int32_t count) {
  printf("%s: ", kind);
  for (int32_t i = 0; i < count; ++i) {
    if (parts[i] != nullptr) printf("%s", parts[i]);
  }
  printf("\n");
}
}

namespace {

DLTensor make_tensor(void* data, int64_t* shape, int64_t* strides, uint8_t bits, uint64_t offset) {
  return {data, {kDLCPU, 0}, 2, {kDLInt, bits, 1}, shape, strides, offset};
}

TVMFFIAny tensor_arg(DLTensor* tensor) {
  TVMFFIAny arg{};
  arg.type_index = kTVMFFIDLTensorPtr;
  arg.v_ptr = tensor;
  return arg;
}

}  // namespace

int main() {
  // Nonzero byte offsets exercise TVM views at the matmul boundary.
  alignas(64) int8_t a[] = {99, -8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7};
  alignas(64) int8_t b[] = {99, 1, -2, 3, -4, 5, -6, 7, -8};
  alignas(64) int32_t intermediate[8]{};
  alignas(64) int32_t output[8]{};
  int64_t a_shape[] = {4, 4};
  int64_t c_shape[] = {4, 2};
  int64_t a_strides[] = {4, 1};
  int64_t c_strides[] = {2, 1};

  DLTensor a_tensor = make_tensor(a, a_shape, a_strides, 8, 1);
  DLTensor b_tensor = make_tensor(b, c_shape, c_strides, 8, 1);
  DLTensor intermediate_tensor = make_tensor(intermediate, c_shape, c_strides, 32, 0);
  DLTensor output_tensor = make_tensor(output, c_shape, c_strides, 32, 0);

  TVMFFIAny matmul_args[] = {tensor_arg(&a_tensor), tensor_arg(&b_tensor),
                             tensor_arg(&intermediate_tensor)};
  TVMFFIAny relu_args[] = {tensor_arg(&intermediate_tensor), tensor_arg(&output_tensor)};
  TVMFFIAny result{};
  if (__tvm_ffi_fused_relax_matmul_tisa(nullptr, matmul_args, 3, &result) != 0 ||
      __tvm_ffi_relu(nullptr, relu_args, 2, &result) != 0) {
    return 1;
  }

  for (int row = 0; row < 4; ++row) {
    for (int col = 0; col < 2; ++col) {
      int32_t expected = 0;
      for (int k = 0; k < 4; ++k) {
        expected += a[1 + row * 4 + k] * b[1 + k * 2 + col];
      }
      const int index = row * 2 + col;
      if (intermediate[index] != expected || output[index] != (expected > 0 ? expected : 0)) {
        printf("Mismatch at (%d, %d)\n", row, col);
        return 1;
      }
    }
  }

  puts("TVM Gemmini matmul + ReLU passed");
  return 0;
}
