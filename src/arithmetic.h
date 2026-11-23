#ifndef TISA_ARITHMETIC_H_
#define TISA_ARITHMETIC_H_

#include "ast.h"

namespace tisa {

inline std::vector<Integer> Matmul(const std::vector<Integer>& lhs,
                                   TileShape left_shape,
                                   const std::vector<Integer>& rhs,
                                   TileShape right_shape) {
  std::vector<Integer> result(left_shape.rows * right_shape.cols);
  for (std::size_t row = 0; row < left_shape.rows; ++row) {
    for (std::size_t col = 0; col < right_shape.cols; ++col) {
      Integer& sum = result[row * right_shape.cols + col];
      for (std::size_t k = 0; k < left_shape.cols; ++k) {
        sum += lhs[row * left_shape.cols + k] * rhs[k * right_shape.cols + col];
      }
    }
  }
  return result;
}

inline Integer WrapI32(Integer value) {
  const Integer modulus = Integer(1) << 32;
  const Integer sign = Integer(1) << 31;
  value %= modulus;
  if (value < 0) {
    value += modulus;
  }
  if (value >= sign) {
    value -= modulus;
  }
  return value;
}

}  // namespace tisa

#endif  // TISA_ARITHMETIC_H_
