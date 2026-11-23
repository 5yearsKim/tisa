#ifndef TISA_INTEGER_H_
#define TISA_INTEGER_H_

#include <boost/multiprecision/cpp_int.hpp>

namespace tisa {

using Integer = boost::multiprecision::cpp_int;

inline Integer wrap_i32(Integer value) {
  const Integer sign = Integer(1) << 31;
  const Integer modulus = sign << 1;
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

#endif  // TISA_INTEGER_H_
