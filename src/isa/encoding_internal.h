#ifndef TISA_ENCODING_INTERNAL_H_
#define TISA_ENCODING_INTERNAL_H_

#include "ast.h"

namespace tisa {

// Whether the fixed bits of two validated layouts leave decoding ambiguous.
bool encoding_overlaps(const Encoding& lhs, const Encoding& rhs);

}  // namespace tisa

#endif  // TISA_ENCODING_INTERNAL_H_
