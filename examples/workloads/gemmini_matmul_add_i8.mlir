module {
  func.func @gemmini_matmul_add(%a: tensor<2x2xi8>, %b: tensor<2x4xi8>, %initial: tensor<2x4xi32>) -> tensor<2x4xi32> {
    %a32 = stablehlo.convert %a : (tensor<2x2xi8>) -> tensor<2x2xi32>
    %b32 = stablehlo.convert %b : (tensor<2x4xi8>) -> tensor<2x4xi32>
    %c = stablehlo.dot_general %a32, %b32, contracting_dims = [1] x [0],
      precision = [DEFAULT, DEFAULT] : (tensor<2x2xi32>, tensor<2x4xi32>) -> tensor<2x4xi32>
    %sum = stablehlo.add %c, %initial : tensor<2x4xi32>
    return %sum : tensor<2x4xi32>
  }
}
