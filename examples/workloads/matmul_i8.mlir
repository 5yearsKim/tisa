module {
  func.func @matmul(%a: tensor<2x4xi8>, %b: tensor<4x2xi8>) -> tensor<2x2xi32> {
    %a32 = stablehlo.convert %a : (tensor<2x4xi8>) -> tensor<2x4xi32>
    %b32 = stablehlo.convert %b : (tensor<4x2xi8>) -> tensor<4x2xi32>
    %c = stablehlo.dot_general %a32, %b32, contracting_dims = [1] x [0],
      precision = [DEFAULT, DEFAULT] : (tensor<2x4xi32>, tensor<4x2xi32>) -> tensor<2x2xi32>
    return %c : tensor<2x2xi32>
  }
}
