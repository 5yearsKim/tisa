module {
  func.func @attention_scores(%a: tensor<2x2xi8>, %b: tensor<2x2xi8>) -> tensor<2x2xi32> {
    %a32 = stablehlo.convert %a : (tensor<2x2xi8>) -> tensor<2x2xi32>
    %b32 = stablehlo.convert %b : (tensor<2x2xi8>) -> tensor<2x2xi32>
    %c = stablehlo.dot_general %a32, %b32, contracting_dims = [1] x [1],
      precision = [DEFAULT, DEFAULT] : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x2xi32>
    return %c : tensor<2x2xi32>
  }
}
