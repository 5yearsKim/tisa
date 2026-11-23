module {
  func.func @convolution(%image: tensor<1x2x3x1xi8>, %filter: tensor<2x2x1x1xi8>)
      -> tensor<1x1x2x1xi32> {
    %image32 = stablehlo.convert %image : (tensor<1x2x3x1xi8>) -> tensor<1x2x3x1xi32>
    %filter32 = stablehlo.convert %filter : (tensor<2x2x1x1xi8>) -> tensor<2x2x1x1xi32>
    %output = stablehlo.convolution(%image32, %filter32)
      dim_numbers = [b, 0, 1, f]x[0, 1, i, o]->[b, 0, 1, f],
      window = {stride = [1, 1], pad = [[0, 0], [0, 0]],
                lhs_dilate = [1, 1], rhs_dilate = [1, 1], reverse = [false, false]}
      {batch_group_count = 1 : i64, feature_group_count = 1 : i64,
       precision_config = [#stablehlo<precision DEFAULT>, #stablehlo<precision DEFAULT>]}
      : (tensor<1x2x3x1xi32>, tensor<2x2x1x1xi32>) -> tensor<1x1x2x1xi32>
    return %output : tensor<1x1x2x1xi32>
  }
}
