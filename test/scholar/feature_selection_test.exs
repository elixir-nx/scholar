defmodule Scholar.FeatureSelectionTest do
  use Scholar.Case, async: true
  alias Scholar.FeatureSelection
  doctest FeatureSelection

  describe "chi2" do
    test "matches scikit-learn with multiple classes" do
      x = Nx.tensor([[1, 0, 3], [2, 1, 0], [0, 4, 1], [3, 0, 2], [1, 5, 0], [0, 2, 6]])
      y = Nx.tensor([0, 0, 1, 1, 2, 2])

      {scores, pvalues} = FeatureSelection.chi2(x, y, num_classes: 3)

      assert_all_close(scores, Nx.tensor([1.14285714, 4.5, 1.5]))
      assert_all_close(pvalues, Nx.tensor([0.56471812, 0.10539922, 0.47236655]))
    end

    test "f64 input keeps f64 precision" do
      x =
        Nx.tensor([[1, 0, 3], [2, 1, 0], [0, 4, 1], [3, 0, 2], [1, 5, 0], [0, 2, 6]], type: :f64)

      y = Nx.tensor([0, 0, 1, 1, 2, 2])

      {scores, pvalues} = FeatureSelection.chi2(x, y, num_classes: 3)

      assert_all_close(
        scores,
        Nx.tensor([1.1428571428571428, 4.5, 1.5], type: :f64),
        atol: 1.0e-12,
        rtol: 1.0e-12
      )

      assert_all_close(
        pvalues,
        Nx.tensor([0.5647181220077592, 0.10539922456186433, 0.4723665527410149], type: :f64),
        atol: 1.0e-12,
        rtol: 1.0e-12
      )
    end

    test "works with jit_apply" do
      x =
        Nx.tensor([
          [5, 2],
          [3, 2],
          [4, 2],
          [2, 2],
          [1, 2],
          [1, 2],
          [1, 2],
          [1, 2],
          [1, 2],
          [1, 2]
        ])

      y = Nx.tensor([0, 0, 0, 0, 1, 1, 1, 1, 1, 1])

      {scores, pvalues} = Nx.Defn.jit_apply(&FeatureSelection.chi2/3, [x, y, [num_classes: 2]])

      assert_all_close(scores, Nx.tensor([7.5, 0.0]))
      assert_all_close(pvalues, Nx.tensor([0.00616990, 1.0]))
    end

    test "raises without num_classes" do
      x = Nx.tensor([[1, 2], [3, 4]])
      y = Nx.tensor([0, 1])

      assert_raise NimbleOptions.ValidationError, fn ->
        FeatureSelection.chi2(x, y)
      end
    end

    test "all-zero feature gets a NaN score and p-value" do
      x = Nx.tensor([[1, 0, 3], [2, 0, 0], [0, 0, 1], [3, 0, 2]])
      y = Nx.tensor([0, 0, 1, 1])

      {scores, pvalues} = FeatureSelection.chi2(x, y, num_classes: 2)

      assert Nx.is_nan(scores) == Nx.tensor([0, 1, 0], type: :u8)
      assert_all_close(Nx.take(scores, Nx.tensor([0, 2])), Nx.tensor([0.0, 0.0]))
      assert Nx.is_nan(pvalues) == Nx.tensor([0, 1, 0], type: :u8)
      assert_all_close(Nx.take(pvalues, Nx.tensor([0, 2])), Nx.tensor([1.0, 1.0]))
    end

    test "classes without samples do not affect the scores" do
      x =
        Nx.tensor([
          [1, 0, 3, 2],
          [2, 1, 0, 0],
          [0, 4, 1, 3],
          [3, 0, 2, 1],
          [1, 5, 0, 0],
          [0, 2, 6, 2]
        ])

      y = Nx.tensor([0, 0, 1, 1, 3, 3])

      {scores, pvalues} = FeatureSelection.chi2(x, y, num_classes: 4)

      assert_all_close(scores, Nx.tensor([1.14285714, 4.5, 1.5, 1.0]))
      assert_all_close(pvalues, Nx.tensor([0.56471812, 0.10539922, 0.47236655, 0.60653066]))
    end

    test "a single class gives NaN p-values" do
      x = Nx.tensor([[1, 0, 3], [2, 1, 0], [0, 4, 1]])
      y = Nx.tensor([0, 0, 0])

      {_scores, pvalues} = FeatureSelection.chi2(x, y, num_classes: 1)

      assert Nx.is_nan(pvalues) == Nx.tensor([1, 1, 1], type: :u8)
    end

    test "raises when x is not a matrix" do
      assert_raise ArgumentError,
                   "expected x to have shape {num_samples, num_features}, got tensor with shape: {4}",
                   fn ->
                     FeatureSelection.chi2(Nx.tensor([1, 2, 3, 4]), Nx.tensor([0, 0, 1, 1]),
                       num_classes: 2
                     )
                   end
    end

    test "raises when y is not a vector" do
      x = Nx.tensor([[1, 2], [3, 4]])

      assert_raise ArgumentError,
                   "expected y to have shape {num_samples}, got tensor with shape: {2, 1}",
                   fn -> FeatureSelection.chi2(x, Nx.tensor([[0], [1]]), num_classes: 2) end
    end

    test "raises when x and y have different number of samples" do
      x = Nx.tensor([[1, 2], [3, 4]])

      assert_raise ArgumentError,
                   "expected x and y to have the same number of samples, got 2 and 3",
                   fn -> FeatureSelection.chi2(x, Nx.tensor([0, 1, 1]), num_classes: 2) end
    end
  end

  describe "f_classif" do
    test "matches scikit-learn with multiple classes" do
      x = Nx.tensor([[1, 0, 3], [2, 1, 0], [0, 4, 1], [3, 0, 2], [1, 5, 0], [0, 2, 6]])
      y = Nx.tensor([0, 0, 1, 1, 2, 2])

      {scores, pvalues} = FeatureSelection.f_classif(x, y, num_classes: 3)

      assert_all_close(scores, Nx.tensor([0.36363636, 1.03846154, 0.19565217]))
      assert_all_close(pvalues, Nx.tensor([0.72209631, 0.45423543, 0.8320161]))
    end

    test "f64 input keeps f64 precision" do
      x =
        Nx.tensor([[1, 0, 3], [2, 1, 0], [0, 4, 1], [3, 0, 2], [1, 5, 0], [0, 2, 6]], type: :f64)

      y = Nx.tensor([0, 0, 1, 1, 2, 2])

      {scores, pvalues} = FeatureSelection.f_classif(x, y, num_classes: 3)

      assert_all_close(
        scores,
        Nx.tensor([0.3636363636363638, 1.0384615384615385, 0.19565217391304346], type: :f64),
        atol: 1.0e-12,
        rtol: 1.0e-12
      )

      assert_all_close(
        pvalues,
        Nx.tensor([0.7220963083946866, 0.45423543146434076, 0.8320161035345033], type: :f64),
        atol: 1.0e-12,
        rtol: 1.0e-12
      )
    end

    test "accepts negative values" do
      x = Nx.tensor([[-1.5, 2.0], [0.5, -3.0], [-2.0, 1.0], [3.0, 0.5], [2.5, -1.0], [4.0, 2.5]])
      y = Nx.tensor([0, 0, 0, 1, 1, 1])

      {scores, pvalues} = FeatureSelection.f_classif(x, y, num_classes: 2)

      assert_all_close(scores, Nx.tensor([22.32142857, 0.1322314]))
      assert_all_close(pvalues, Nx.tensor([0.00914076, 0.73453401]))
    end

    test "works with jit_apply" do
      x = Nx.tensor([[5, 1], [3, 3], [4, 2], [1, 3], [0, 2], [2, 4]])
      y = Nx.tensor([0, 0, 0, 1, 1, 1])

      {scores, pvalues} =
        Nx.Defn.jit_apply(&FeatureSelection.f_classif/3, [x, y, [num_classes: 2]])

      assert_all_close(scores, Nx.tensor([13.5, 1.5]))
      assert_all_close(pvalues, Nx.tensor([0.02131164, 0.28786413]))
    end

    test "raises without num_classes" do
      x = Nx.tensor([[1, 2], [3, 4]])
      y = Nx.tensor([0, 1])

      assert_raise NimbleOptions.ValidationError, fn ->
        FeatureSelection.f_classif(x, y)
      end
    end

    test "constant features get an infinite or NaN score" do
      x = Nx.tensor([[1, 7, 2], [1, 7, 3], [5, 7, 1], [5, 7, 4]])
      y = Nx.tensor([0, 0, 1, 1])

      {scores, pvalues} = FeatureSelection.f_classif(x, y, num_classes: 2)

      assert Nx.is_infinity(scores) == Nx.tensor([1, 0, 0], type: :u8)
      assert Nx.is_nan(scores) == Nx.tensor([0, 1, 0], type: :u8)
      assert_all_close(scores[2], Nx.tensor(0.0))
      assert Nx.is_nan(pvalues) == Nx.tensor([0, 1, 0], type: :u8)
      assert_all_close(Nx.take(pvalues, Nx.tensor([0, 2])), Nx.tensor([0.0, 1.0]))
    end

    test "classes without samples do not affect the scores" do
      x = Nx.tensor([[1, 0, 3], [2, 1, 0], [0, 4, 1], [3, 0, 2], [1, 5, 0], [0, 2, 6]])
      y = Nx.tensor([0, 0, 1, 1, 3, 3])

      {scores, pvalues} = FeatureSelection.f_classif(x, y, num_classes: 4)

      assert_all_close(scores, Nx.tensor([0.36363636, 1.03846154, 0.19565217]))
      assert_all_close(pvalues, Nx.tensor([0.72209631, 0.45423543, 0.8320161]))
    end

    test "keeps the precision of p-values close to 1 with many samples" do
      i = Nx.iota({4000})
      x = Nx.new_axis(Nx.remainder(Nx.multiply(i, 7), 13), 1)
      y = Nx.remainder(i, 2)

      {scores, pvalues} = FeatureSelection.f_classif(x, y, num_classes: 2)

      assert_all_close(scores, Nx.tensor([0.00257042]))
      assert_all_close(pvalues, Nx.tensor([0.95956765]))
    end

    test "raises when x is not a matrix" do
      assert_raise ArgumentError,
                   "expected x to have shape {num_samples, num_features}, got tensor with shape: {4}",
                   fn ->
                     FeatureSelection.f_classif(Nx.tensor([1, 2, 3, 4]), Nx.tensor([0, 0, 1, 1]),
                       num_classes: 2
                     )
                   end
    end

    test "raises when y is not a vector" do
      x = Nx.tensor([[1, 2], [3, 4]])

      assert_raise ArgumentError,
                   "expected y to have shape {num_samples}, got tensor with shape: {2, 1}",
                   fn -> FeatureSelection.f_classif(x, Nx.tensor([[0], [1]]), num_classes: 2) end
    end

    test "raises when x and y have different number of samples" do
      x = Nx.tensor([[1, 2], [3, 4]])

      assert_raise ArgumentError,
                   "expected x and y to have the same number of samples, got 2 and 3",
                   fn -> FeatureSelection.f_classif(x, Nx.tensor([0, 1, 1]), num_classes: 2) end
    end
  end

  describe "f_regression" do
    test "matches scikit-learn" do
      x = Nx.tensor([[1, 0, 3], [2, 1, 0], [0, 4, 1], [3, 0, 2], [1, 5, 0], [0, 2, 6]])
      y = Nx.tensor([1.5, 2.0, 0.5, 3.5, 1.0, 0.0])

      {scores, pvalues} = FeatureSelection.f_regression(x, y)

      assert_all_close(scores, Nx.tensor([80.27777778, 2.4246251, 0.57007126]))
      assert_all_close(pvalues, Nx.tensor([8.58476899e-4, 0.19443387, 0.49224969]))
    end

    test "f64 input keeps f64 precision" do
      x =
        Nx.tensor([[1, 0, 3], [2, 1, 0], [0, 4, 1], [3, 0, 2], [1, 5, 0], [0, 2, 6]], type: :f64)

      y = Nx.tensor([1.5, 2.0, 0.5, 3.5, 1.0, 0.0], type: :f64)

      {scores, pvalues} = FeatureSelection.f_regression(x, y)

      assert_all_close(
        scores,
        Nx.tensor([80.27777777777763, 2.42462509865825, 0.5700712589073641], type: :f64),
        atol: 1.0e-12,
        rtol: 1.0e-12
      )

      assert_all_close(
        pvalues,
        Nx.tensor([8.584768985223361e-4, 0.19443387226200232, 0.4922496925172379], type: :f64),
        atol: 1.0e-12,
        rtol: 1.0e-12
      )
    end

    test "without centering matches scikit-learn" do
      x = Nx.tensor([[1, 0, 3], [2, 1, 0], [0, 4, 1], [3, 0, 2], [1, 5, 0], [0, 2, 6]])
      y = Nx.tensor([1.5, 2.0, 0.5, 3.5, 1.0, 0.0])

      {scores, pvalues} = FeatureSelection.f_regression(x, y, center: false)

      assert_all_close(scores, Nx.tensor([199.31034483, 0.48942598, 0.85358625]))
      assert_all_close(pvalues, Nx.tensor([3.20931191e-5, 0.51538421, 0.39793584]))
    end

    test "accepts negative values" do
      x = Nx.tensor([[-1.5, 2.0], [0.5, -3.0], [-2.0, 1.0], [3.0, 0.5], [2.5, -1.0]])
      y = Nx.tensor([-2.0, 1.0, -3.0, 4.0, 2.5])

      {scores, pvalues} = FeatureSelection.f_regression(x, y)

      assert_all_close(scores, Nx.tensor([138.14754098, 0.73825209]))
      assert_all_close(pvalues, Nx.tensor([0.00132359, 0.45339855]))
    end

    test "works with jit_apply" do
      x = Nx.tensor([[1, 3], [2, 4], [1, 1], [3, 2], [4, 5]])
      y = Nx.tensor([1, 3, 2, 4, 5])

      {scores, pvalues} = Nx.Defn.jit_apply(&FeatureSelection.f_regression/3, [x, y, []])

      assert_all_close(scores, Nx.tensor([48.0, 1.0]))
      assert_all_close(pvalues, Nx.tensor([0.00616537, 0.39100222]))
    end

    test "constant and perfectly correlated features get finite scores" do
      x = Nx.tensor([[1, 7, 2], [2, 7, 4], [3, 7, 1], [4, 7, 3]], type: :f64)
      y = Nx.tensor([1, 2, 3, 4], type: :f64)

      {scores, pvalues} = FeatureSelection.f_regression(x, y)

      assert_all_close(scores, Nx.tensor([1.7976931348623157e308, 0.0, 0.0], type: :f64))
      assert_all_close(pvalues, Nx.tensor([0.0, 1.0, 1.0], type: :f64))
    end

    test "constant target gives zero scores" do
      x = Nx.tensor([[1, 7, 2], [2, 7, 4], [3, 7, 1], [4, 7, 3]])
      y = Nx.tensor([1, 1, 1, 1])

      {scores, pvalues} = FeatureSelection.f_regression(x, y)

      assert_all_close(scores, Nx.tensor([0.0, 0.0, 0.0]))
      assert_all_close(pvalues, Nx.tensor([1.0, 1.0, 1.0]))
    end

    test "without force_finite keeps infinite and NaN scores" do
      x = Nx.tensor([[1, 7, 2], [2, 7, 4], [3, 7, 1], [4, 7, 3]])
      y = Nx.tensor([1, 2, 3, 4])

      {scores, pvalues} = FeatureSelection.f_regression(x, y, force_finite: false)

      assert Nx.is_infinity(scores) == Nx.tensor([1, 0, 0], type: :u8)
      assert Nx.is_nan(scores) == Nx.tensor([0, 1, 0], type: :u8)
      assert_all_close(scores[2], Nx.tensor(0.0))
      assert Nx.is_nan(pvalues) == Nx.tensor([0, 1, 0], type: :u8)
      assert_all_close(Nx.take(pvalues, Nx.tensor([0, 2])), Nx.tensor([0.0, 1.0]))
    end

    test "rounding does not make perfectly correlated features negative" do
      x = Nx.tensor([[0.1], [0.2], [0.3], [0.7]], type: :f64)
      y = Nx.multiply(Nx.tensor([0.1, 0.2, 0.3, 0.7], type: :f64), 0.3)

      {scores, _pvalues} = FeatureSelection.f_regression(x, y)

      assert Nx.greater(scores, 1.0e15) == Nx.tensor([1], type: :u8)
    end

    test "large values do not overflow" do
      x = Nx.tensor([[1, 0, 3], [2, 1, 0], [0, 4, 1], [3, 0, 2], [1, 5, 0], [0, 2, 6]])
      y = Nx.tensor([1.5, 2.0, 0.5, 3.5, 1.0, 0.0])
      x = Nx.multiply(x, 1.0e10)
      y = Nx.multiply(y, 1.0e10)

      {scores, pvalues} = FeatureSelection.f_regression(x, y)

      assert_all_close(scores, Nx.tensor([80.27777778, 2.4246251, 0.57007126]))
      assert_all_close(pvalues, Nx.tensor([8.58476899e-4, 0.19443387, 0.49224969]))
    end

    test "keeps the precision of small p-values" do
      x = Nx.tensor([[1, 0.5], [2, 0.1], [3, 0.4], [4, 0.3], [5, 0.2]])
      y = Nx.tensor([1.001, 1.999, 3.002, 4.0, 4.998])

      {_scores, pvalues} = FeatureSelection.f_regression(x, y)

      assert_all_close(pvalues, Nx.tensor([2.76078110e-10, 0.50533237]), atol: 0.0, rtol: 1.0e-3)
    end

    test "keeps the precision of p-values close to 1 with many samples" do
      i = Nx.iota({4000})
      x = Nx.new_axis(Nx.remainder(Nx.multiply(i, 7), 13), 1)
      y = Nx.remainder(Nx.multiply(i, 5), 11)

      {scores, pvalues} = FeatureSelection.f_regression(x, y)

      assert_all_close(scores, Nx.tensor([0.00300132]))
      assert_all_close(pvalues, Nx.tensor([0.95631301]))
    end

    test "raises when x is not a matrix" do
      assert_raise ArgumentError,
                   "expected x to have shape {num_samples, num_features}, got tensor with shape: {4}",
                   fn ->
                     FeatureSelection.f_regression(
                       Nx.tensor([1, 2, 3, 4]),
                       Nx.tensor([1, 2, 3, 4])
                     )
                   end
    end

    test "raises when y is not a vector" do
      x = Nx.tensor([[1, 2], [3, 4]])

      assert_raise ArgumentError,
                   "expected y to have shape {num_samples}, got tensor with shape: {2, 1}",
                   fn -> FeatureSelection.f_regression(x, Nx.tensor([[0], [1]])) end
    end

    test "raises when x and y have different number of samples" do
      x = Nx.tensor([[1, 2], [3, 4]])

      assert_raise ArgumentError,
                   "expected x and y to have the same number of samples, got 2 and 3",
                   fn -> FeatureSelection.f_regression(x, Nx.tensor([1, 2, 3])) end
    end
  end
end
