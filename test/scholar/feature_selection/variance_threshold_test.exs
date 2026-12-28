defmodule Scholar.FeatureSelection.VarianceThresholdTest do
  use Scholar.Case, async: true
  alias Scholar.FeatureSelection.VarianceThreshold
  doctest VarianceThreshold

  defp x(type \\ :f32) do
    Nx.tensor(
      [
        [1.0, 0.5, 10.0, 2.0],
        [2.0, 0.5, 0.0, 2.1],
        [3.0, 0.5, 5.0, 2.2],
        [4.0, 0.5, 20.0, 2.0]
      ],
      type: type
    )
  end

  describe "fit" do
    test "matches scikit-learn" do
      model = VarianceThreshold.fit(x())

      assert_all_close(model.variances, Nx.tensor([1.25, 0.0, 54.6875, 0.006875]))
      assert model.mask == Nx.tensor([1, 0, 1, 1], type: :u8)
    end

    test "matches scikit-learn with a threshold" do
      assert VarianceThreshold.fit(x(), threshold: 0.01).mask ==
               Nx.tensor([1, 0, 1, 0], type: :u8)

      assert VarianceThreshold.fit(x(), threshold: 50.0).mask ==
               Nx.tensor([0, 0, 1, 0], type: :u8)
    end

    test "removes features with variance equal to the threshold" do
      assert VarianceThreshold.fit(x(), threshold: 1.25).mask ==
               Nx.tensor([0, 0, 1, 0], type: :u8)
    end

    test "removes constant features with a rounding error in the variance" do
      x = Nx.tensor([[3.3, 1.0], [3.3, 2.0], [3.3, 3.0]], type: :f64)
      model = VarianceThreshold.fit(x)

      assert Nx.greater(model.variances[0], 0) == Nx.tensor(1, type: :u8)
      assert model.mask == Nx.tensor([0, 1], type: :u8)
    end

    test "compares with the threshold in the precision of the input" do
      a = 2 * :math.sqrt(0.1000000001)
      x = Nx.tensor([[0.0], [a]], type: :f64)

      assert VarianceThreshold.fit(x, threshold: 0.1).mask == Nx.tensor([1], type: :u8)
    end

    test "works with f64" do
      model = VarianceThreshold.fit(x(:f64))

      assert_all_close(
        model.variances,
        Nx.tensor([1.25, 0.0, 54.6875, 0.006875000000000012], type: :f64),
        atol: 1.0e-12,
        rtol: 1.0e-12
      )
    end

    test "works with unsigned integers" do
      x = Nx.tensor([[0, 3], [200, 3], [0, 3], [200, 3]], type: :u8)
      model = VarianceThreshold.fit(x)

      assert_all_close(model.variances, Nx.tensor([10_000.0, 0.0]))
      assert model.mask == Nx.tensor([1, 0], type: :u8)
    end

    test "works with jit_apply" do
      model = Nx.Defn.jit_apply(&VarianceThreshold.fit/2, [x(), [threshold: 0.01]])

      assert_all_close(model.variances, Nx.tensor([1.25, 0.0, 54.6875, 0.006875]))
      assert model.mask == Nx.tensor([1, 0, 1, 0], type: :u8)
    end
  end

  describe "transform" do
    test "keeps the selected features" do
      model = VarianceThreshold.fit(x())

      assert_all_close(
        VarianceThreshold.transform(
          model,
          Nx.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
        ),
        Nx.tensor([[1.0, 3.0, 4.0], [5.0, 7.0, 8.0]])
      )
    end

    test "fit_transform matches scikit-learn" do
      assert_all_close(
        VarianceThreshold.fit_transform(x(), threshold: 0.01),
        Nx.tensor([[1.0, 10.0], [2.0, 0.0], [3.0, 5.0], [4.0, 20.0]])
      )
    end
  end

  describe "errors" do
    test "wrong input rank" do
      assert_raise ArgumentError,
                   "expected x to have shape {num_samples, num_features}, got tensor with shape: {4}",
                   fn -> VarianceThreshold.fit(Nx.tensor([1.0, 2.0, 3.0, 4.0])) end
    end

    test "negative threshold" do
      assert_raise NimbleOptions.ValidationError, fn ->
        VarianceThreshold.fit(x(), threshold: -1.0)
      end
    end

    test "no feature above the threshold" do
      model = VarianceThreshold.fit(x(), threshold: 100.0)

      assert_raise ArgumentError, "no feature has variance above the threshold", fn ->
        VarianceThreshold.transform(model, x())
      end
    end

    test "wrong number of features in transform" do
      model = VarianceThreshold.fit(x())

      assert_raise ArgumentError,
                   "expected x to have shape {num_samples, 4}, got tensor with shape: {2, 3}",
                   fn -> VarianceThreshold.transform(model, Nx.iota({2, 3})) end
    end
  end
end
