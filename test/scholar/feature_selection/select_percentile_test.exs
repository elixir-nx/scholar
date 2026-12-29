defmodule Scholar.FeatureSelection.SelectPercentileTest do
  use Scholar.Case, async: true
  alias Scholar.FeatureSelection
  alias Scholar.FeatureSelection.SelectPercentile
  doctest SelectPercentile

  describe "fit" do
    test "matches scikit-learn with chi2" do
      x =
        Nx.tensor([
          [1, 0, 3, 2],
          [2, 1, 0, 0],
          [0, 4, 1, 3],
          [3, 0, 2, 1],
          [1, 5, 0, 0],
          [0, 2, 6, 2]
        ])

      y = Nx.tensor([0, 0, 1, 1, 2, 2])
      score_function = &FeatureSelection.chi2(&1, &2, num_classes: 3)

      model = SelectPercentile.fit(x, y, score_function, percentile: 50)

      assert_all_close(model.scores, Nx.tensor([1.14285714, 4.5, 1.5, 1.0]))
      assert_all_close(model.pvalues, Nx.tensor([0.56471812, 0.10539922, 0.47236655, 0.60653066]))
      assert model.indices == Nx.tensor([1, 2])
    end

    test "selects the highest 10 percent by default" do
      x =
        Nx.tensor([
          [1, 0, 3, 2],
          [2, 1, 0, 0],
          [0, 4, 1, 3],
          [3, 0, 2, 1],
          [1, 5, 0, 0],
          [0, 2, 6, 2]
        ])

      y = Nx.tensor([0, 0, 1, 1, 2, 2])
      score_function = &FeatureSelection.chi2(&1, &2, num_classes: 3)

      assert SelectPercentile.fit(x, y, score_function).indices == Nx.tensor([1])
    end

    test "selects all features with percentile 100" do
      x = Nx.broadcast(0.0, {2, 4})
      y = Nx.tensor([0, 1])
      score_function = fn _x, _y -> Nx.tensor([1.0, 3.0, 3.0, 2.0]) end

      assert SelectPercentile.fit(x, y, score_function, percentile: 100).indices ==
               Nx.tensor([0, 1, 2, 3])
    end

    test "selects the features with the lowest indices on ties" do
      x = Nx.broadcast(0.0, {2, 4})
      y = Nx.tensor([0, 1])
      score_function = fn _x, _y -> Nx.tensor([1.0, 3.0, 3.0, 2.0]) end

      assert SelectPercentile.fit(x, y, score_function, percentile: 50).indices ==
               Nx.tensor([1, 2])

      assert SelectPercentile.fit(x, y, score_function, percentile: 25).indices ==
               Nx.tensor([1])

      score_function = fn _x, _y -> Nx.tensor([3.0, 3.0, 3.0, 3.0]) end

      assert SelectPercentile.fit(x, y, score_function, percentile: 50).indices ==
               Nx.tensor([0, 1])
    end

    test "gives NaN p-values when the score function returns only the scores" do
      x = Nx.broadcast(0.0, {2, 3})
      y = Nx.tensor([0, 1])
      score_function = fn _x, _y -> Nx.tensor([1, 3, 2]) end

      model = SelectPercentile.fit(x, y, score_function, percentile: 60)

      assert Nx.is_nan(model.pvalues) == Nx.tensor([1, 1, 1], type: :u8)
      assert model.indices == Nx.tensor([1, 2])
    end

    test "treats NaN scores as the lowest" do
      x = Nx.broadcast(0.0, {2, 3})
      y = Nx.tensor([0, 1])
      score_function = fn _x, _y -> Nx.tensor([:nan, 1.0, 2.0]) end

      assert SelectPercentile.fit(x, y, score_function, percentile: 60).indices ==
               Nx.tensor([1, 2])
    end

    test "works with jit_apply" do
      x =
        Nx.tensor([
          [1, 0, 3, 2],
          [2, 1, 0, 0],
          [0, 4, 1, 3],
          [3, 0, 2, 1],
          [1, 5, 0, 0],
          [0, 2, 6, 2]
        ])

      y = Nx.tensor([0, 0, 1, 1, 2, 2])
      score_function = &FeatureSelection.chi2(&1, &2, num_classes: 3)

      model =
        Nx.Defn.jit_apply(&SelectPercentile.fit/4, [x, y, score_function, [percentile: 50]])

      assert_all_close(model.scores, Nx.tensor([1.14285714, 4.5, 1.5, 1.0]))
      assert_all_close(model.pvalues, Nx.tensor([0.56471812, 0.10539922, 0.47236655, 0.60653066]))
      assert model.indices == Nx.tensor([1, 2])
    end

    test "raises when x is not a matrix" do
      assert_raise ArgumentError,
                   "expected x to have shape {num_samples, num_features}, got tensor with shape: {2}",
                   fn ->
                     SelectPercentile.fit(
                       Nx.tensor([1, 2]),
                       Nx.tensor([0, 1]),
                       &FeatureSelection.chi2(&1, &2, num_classes: 2)
                     )
                   end
    end

    test "raises when percentile is not positive" do
      x = Nx.tensor([[1, 2], [3, 4]])
      y = Nx.tensor([0, 1])

      assert_raise NimbleOptions.ValidationError, fn ->
        SelectPercentile.fit(x, y, &FeatureSelection.chi2(&1, &2, num_classes: 2), percentile: 0)
      end
    end

    test "raises when percentile is greater than 100" do
      x = Nx.tensor([[1, 2], [3, 4]])
      y = Nx.tensor([0, 1])

      assert_raise ArgumentError, "expected :percentile to be at most 100, got: 150", fn ->
        SelectPercentile.fit(x, y, &FeatureSelection.chi2(&1, &2, num_classes: 2),
          percentile: 150
        )
      end
    end

    test "raises when percentile selects no features" do
      x = Nx.tensor([[1], [3]])
      y = Nx.tensor([0, 1])

      assert_raise ArgumentError,
                   "expected :percentile to select at least one of the 1 features, got: 50",
                   fn ->
                     SelectPercentile.fit(x, y, &FeatureSelection.chi2(&1, &2, num_classes: 2),
                       percentile: 50
                     )
                   end
    end
  end

  describe "transform" do
    test "keeps the selected features of new data" do
      x =
        Nx.tensor([
          [1, 0, 3, 2],
          [2, 1, 0, 0],
          [0, 4, 1, 3],
          [3, 0, 2, 1],
          [1, 5, 0, 0],
          [0, 2, 6, 2]
        ])

      y = Nx.tensor([0, 0, 1, 1, 2, 2])
      score_function = &FeatureSelection.chi2(&1, &2, num_classes: 3)
      model = SelectPercentile.fit(x, y, score_function, percentile: 50)

      assert SelectPercentile.transform(model, Nx.tensor([[9, 8, 7, 6], [5, 4, 3, 2]])) ==
               Nx.tensor([[8, 7], [4, 3]])
    end

    test "works with jit_apply" do
      x =
        Nx.tensor([
          [1, 0, 3, 2],
          [2, 1, 0, 0],
          [0, 4, 1, 3],
          [3, 0, 2, 1],
          [1, 5, 0, 0],
          [0, 2, 6, 2]
        ])

      y = Nx.tensor([0, 0, 1, 1, 2, 2])
      score_function = &FeatureSelection.chi2(&1, &2, num_classes: 3)
      model = SelectPercentile.fit(x, y, score_function, percentile: 50)

      assert Nx.Defn.jit_apply(&SelectPercentile.transform/2, [model, x]) ==
               Nx.tensor([[0, 3], [1, 0], [4, 1], [0, 2], [5, 0], [2, 6]])
    end
  end

  describe "fit_transform" do
    test "matches fit followed by transform" do
      x =
        Nx.tensor([
          [1, 0, 3, 2],
          [2, 1, 0, 0],
          [0, 4, 1, 3],
          [3, 0, 2, 1],
          [1, 5, 0, 0],
          [0, 2, 6, 2]
        ])

      y = Nx.tensor([0, 0, 1, 1, 2, 2])
      score_function = &FeatureSelection.chi2(&1, &2, num_classes: 3)

      assert SelectPercentile.fit_transform(x, y, score_function, percentile: 50) ==
               Nx.tensor([[0, 3], [1, 0], [4, 1], [0, 2], [5, 0], [2, 6]])
    end

    test "works with jit_apply" do
      x =
        Nx.tensor([
          [1, 0, 3, 2],
          [2, 1, 0, 0],
          [0, 4, 1, 3],
          [3, 0, 2, 1],
          [1, 5, 0, 0],
          [0, 2, 6, 2]
        ])

      y = Nx.tensor([0, 0, 1, 1, 2, 2])
      score_function = &FeatureSelection.chi2(&1, &2, num_classes: 3)

      assert Nx.Defn.jit_apply(&SelectPercentile.fit_transform/4, [
               x,
               y,
               score_function,
               [percentile: 50]
             ]) ==
               Nx.tensor([[0, 3], [1, 0], [4, 1], [0, 2], [5, 0], [2, 6]])
    end
  end
end
