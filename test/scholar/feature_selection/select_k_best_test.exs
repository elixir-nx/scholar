defmodule Scholar.FeatureSelection.SelectKBestTest do
  use Scholar.Case, async: true
  alias Scholar.FeatureSelection
  alias Scholar.FeatureSelection.SelectKBest
  doctest SelectKBest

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

      model = SelectKBest.fit(x, y, &FeatureSelection.chi2(&1, &2, num_classes: 3), k: 2)

      assert_all_close(model.scores, Nx.tensor([1.14285714, 4.5, 1.5, 1.0]))
      assert_all_close(model.pvalues, Nx.tensor([0.56471812, 0.10539922, 0.47236655, 0.60653066]))
      assert model.indices == Nx.tensor([1, 2])
    end

    test "matches scikit-learn with f_classif" do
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

      model = SelectKBest.fit(x, y, &FeatureSelection.f_classif(&1, &2, num_classes: 3), k: 2)

      assert_all_close(model.scores, Nx.tensor([0.36363636, 1.03846154, 0.19565217, 0.33333333]))
      assert_all_close(model.pvalues, Nx.tensor([0.72209631, 0.45423543, 0.8320161, 0.7400733]))
      assert model.indices == Nx.tensor([0, 1])
    end

    test "matches scikit-learn with f_regression" do
      x =
        Nx.tensor([
          [1, 0, 3, 2],
          [2, 1, 0, 0],
          [0, 4, 1, 3],
          [3, 0, 2, 1],
          [1, 5, 0, 0],
          [0, 2, 6, 2]
        ])

      y = Nx.tensor([1.5, 2.0, 0.5, 3.5, 1.0, 0.0])

      model = SelectKBest.fit(x, y, &FeatureSelection.f_regression/2, k: 2)

      assert_all_close(model.scores, Nx.tensor([80.27777778, 2.4246251, 0.57007126, 0.97859327]))

      assert_all_close(
        model.pvalues,
        Nx.tensor([8.58476899e-4, 0.19443387, 0.49224969, 0.37854594])
      )

      assert model.indices == Nx.tensor([0, 1])
    end

    test "selects the features with the highest indices on ties" do
      x = Nx.broadcast(0.0, {2, 4})
      y = Nx.tensor([0, 1])
      score_function = fn _x, _y -> Nx.tensor([1.0, 3.0, 3.0, 2.0]) end

      assert SelectKBest.fit(x, y, score_function, k: 2).indices == Nx.tensor([1, 2])
      assert SelectKBest.fit(x, y, score_function, k: 1).indices == Nx.tensor([2])

      score_function = fn _x, _y -> Nx.tensor([3.0, 3.0, 3.0, 3.0]) end
      assert SelectKBest.fit(x, y, score_function, k: 2).indices == Nx.tensor([2, 3])
    end

    test "gives NaN p-values when the score function returns only the scores" do
      x = Nx.broadcast(0.0, {2, 3})
      y = Nx.tensor([0, 1])
      score_function = fn _x, _y -> Nx.tensor([1, 3, 2]) end

      model = SelectKBest.fit(x, y, score_function, k: 2)

      assert Nx.is_nan(model.pvalues) == Nx.tensor([1, 1, 1], type: :u8)
      assert model.indices == Nx.tensor([1, 2])
    end

    test "treats NaN scores as the lowest" do
      x = Nx.broadcast(0.0, {2, 3})
      y = Nx.tensor([0, 1])

      score_function = fn _x, _y -> Nx.tensor([:nan, 1.0, 2.0]) end
      assert SelectKBest.fit(x, y, score_function, k: 2).indices == Nx.tensor([1, 2])

      score_function = fn _x, _y -> Nx.tensor([:nan, :nan, 1.0]) end
      assert SelectKBest.fit(x, y, score_function, k: 2).indices == Nx.tensor([1, 2])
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

      model = Nx.Defn.jit_apply(&SelectKBest.fit/4, [x, y, score_function, [k: 2]])

      assert_all_close(model.scores, Nx.tensor([1.14285714, 4.5, 1.5, 1.0]))
      assert_all_close(model.pvalues, Nx.tensor([0.56471812, 0.10539922, 0.47236655, 0.60653066]))
      assert model.indices == Nx.tensor([1, 2])
    end

    test "raises when x is not a matrix" do
      assert_raise ArgumentError,
                   "expected x to have shape {num_samples, num_features}, got tensor with shape: {2}",
                   fn ->
                     SelectKBest.fit(
                       Nx.tensor([1, 2]),
                       Nx.tensor([0, 1]),
                       &FeatureSelection.chi2(&1, &2, num_classes: 2),
                       k: 1
                     )
                   end
    end

    test "raises when k is greater than the number of features" do
      x = Nx.tensor([[1, 2], [3, 4]])
      y = Nx.tensor([0, 1])

      assert_raise ArgumentError,
                   "expected :k to be at most the number of features (2), got: 3",
                   fn ->
                     SelectKBest.fit(x, y, &FeatureSelection.chi2(&1, &2, num_classes: 2), k: 3)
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
      model = SelectKBest.fit(x, y, &FeatureSelection.chi2(&1, &2, num_classes: 3), k: 2)

      assert SelectKBest.transform(model, Nx.tensor([[9, 8, 7, 6], [5, 4, 3, 2]])) ==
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
      model = SelectKBest.fit(x, y, &FeatureSelection.chi2(&1, &2, num_classes: 3), k: 2)

      assert Nx.Defn.jit_apply(&SelectKBest.transform/2, [model, x]) ==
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

      assert SelectKBest.fit_transform(x, y, score_function, k: 2) ==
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

      assert Nx.Defn.jit_apply(&SelectKBest.fit_transform/4, [x, y, score_function, [k: 2]]) ==
               Nx.tensor([[0, 3], [1, 0], [4, 1], [0, 2], [5, 0], [2, 6]])
    end
  end
end
