defmodule Scholar.FeatureSelectionTest do
  use Scholar.Case, async: true
  alias Scholar.FeatureSelection
  doctest FeatureSelection

  describe "chi2" do
    test "matches scikit-learn with multiple classes" do
      x = Nx.tensor([[1, 0, 3], [2, 1, 0], [0, 4, 1], [3, 0, 2], [1, 5, 0], [0, 2, 6]])
      y = Nx.tensor([0, 0, 1, 1, 2, 2])

      scores = FeatureSelection.chi2(x, y, num_classes: 3)

      assert_all_close(scores, Nx.tensor([1.14285714, 4.5, 1.5]))
    end

    test "f64 input keeps f64 precision" do
      x =
        Nx.tensor([[1, 0, 3], [2, 1, 0], [0, 4, 1], [3, 0, 2], [1, 5, 0], [0, 2, 6]], type: :f64)

      y = Nx.tensor([0, 0, 1, 1, 2, 2])

      scores = FeatureSelection.chi2(x, y, num_classes: 3)

      assert_all_close(
        scores,
        Nx.tensor([1.1428571428571428, 4.5, 1.5], type: :f64),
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

      scores = Nx.Defn.jit_apply(&FeatureSelection.chi2/3, [x, y, [num_classes: 2]])

      assert_all_close(scores, Nx.tensor([7.5, 0.0]))
    end

    test "raises without num_classes" do
      x = Nx.tensor([[1, 2], [3, 4]])
      y = Nx.tensor([0, 1])

      assert_raise NimbleOptions.ValidationError, fn ->
        FeatureSelection.chi2(x, y)
      end
    end
  end
end
