defmodule Scholar.Preprocessing.NormalizerTest do
  use Scholar.Case, async: true
  alias Scholar.Preprocessing.Normalizer

  doctest Normalizer

  describe "fit_transform" do
    test "accepts negative axes" do
      t = Nx.tensor([[3, 4], [0, 0]])

      assert Normalizer.fit_transform(t, axes: [-1]) ==
               Normalizer.fit_transform(t, axes: [1])
    end

    test "accepts named axes" do
      t = Nx.tensor([[3, 4], [0, 0]], names: [:rows, :cols])

      assert_all_close(
        Normalizer.fit_transform(t, axes: [:cols]),
        Nx.tensor([[0.6, 0.8], [0.0, 0.0]])
      )
    end
  end
end
