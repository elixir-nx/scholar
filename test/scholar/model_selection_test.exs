defmodule Scholar.ModelSelectionTest do
  use Scholar.Case, async: true
  alias Scholar.ModelSelection
  doctest ModelSelection

  test "k_fold_split/2 puts every sample in one test fold when n is not divisible by k" do
    folds = ModelSelection.k_fold_split(Nx.iota({11}), 3) |> Enum.to_list()

    assert Enum.map(folds, fn {_, test} -> Nx.to_flat_list(test) end) ==
             [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10]]

    for {train, test} <- folds do
      assert Enum.sort(Nx.to_flat_list(train) ++ Nx.to_flat_list(test)) == Enum.to_list(0..10)
    end
  end
end
