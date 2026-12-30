defmodule Scholar.ModelSelectionTest do
  use Scholar.Case, async: true
  alias Scholar.ModelSelection
  doctest ModelSelection

  test "k_fold_split/2 puts every sample in one test fold when n is not divisible by k" do
    [{train0, test0}, {train1, test1}, {train2, test2}] =
      ModelSelection.k_fold_split(Nx.iota({11}), 3) |> Enum.to_list()

    assert test0 == Nx.tensor([0, 1, 2, 3])
    assert train0 == Nx.tensor([4, 5, 6, 7, 8, 9, 10])
    assert test1 == Nx.tensor([4, 5, 6, 7])
    assert train1 == Nx.tensor([0, 1, 2, 3, 8, 9, 10])
    assert test2 == Nx.tensor([8, 9, 10])
    assert train2 == Nx.tensor([0, 1, 2, 3, 4, 5, 6, 7])
  end
end
