defmodule Scholar.Preprocessing.OrdinalEncoderTest do
  use Scholar.Case, async: true
  alias Scholar.Preprocessing.OrdinalEncoder

  doctest OrdinalEncoder

  describe "fit_transform" do
    test "encodes a single element tensor" do
      assert OrdinalEncoder.fit_transform(Nx.tensor([7])) == Nx.tensor([0], type: :u64)
    end
  end
end
