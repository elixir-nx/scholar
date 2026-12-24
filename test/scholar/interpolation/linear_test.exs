defmodule Scholar.Interpolation.LinearTest do
  use Scholar.Case, async: true
  alias Scholar.Interpolation.Linear
  doctest Linear

  describe "linear" do
    test "fit/2" do
      x = Nx.iota({4})
      y = Nx.tensor([0, 0, 1, 5])

      model = Linear.fit(x, y)

      assert model.coefficients ==
               Nx.tensor([
                 [0.0, 0.0],
                 [1.0, -1.0],
                 [4.0, -7.0]
               ])
    end

    test "input validation error cases" do
      assert_raise ArgumentError,
                   "expected x to be a tensor with shape {n}, where n > 1, got: {1, 1, 1}",
                   fn ->
                     Linear.fit(Nx.iota({1, 1, 1}), Nx.iota({1, 1, 1}))
                   end

      assert_raise ArgumentError,
                   "expected x to be a tensor with shape {n}, where n > 1, got: {}",
                   fn ->
                     Linear.fit(Nx.iota({}), Nx.iota({}))
                   end

      assert_raise ArgumentError,
                   "expected x to be a tensor with shape {n}, where n > 1, got: {1}",
                   fn ->
                     Linear.fit(Nx.iota({1}), Nx.iota({1}))
                   end

      assert_raise ArgumentError, "expected y to have shape {4}, got: {3}", fn ->
        Linear.fit(Nx.iota({4}), Nx.iota({3}))
      end
    end

    test "predict/2" do
      x = Nx.iota({4})
      y = Nx.tensor([0, 0, 1, 5])

      model = Linear.fit(x, y)

      assert Linear.predict(model, Nx.tensor([[[-0.5], [0.5], [1.5], [2.5], [3.5]]])) ==
               Nx.tensor([[[0.0], [0.0], [0.5], [3], [7]]])
    end

    test "predict/2 with unsorted target_x" do
      # `predict/2` sorts `target_x` internally, so the results have to be mapped back
      # to the order they came in.
      x = Nx.tensor([1.0, 2.0, 3.0])
      y = Nx.tensor([10.0, 20.0, 30.0])

      model = Linear.fit(x, y)

      assert Linear.predict(model, Nx.tensor([3.0, 1.0, 2.0])) ==
               Nx.tensor([30.0, 10.0, 20.0])
    end

    test "predict/2 with unsorted target_x outside the training bounds" do
      x = Nx.tensor([1.0, 2.0, 3.0])
      y = Nx.tensor([10.0, 20.0, 30.0])

      model = Linear.fit(x, y)
      target_x = Nx.tensor([3.0, 0.0, 2.0, 5.0, 1.0])

      assert Linear.predict(model, target_x, left: -1.0, right: 99.0) ==
               Nx.tensor([30.0, -1.0, 20.0, 99.0, 10.0])
    end

    test "with different types" do
      x_s = Nx.tensor([1, 2, 3], type: :u64)
      y_s = Nx.tensor([1.0, 2.0, 3.0], type: :f64)
      target = Nx.tensor([1, 2], type: :u64)

      assert x_s
             |> Scholar.Interpolation.Linear.fit(y_s)
             |> Scholar.Interpolation.Linear.predict(target) ==
               Nx.tensor([1.0, 2.0], type: :f64)
    end

    test "small integer types do not wrap around" do
      # Reference values taken from SciPy
      target_x = Nx.tensor([0.5, 1.5, 2.5, 3.5])

      for type <- [:u8, :s8] do
        x = Nx.tensor([1, 2, 3, 4], type: type)
        y = Nx.tensor([100, 14, 13, 110], type: type)

        assert_all_close(
          x |> Linear.fit(y) |> Linear.predict(target_x),
          Nx.tensor([143.0, 57.0, 13.5, 61.5]),
          atol: 1.0e-4
        )
      end

      # the differences do not fit in the type of the inputs
      x = Nx.tensor([-100, 0, 100], type: :s8)
      y = Nx.tensor([-100, 100, -100], type: :s8)

      assert_all_close(
        x |> Linear.fit(y) |> Linear.predict(Nx.tensor([-50, 0, 50], type: :s8)),
        Nx.tensor([0.0, 100.0, 0.0])
      )
    end
  end
end
