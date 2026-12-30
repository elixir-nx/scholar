defmodule Scholar.Interpolation.BezierSplineTest do
  use Scholar.Case, async: true
  alias Scholar.Interpolation.BezierSpline
  doctest BezierSpline

  describe "bezier spline" do
    test "fit/2" do
      x = Nx.iota({4})
      y = Nx.tensor([0, 1, 8, 1])

      model = BezierSpline.fit(x, y)

      assert_all_close(
        model.coefficients,
        Nx.tensor([
          [
            [0.0, 0.0],
            [0.3333335816860199, -0.5111109614372253],
            [0.6666669845581055, -1.0222218036651611],
            [1.0, 1.0]
          ],
          [
            [1.0, 1.0],
            [1.3333330154418945, 3.022221803665161],
            [1.6666665077209473, 7.577777862548828],
            [2.0, 8.0]
          ],
          [
            [2.0, 8.0],
            [2.3333334922790527, 8.422222137451172],
            [2.6666667461395264, 4.711111068725586],
            [3.0, 1.0]
          ]
        ])
      )

      assert model.k == Nx.stack([x, y], axis: 1)
    end

    test "input validation error cases" do
      error_message =
        "expected x to be a tensor with shape {n}, where n >= 4, got: "

      assert_raise ArgumentError, error_message <> "{2}", fn ->
        BezierSpline.fit(Nx.tensor([0.0, 1.0]), Nx.tensor([1.0, 3.0]))
      end

      assert_raise ArgumentError, error_message <> "{3}", fn ->
        BezierSpline.fit(Nx.tensor([0.0, 1.0, 2.0]), Nx.tensor([1.0, 3.0, 2.0]))
      end

      assert %Scholar.Interpolation.BezierSpline{} =
               BezierSpline.fit(Nx.tensor([0.0, 1.0, 2.0, 3.0]), Nx.tensor([1.0, 3.0, 2.0, 4.0]))

      assert_raise ArgumentError, error_message <> "{1, 1, 1}", fn ->
        BezierSpline.fit(Nx.iota({1, 1, 1}), Nx.iota({1, 1, 1}))
      end

      assert_raise ArgumentError, error_message <> "{}", fn ->
        BezierSpline.fit(Nx.iota({}), Nx.iota({}))
      end

      assert_raise ArgumentError, error_message <> "{1}", fn ->
        BezierSpline.fit(Nx.iota({1}), Nx.iota({1}))
      end

      assert_raise ArgumentError, "expected y to have shape {4}, got: {3}", fn ->
        BezierSpline.fit(Nx.iota({4}), Nx.iota({3}))
      end
    end

    test "predict/2" do
      x = Nx.iota({4})
      y = Nx.tensor([0, 1, 8, 1])

      model = BezierSpline.fit(x, y)

      assert_all_close(
        BezierSpline.predict(model, Nx.tensor([0, 1, 2, 3, -0.5, 0.5, 1.5, 2.5, 3.5]),
          max_iter: 20,
          eps: 1.0e-3
        ),
        Nx.tensor([
          0.0,
          0.98818576,
          7.9974804,
          1.0217341,
          7.3115024e-7,
          -0.45070153,
          5.100004,
          6.065663,
          -4.0382304
        ])
      )
    end

    test "small integer types do not wrap around" do
      x = [1, 2, 3, 4]
      y = [100, 14, 13, 110]
      target_x = Nx.tensor([0.5, 1.5, 2.5, 3.5])

      expected =
        Nx.tensor(x, type: :f32)
        |> BezierSpline.fit(Nx.tensor(y, type: :f32))
        |> BezierSpline.predict(target_x)

      for type <- [:u8, :s8] do
        model = BezierSpline.fit(Nx.tensor(x, type: type), Nx.tensor(y, type: type))
        assert_all_close(BezierSpline.predict(model, target_x), expected)
      end
    end

    test "predict/2 with integer targets" do
      model = BezierSpline.fit(Nx.tensor([0, 2, 4, 6]), Nx.tensor([0, 1, 8, 1]))

      for type <- [:u8, :s32, :s64] do
        assert_all_close(
          BezierSpline.predict(model, Nx.tensor([1, 2, 3, 5], type: type)),
          Nx.tensor([-0.45, 1.0, 5.1, 6.05]),
          atol: 1.0e-3
        )
      end
    end

    test "predict/2 with targets of a narrower type than the coefficients" do
      for {model_type, target_type} <- [f64: :f32, f16: :f16] do
        x = Nx.tensor([0, 2, 4, 6], type: model_type)
        y = Nx.tensor([0, 1, 8, 1], type: model_type)
        model = BezierSpline.fit(x, y)
        result = BezierSpline.predict(model, Nx.tensor([1, 2, 3, 5], type: target_type))

        assert Nx.type(result) == Nx.type(model.coefficients)
        assert_all_close(result, Nx.tensor([-0.45, 1.0, 5.1, 6.05]), atol: 1.0e-3)
      end
    end
  end
end
