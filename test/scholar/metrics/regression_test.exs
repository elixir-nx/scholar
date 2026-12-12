defmodule Scholar.Metrics.RegressionTest do
  use Scholar.Case, async: true

  alias Scholar.Metrics.Regression
  doctest Regression

  describe "mean_tweedie_deviance!/3" do
    test "raise when y_pred <= 0 and power < 0" do
      power = -1
      y_true = Nx.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], type: :u32)
      y_pred = Nx.tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, 0], type: :u32)

      assert_raise RuntimeError, ~r/mean Tweedie deviance/, fn ->
        Regression.mean_tweedie_deviance!(y_true, y_pred, power)
      end
    end

    test "raise when y_pred <= 0 and 1 <= power < 2" do
      power = 1
      y_true = Nx.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], type: :u32)
      y_pred = Nx.tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, 0], type: :u32)

      assert_raise RuntimeError, ~r/mean Tweedie deviance/, fn ->
        Regression.mean_tweedie_deviance!(y_true, y_pred, power)
      end
    end

    test "raise when y_pred <= 0 and power >= 2" do
      power = 2
      y_true = Nx.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], type: :u32)
      y_pred = Nx.tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, 0], type: :u32)

      assert_raise RuntimeError, ~r/mean Tweedie deviance/, fn ->
        Regression.mean_tweedie_deviance!(y_true, y_pred, power)
      end
    end

    test "raise when y_true < 0 and 1 <= power < 2" do
      power = 1
      y_true = Nx.tensor([-1, 0, 0, 0, 0, 1, 1, 1, 1, 1], type: :s32)
      y_pred = Nx.tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, 1], type: :s32)

      assert_raise RuntimeError, ~r/mean Tweedie deviance/, fn ->
        Regression.mean_tweedie_deviance!(y_true, y_pred, power)
      end
    end

    test "raise when y_true <= 0 and power >= 2" do
      power = 2
      y_true = Nx.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], type: :s32)
      y_pred = Nx.tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, 1], type: :s32)

      assert_raise RuntimeError, ~r/mean Tweedie deviance/, fn ->
        Regression.mean_tweedie_deviance!(y_true, y_pred, power)
      end
    end
  end

  describe "mean_tweedie_deviance/4" do
    # Reference values from sklearn 1.6.1 mean_tweedie_deviance.
    test "matches sklearn for power between 1 and 2" do
      y_true = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f64)
      y_pred = Nx.tensor([1.5, 1.5, 3.5, 4.5], type: :f64)

      deviance = Regression.mean_tweedie_deviance(y_true, y_pred, 1.5)
      assert_all_close(deviance, Nx.tensor(0.08778531726769745, type: :f64))
    end

    test "matches sklearn for power greater than 2" do
      y_true = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f64)
      y_pred = Nx.tensor([1.5, 1.5, 3.5, 4.5], type: :f64)

      deviance = Regression.mean_tweedie_deviance(y_true, y_pred, 3)
      assert_all_close(deviance, Nx.tensor(0.04413895187704714, type: :f64))
    end

    test "matches sklearn for negative power" do
      y_true = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f64)
      y_pred = Nx.tensor([1.5, 1.5, 3.5, 4.5], type: :f64)

      deviance = Regression.mean_tweedie_deviance(y_true, y_pred, -1)
      assert_all_close(deviance, Nx.tensor(0.6666666666666652, type: :f64))
    end

    test "deviance is non-negative and zero for perfect predictions" do
      y_true = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f64)

      for power <- [-1, 1.5, 3] do
        deviance = Regression.mean_tweedie_deviance(y_true, y_true, power)
        assert_all_close(deviance, Nx.tensor(0.0, type: :f64))
      end
    end
  end

  describe "d2_tweedie_score/3" do
    test "matches sklearn for power between 1 and 2" do
      y_true = Nx.tensor([1.0, 2.0, 3.0, 4.0], type: :f64)
      y_pred = Nx.tensor([1.5, 1.5, 3.5, 4.5], type: :f64)

      d2 = Regression.d2_tweedie_score(y_true, y_pred, 1.5)
      assert_all_close(d2, Nx.tensor(0.7538144334490452, type: :f64))
    end

    test "equal R^2 when power is 0" do
      y_true = Nx.tensor([1, 1, 1, 1, 1, 2, 2, 1, 3, 1], type: :u32)
      y_pred = Nx.tensor([2, 2, 1, 1, 2, 2, 2, 1, 3, 1], type: :u32)
      d2 = Regression.d2_tweedie_score(y_true, y_pred, 0)
      r2 = Regression.r2_score(y_true, y_pred)

      assert Nx.equal(d2, r2)
    end
  end

  describe "mean_pinball_loss/3" do
    test "mean_pinball_loss cases from sklearn" do
      # Test cases copied from sklearn:
      # https://github.com/scikit-learn/scikit-learn/blob/128e40ed593c57e8b9e57a4109928d58fa8bf359/sklearn/metrics/tests/test_regression.py#L49      

      y_true = Nx.linspace(1, 50, n: 50)
      y_pred = Nx.add(y_true, 1)
      y_pred_2 = Nx.add(y_true, -1)

      assert Regression.mean_pinball_loss(y_true, y_pred) == Nx.tensor(0.5)
      assert Regression.mean_pinball_loss(y_true, y_pred_2) == Nx.tensor(0.5)
      assert Regression.mean_pinball_loss(y_true, y_pred, alpha: 0.4) == Nx.tensor(0.6)
      assert Regression.mean_pinball_loss(y_true, y_pred_2, alpha: 0.4) == Nx.tensor(0.4)
    end

    test "mean_pinball_loss with axes" do
      y_true = Nx.tensor([[1, 0, 0, 1], [0, 1, 1, 1], [1, 1, 0, 1]])
      y_pred = Nx.tensor([[0, 0, 0, 1], [1, 0, 1, 1], [0, 0, 0, 1]])

      sample_weight =
        Nx.tensor([[0.5, 0.5, 0.5, 1.5], [1.5, 0.5, 1.5, 1.5], [1.5, 1.5, 1.5, 1.5]])

      expected_error = Nx.tensor((1 + 2 / 3) / 8)
      expected_raw_values_tensor = Nx.tensor([0.5, 0.33333333, 0.0, 0.0])
      expected_raw_values_weighted_tensor = Nx.tensor([0.5, 0.4, 0.0, 0.0])

      mpbl = Regression.mean_pinball_loss(y_true, y_pred)
      assert_all_close(mpbl, expected_error)
      ## this assertion yields false due to precision error
      mpbl =
        Regression.mean_pinball_loss(
          y_true,
          y_pred,
          alpha: 0.5
        )

      assert_all_close(mpbl, expected_error)
      mpbl = Regression.mean_pinball_loss(y_true, y_pred, alpha: 0.5, axes: [0])
      assert_all_close(mpbl, expected_raw_values_tensor)

      mpbl =
        Regression.mean_pinball_loss(y_true, y_pred,
          alpha: 0.5,
          sample_weights: sample_weight,
          axes: [0]
        )

      assert_all_close(mpbl, expected_raw_values_weighted_tensor)

      mpbl =
        Regression.mean_pinball_loss(y_true, y_pred,
          alpha: 0.5,
          sample_weights: sample_weight
        )

      # Weighted mean over all elements: 2.75 / 14
      assert_all_close(mpbl, Nx.tensor(2.75 / 14))
    end

    test "batches over the remaining axes" do
      y_true = Nx.tensor([[1.0, 2.0, 3.0, 2.5], [4.0, 5.0, 6.0, 1.0], [2.0, 7.0, 1.0, 3.0]])
      y_pred = Nx.tensor([[1.5, 1.0, 3.0, 2.0], [4.0, 5.5, 2.0, 1.5], [2.5, 6.0, 1.5, 2.0]])
      weights = Nx.tensor([[1.0, 2.0, 1.0, 1.0], [2.0, 1.0, 1.0, 3.0], [1.0, 1.0, 4.0, 1.0]])

      for {fun, weighted?} <- [
            {fn t, p, _w, opts -> Regression.mean_pinball_loss(t, p, [alpha: 0.3] ++ opts) end,
             false},
            {fn t, p, w, opts ->
               Regression.mean_pinball_loss(t, p, [sample_weights: w] ++ opts)
             end, true},
            {fn t, p, _w, opts -> Regression.d2_pinball_score(t, p, [alpha: 0.7] ++ opts) end,
             false},
            {fn t, p, _w, opts -> Regression.d2_absolute_error_score(t, p, opts) end, false}
          ] do
        w = if weighted?, do: weights, else: nil
        row = fn i -> if w, do: w[i], else: nil end

        batched = fun.(y_true, y_pred, w, axes: [1])
        per_row = Nx.stack(Enum.map(0..2, &fun.(y_true[&1], y_pred[&1], row.(&1), [])))
        assert_all_close(batched, per_row)

        transposed =
          fun.(Nx.transpose(y_true), Nx.transpose(y_pred), w && Nx.transpose(w), axes: [0])

        assert_all_close(transposed, batched)

        flattened = fun.(Nx.flatten(y_true), Nx.flatten(y_pred), w && Nx.flatten(w), [])
        assert_all_close(fun.(y_true, y_pred, w, []), flattened)
      end
    end
  end

  describe "mean_poisson_deviance/3" do
    # Reference values from scikit-learn's `mean_poisson_deviance`.
    test "matches sklearn when y_true has zeros" do
      y_true = Nx.tensor([0.0, 2.0, 5.0, 1.0])
      y_pred = Nx.tensor([0.5, 2.5, 4.0, 1.0])

      assert_all_close(Regression.mean_poisson_deviance(y_true, y_pred), 0.33471533)
      assert_all_close(Regression.d2_tweedie_score(y_true, y_pred, 1), 0.82783491)

      assert_all_close(
        Regression.mean_poisson_deviance(Nx.tensor([0, 2]), Nx.tensor([1, 2])),
        1.0
      )
    end
  end

  describe "scores of multiple outputs" do
    # Reference values from scikit-learn: `multioutput="raw_values"` for
    # `axes: [0]`, and the scores of the flattened tensors for no `:axes`.
    @y_true Nx.tensor([[1.0, 10.0], [2.0, 30.0], [4.0, 20.0], [3.0, 50.0]])
    @y_pred Nx.tensor([[1.5, 12.0], [2.0, 25.0], [3.0, 22.0], [3.5, 45.0]])

    test "r2_score" do
      assert_all_close(Regression.r2_score(@y_true, @y_pred), 0.97206573)

      assert_all_close(
        Regression.r2_score(@y_true, @y_pred, axes: [0]),
        Nx.tensor([0.7, 0.93371429])
      )

      assert_all_close(
        Regression.r2_score(Nx.transpose(@y_true), Nx.transpose(@y_pred), axes: [1]),
        Nx.tensor([0.7, 0.93371429])
      )
    end

    test "explained_variance_score" do
      assert_all_close(Regression.explained_variance_score(@y_true, @y_pred), 0.97417840)

      assert_all_close(
        Regression.explained_variance_score(@y_true, @y_pred, axes: [0]),
        Nx.tensor([0.7, 0.944])
      )

      assert_all_close(
        Regression.explained_variance_score(
          Nx.transpose(@y_true),
          Nx.transpose(@y_pred),
          axes: [1]
        ),
        Nx.tensor([0.7, 0.944])
      )
    end

    test "constant outputs" do
      y_true = Nx.tensor([[1.0, 3.0], [2.0, 3.0], [4.0, 3.0]])
      y_pred = Nx.tensor([[1.0, 3.0], [2.0, 3.0], [3.0, 4.0]])
      r2 = Regression.r2_score(y_true, y_pred, axes: [0])
      assert_all_close(r2, Nx.tensor([0.78571429, 0.0]))
    end
  end
end
