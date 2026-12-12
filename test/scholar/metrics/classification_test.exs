defmodule Scholar.Metrics.ClassificationTest do
  use Scholar.Case, async: true

  alias Scholar.Metrics.Classification
  doctest Classification

  test "confusion_matrix - sample weights as a tensor match the same weights as a list" do
    y_true = Nx.tensor([0, 0, 1, 1], type: :u32)
    y_pred = Nx.tensor([0, 1, 1, 1], type: :u32)

    from_list =
      Classification.confusion_matrix(y_true, y_pred,
        num_classes: 2,
        sample_weights: [1, 2, 1, 1]
      )

    from_tensor =
      Classification.confusion_matrix(y_true, y_pred,
        num_classes: 2,
        sample_weights: Nx.tensor([1, 2, 1, 1])
      )

    assert from_tensor == from_list
  end

  test "confusion_matrix - a scalar sample weight applies to every sample" do
    y_true = Nx.tensor([0, 0, 1, 1], type: :u32)
    y_pred = Nx.tensor([0, 1, 1, 1], type: :u32)

    weighted =
      Classification.confusion_matrix(y_true, y_pred,
        num_classes: 2,
        sample_weights: Nx.tensor(2)
      )

    unweighted = Classification.confusion_matrix(y_true, y_pred, num_classes: 2)

    assert_all_close(weighted, Nx.multiply(unweighted, 2))
  end

  test "roc_curve - y_score with repeated elements" do
    y_score = Nx.tensor([0.1, 0.1, 0.2, 0.2, 0.3, 0.3])
    y_true = Nx.tensor([0, 0, 1, 1, 1, 1])
    distinct_value_indices = Classification.distinct_value_indices(y_score)

    {fpr, tpr, thresholds} = Classification.roc_curve(y_true, y_score, distinct_value_indices)
    assert_all_close(fpr, Nx.tensor([0.0, 0.0, 0.0, 1.0]))
    assert_all_close(tpr, Nx.tensor([0.0, 0.5, 1.0, 1.0]))
    assert_all_close(thresholds, Nx.tensor([1.3, 0.3, 0.2, 0.1]))
  end

  describe "axes option" do
    setup do
      y_true = Nx.tensor([[1, 0, 1], [0, 0, 1]], type: :u32)
      y_pred = Nx.tensor([[1, 0, 0], [1, 0, 1]], type: :u32)
      %{y_true: y_true, y_pred: y_pred}
    end

    test "accuracy computes per-axis values", %{y_true: y_true, y_pred: y_pred} do
      assert_all_close(
        Classification.accuracy(y_true, y_pred, axes: [1]),
        Nx.tensor([0.6666667, 0.6666667])
      )

      assert_all_close(
        Classification.accuracy(y_true, y_pred, axes: [1], normalize: false),
        Nx.tensor([2, 2])
      )
    end

    test "zero_one_loss computes per-axis values", %{y_true: y_true, y_pred: y_pred} do
      assert_all_close(
        Classification.zero_one_loss(y_true, y_pred, axes: [1]),
        Nx.tensor([0.33333334, 0.33333334])
      )

      assert_all_close(
        Classification.zero_one_loss(y_true, y_pred, axes: [1], normalize: false),
        Nx.tensor([1, 1])
      )
    end

    test "binary metrics compute per-axis values", %{y_true: y_true, y_pred: y_pred} do
      assert_all_close(
        Classification.binary_precision(y_true, y_pred, axes: [1]),
        Nx.tensor([1.0, 0.5])
      )

      assert_all_close(
        Classification.binary_recall(y_true, y_pred, axes: [1]),
        Nx.tensor([0.5, 1.0])
      )

      assert_all_close(
        Classification.binary_sensitivity(y_true, y_pred, axes: [1]),
        Nx.tensor([0.5, 1.0])
      )

      assert_all_close(
        Classification.binary_specificity(y_true, y_pred, axes: [1]),
        Nx.tensor([1.0, 0.5])
      )
    end
  end

  describe "batching with :axes" do
    # Every row of the batched result must match the metric computed on that row alone.
    @y_true Nx.tensor([[0, 1, 2, 2, 1, 0], [1, 1, 0, 2, 2, 2], [2, 0, 1, 1, 0, 1]], type: :u32)
    @y_pred Nx.tensor([[0, 2, 2, 1, 1, 0], [1, 0, 0, 2, 1, 2], [0, 0, 1, 2, 2, 1]], type: :u32)
    @y_true_binary Nx.tensor([[1, 0, 1, 1, 0, 0], [0, 0, 1, 1, 1, 0], [1, 1, 0, 0, 1, 0]])
    @y_pred_binary Nx.tensor([[1, 1, 1, 0, 0, 0], [1, 0, 0, 1, 1, 1], [0, 0, 1, 1, 0, 1]])

    defp assert_batched(fun, y_true, y_pred) do
      batched = fun.(y_true, y_pred, axes: [1])
      unbatched = Enum.map(0..(Nx.axis_size(y_true, 0) - 1), &fun.(y_true[&1], y_pred[&1], []))
      assert_all_close(batched, Nx.stack(unbatched))

      # Reducing over axis 0 of the transposed inputs gives the same result
      transposed = fun.(Nx.transpose(y_true), Nx.transpose(y_pred), axes: [0])
      assert_all_close(transposed, batched)

      # Without :axes the metric is computed over all elements
      assert_all_close(
        fun.(y_true, y_pred, []),
        fun.(Nx.flatten(y_true), Nx.flatten(y_pred), [])
      )
    end

    test "binary metrics" do
      for fun <- [
            &Classification.accuracy/3,
            &Classification.zero_one_loss/3,
            &Classification.binary_precision/3,
            &Classification.binary_recall/3,
            &Classification.binary_sensitivity/3,
            &Classification.binary_specificity/3,
            &Classification.mcc/3
          ] do
        assert_batched(fun, @y_true_binary, @y_pred_binary)
      end
    end

    test "confusion matrix based metrics" do
      for fun <- [
            &Classification.confusion_matrix/3,
            &Classification.precision/3,
            &Classification.recall/3,
            &Classification.sensitivity/3,
            &Classification.specificity/3,
            &Classification.f1_score/3,
            &Classification.balanced_accuracy_score/3,
            &Classification.cohen_kappa_score/3
          ] do
        assert_batched(&fun.(&1, &2, [num_classes: 3] ++ &3), @y_true, @y_pred)
      end

      for normalize <- [true, :predicted, :all] do
        opts = [num_classes: 3, normalize: normalize]
        assert_batched(&Classification.confusion_matrix(&1, &2, opts ++ &3), @y_true, @y_pred)
      end

      for average <- [:none, :micro, :macro, :weighted] do
        opts = [num_classes: 3, average: average]
        assert_batched(&Classification.f1_score(&1, &2, opts ++ &3), @y_true, @y_pred)

        assert_batched(
          &Classification.fbeta_score(&1, &2, Nx.tensor(2), opts ++ &3),
          @y_true,
          @y_pred
        )
      end

      assert_batched(
        &Classification.cohen_kappa_score(
          &1,
          &2,
          [num_classes: 3, weighting_type: :quadratic] ++ &3
        ),
        @y_true,
        @y_pred
      )
    end

    test "precision_recall_fscore_support" do
      {precision, recall, fscore, support} =
        Classification.precision_recall_fscore_support(@y_true, @y_pred,
          num_classes: 3,
          axes: [1]
        )

      for i <- 0..2 do
        {p, r, f, s} =
          Classification.precision_recall_fscore_support(@y_true[i], @y_pred[i], num_classes: 3)

        assert_all_close(precision[i], p)
        assert_all_close(recall[i], r)
        assert_all_close(fscore[i], f)
        assert support[i] == s
      end
    end

    test "sample weights with the same shape as the targets" do
      weights = Nx.tensor([[1, 2, 1, 1, 3, 1], [2, 2, 1, 1, 1, 1], [1, 1, 1, 4, 1, 1]])

      for fun <- [
            &Classification.confusion_matrix(&1, &2, [num_classes: 3, sample_weights: &3] ++ &4),
            &Classification.balanced_accuracy_score(
              &1,
              &2,
              [num_classes: 3, sample_weights: &3] ++ &4
            ),
            &Classification.cohen_kappa_score(&1, &2, [num_classes: 3, weights: &3] ++ &4),
            &Classification.brier_score_loss(
              Nx.remainder(&1, 2),
              Nx.divide(&2, 2),
              [sample_weights: &3] ++ &4
            )
          ] do
        batched = fun.(@y_true, @y_pred, weights, axes: [1])

        for i <- 0..2 do
          assert_all_close(batched[i], fun.(@y_true[i], @y_pred[i], weights[i], []))
        end
      end

      assert_raise ArgumentError, ~r/same shape as the targets/, fn ->
        Classification.confusion_matrix(@y_true, @y_pred,
          num_classes: 3,
          sample_weights: Nx.tensor([1, 2, 3])
        )
      end
    end

    test "probability based metrics" do
      y_prob = Nx.tensor([[0.9, 0.2, 0.7, 0.4], [0.1, 0.6, 0.8, 0.3]])
      y_true = Nx.tensor([[1, 0, 1, 1], [0, 1, 0, 0]])
      assert_batched(&Classification.brier_score_loss/3, y_true, y_prob)

      y_true = Nx.tensor([[0, 2, 1], [1, 1, 0]])

      y_prob =
        Nx.tensor([
          [[0.7, 0.2, 0.1], [0.1, 0.3, 0.6], [0.2, 0.5, 0.3]],
          [[0.3, 0.4, 0.3], [0.1, 0.8, 0.1], [0.4, 0.4, 0.2]]
        ])

      for fun <- [
            &Classification.log_loss(&1, &2, [num_classes: 3] ++ &3),
            &Classification.log_loss(&1, &2, [num_classes: 3, normalize: false] ++ &3),
            &Classification.top_k_accuracy_score(&1, &2, [num_classes: 3, k: 1] ++ &3),
            &Classification.top_k_accuracy_score(&1, &2, [num_classes: 3, k: 2] ++ &3)
          ] do
        batched = fun.(y_true, y_prob, axes: [1])
        unbatched = Nx.stack([fun.(y_true[0], y_prob[0], []), fun.(y_true[1], y_prob[1], [])])
        assert_all_close(batched, unbatched)
      end
    end

    test "multiple batch axes" do
      y_true = Nx.reshape(@y_true, {3, 2, 3})
      y_pred = Nx.reshape(@y_pred, {3, 2, 3})

      cm = Classification.confusion_matrix(y_true, y_pred, num_classes: 3, axes: [2])
      assert Nx.shape(cm) == {3, 2, 3, 3}

      assert cm[[1, 0]] ==
               Classification.confusion_matrix(y_true[[1, 0]], y_pred[[1, 0]], num_classes: 3)

      cm = Classification.confusion_matrix(y_true, y_pred, num_classes: 3, axes: [1, 2])
      assert Nx.shape(cm) == {3, 3, 3}
      assert cm == Classification.confusion_matrix(@y_true, @y_pred, num_classes: 3, axes: [1])
    end

    test "works with jit_apply" do
      fun = &Classification.f1_score(&1, &2, num_classes: 3, average: :macro, axes: [1])

      assert_all_close(
        Nx.Defn.jit_apply(fun, [@y_true, @y_pred]),
        fun.(@y_true, @y_pred)
      )

      fun = &Classification.mcc(&1, &2, axes: [1])

      assert_all_close(
        Nx.Defn.jit_apply(fun, [@y_true_binary, @y_pred_binary]),
        fun.(@y_true_binary, @y_pred_binary)
      )
    end

    test "curve metrics require rank-1 inputs" do
      y_true = Nx.tensor([[0, 1], [1, 0]])
      y_score = Nx.tensor([[0.1, 0.9], [0.8, 0.3]])

      assert_raise ArgumentError, fn ->
        Classification.roc_curve(y_true, y_score, Nx.tensor([0]))
      end
    end
  end

  describe "mcc/3" do
    test "computes negative correlations" do
      y_true = Nx.tensor([1, 1, 0, 0, 1])
      y_pred = Nx.tensor([0, 1, 1, 0, 0])
      assert_all_close(Classification.mcc(y_true, y_pred), Nx.tensor(-1 / 6))
    end
  end

  describe "fbeta_score" do
    test "equals recall when beta is infinity" do
      beta = Nx.tensor(:infinity)
      y_true = Nx.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], type: :u32)
      y_pred = Nx.tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, 1], type: :u32)
      fbeta_scores = Classification.fbeta_score(y_true, y_pred, beta, num_classes: 2)

      assert_all_close(fbeta_scores, Classification.recall(y_true, y_pred, num_classes: 2))
    end

    test "equals precision when beta is 0" do
      beta = 0
      y_true = Nx.tensor([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], type: :u32)
      y_pred = Nx.tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, 1], type: :u32)
      fbeta_scores = Classification.fbeta_score(y_true, y_pred, beta, num_classes: 2)

      assert_all_close(fbeta_scores, Classification.precision(y_true, y_pred, num_classes: 2))
    end
  end

  describe "mcc/2" do
    test "returns 1 for perfect predictions" do
      y_true = Nx.tensor([1, 0, 1, 0, 1])
      y_pred = Nx.tensor([1, 0, 1, 0, 1])
      assert Classification.mcc(y_true, y_pred) == Nx.tensor(1.0, type: :f32)
    end

    test "returns -1 for completely wrong predictions" do
      y_true = Nx.tensor([1, 0, 1, 0, 1])
      y_pred = Nx.tensor([0, 1, 0, 1, 0])
      assert Classification.mcc(y_true, y_pred) == Nx.tensor(-1.0, type: :f32)
    end

    test "returns 0 when all predictions are positive" do
      y_true = Nx.tensor([1, 0, 1, 0, 1])
      y_pred = Nx.tensor([1, 1, 1, 1, 1])
      assert Classification.mcc(y_true, y_pred) == Nx.tensor(0.0, type: :f32)
    end

    test "returns 0 when all predictions are negative" do
      y_true = Nx.tensor([1, 0, 1, 0, 1])
      y_pred = Nx.tensor([0, 0, 0, 0, 0])
      assert Classification.mcc(y_true, y_pred) == Nx.tensor(0.0, type: :f32)
    end

    test "computes MCC for generic case" do
      y_true = Nx.tensor([1, 0, 1, 0, 1])
      y_pred = Nx.tensor([1, 0, 1, 1, 1])
      assert Classification.mcc(y_true, y_pred) == Nx.tensor(0.6123723983764648, type: :f32)
    end

    test "returns 0 when TP, TN, FP, and FN are all 0" do
      y_true = Nx.tensor([0, 0, 0, 0, 0])
      y_pred = Nx.tensor([0, 0, 0, 0, 0])
      assert Classification.mcc(y_true, y_pred) == Nx.tensor(0.0, type: :f32)
    end
  end
end
