defmodule Scholar.Metrics.DistanceTest do
  use Scholar.Case, async: true
  alias Scholar.Metrics.Distance
  doctest Distance

  defp x do
    Nx.tensor([
      -0.165435329079628,
      -1.0515050888061523,
      1.8801462650299072,
      0.2381746470928192,
      0.6978269219398499,
      0.025831177830696106,
      0.11569870263338089,
      -0.6905220150947571,
      -0.9335482120513916,
      -0.025539811700582504
    ])
  end

  defp y do
    Nx.tensor([
      0.5898482203483582,
      -0.5769372582435608,
      1.43277108669281,
      -0.024414867162704468,
      -1.3458243608474731,
      1.669877052307129,
      0.6263275742530823,
      0.8154261708259583,
      0.06888432800769806,
      0.022759810090065002
    ])
  end

  test "euclidean matches scipy" do
    assert_all_close(Distance.euclidean(x(), y()), Nx.tensor(3.388213202573845))
  end

  test "squared euclidean matches scipy" do
    assert_all_close(Distance.squared_euclidean(x(), y()), Nx.tensor(11.479988706095714))
  end

  test "manhattan matches scipy" do
    assert_all_close(Distance.manhattan(x(), y()), Nx.tensor(8.694822449237108))
  end

  test "chebyshev matches scipy" do
    assert_all_close(Distance.chebyshev(x(), y()), Nx.tensor(2.043651282787323))
  end

  test "minkowski matches scipy" do
    assert_all_close(Distance.minkowski(x(), y()), Nx.tensor(3.388213202573845))
  end

  test "minkowski with p set to :infinity matches chebyshev" do
    assert_all_close(Distance.minkowski(x(), y(), p: :infinity), Nx.tensor(2.043651282787323))
  end

  test "cosine matches scipy" do
    assert_all_close(Distance.cosine(x(), y()), Nx.tensor(0.7650632810164779))
  end

  test "cosine of two zero vectors" do
    zero = Nx.tensor([0.0, 0.0, 0.0])

    assert_all_close(Distance.cosine(zero, zero), Nx.tensor(0.0))
  end

  test "cosine with one zero vector" do
    zero = Nx.tensor([0.0, 0.0, 0.0])

    assert_all_close(Distance.cosine(zero, Nx.tensor([1.0, 2.0, 3.0])), Nx.tensor(1.0))
    assert_all_close(Distance.cosine(Nx.tensor([1.0, 2.0, 3.0]), zero), Nx.tensor(1.0))
  end

  test "cosine with zero vectors along an axis" do
    x = Nx.tensor([[1, 2, 3], [0, 0, 0], [5, 2, 4]])
    y = Nx.tensor([[1, 5, 2], [0, 0, 0], [0, 0, 0]])
    expected = Nx.tensor([0.17048502, 0.0, 1.0])

    assert_all_close(Distance.cosine(x, y, axes: [1]), expected)
  end

  test "hamming matches scipy" do
    assert Distance.hamming(Nx.tensor([1, 0, 0]), Nx.tensor([0, 1, 0])) ==
             Nx.tensor(0.6666666865348816)

    assert Distance.hamming(Nx.tensor([1, 0, 0]), Nx.tensor([1, 1, 0])) ==
             Nx.tensor(0.3333333432674408)

    assert Distance.hamming(Nx.tensor([1, 0, 0]), Nx.tensor([2, 0, 0])) ==
             Nx.tensor(0.3333333432674408)

    assert Distance.hamming(Nx.tensor([1, 0, 0]), Nx.tensor([3, 0, 0])) ==
             Nx.tensor(0.3333333432674408)
  end

  describe "pairwise_squared_euclidean precision" do
    test "large-magnitude f32 coordinates do not catastrophically cancel" do
      x = Nx.tensor([[100_000.0, 100_000.0]], type: :f32)
      y = Nx.tensor([[100_000.0, 100_000.1]], type: :f32)

      assert_all_close(Distance.pairwise_squared_euclidean(x, y), Nx.tensor([[0.01]]),
        atol: 1.0e-3
      )
    end

    test "very large f64 coordinates do not overflow" do
      x = Nx.tensor([[1.0e200, 0.0]], type: :f64)
      y = Nx.tensor([[1.0e200, 1.0]], type: :f64)

      assert_all_close(Distance.pairwise_squared_euclidean(x, y), Nx.tensor([[1.0]]))
    end

    test "a non-finite sentinel row does not poison the other rows" do
      # A row that is entirely :infinity (as Scholar.Cluster.AffinityPropagation
      # uses as a placeholder for not-yet-selected exemplars) can only ever
      # produce :infinity or NaN against it, never a small/wrong finite value
      # that could win an argmin. Callers already normalize NaN to :infinity
      # (see AffinityPropagation.predict/2), so that normalized result must
      # always be :infinity.
      x = Nx.tensor([[1.0, 2.0], [3.0, 4.0]])
      y = Nx.tensor([[:infinity, :infinity], [1.0, 2.0]])

      result = Distance.pairwise_squared_euclidean(x, y)
      normalized = Nx.select(Nx.is_nan(result), Nx.Constants.infinity(Nx.type(result)), result)

      assert_all_close(result[[.., 1]], Nx.tensor([0.0, 8.0]))
      assert Nx.to_number(Nx.all(Nx.is_infinity(normalized[[.., 0]]))) == 1
    end

    test "a non-finite sentinel row does not poison the other rows (single-argument form)" do
      x = Nx.tensor([[:infinity, :infinity], [1.0, 2.0], [3.0, 4.0]])

      result = Distance.pairwise_squared_euclidean(x)
      normalized = Nx.select(Nx.is_nan(result), Nx.Constants.infinity(Nx.type(result)), result)

      assert_all_close(result[[1..2, 1..2]], Nx.tensor([[0.0, 8.0], [8.0, 0.0]]))
      assert Nx.to_number(Nx.all(Nx.is_infinity(normalized[[0, 1..2]]))) == 1
    end

    test "integer input stays exact and integer-typed" do
      x = Nx.tensor([[1, 2, 5], [3, 4, 3]])
      y = Nx.tensor([[8, 3, 1], [2, 5, 2]])

      result = Distance.pairwise_squared_euclidean(x, y)

      assert Nx.type(result) == {:s, 32}
      assert result == Nx.tensor([[66, 19], [30, 3]])
    end

    test "works with jit_apply" do
      x = Nx.tensor([[100_000.0, 100_000.0]], type: :f32)
      y = Nx.tensor([[100_000.0, 100_000.1]], type: :f32)

      jit_result = Nx.Defn.jit_apply(&Distance.pairwise_squared_euclidean/2, [x, y])
      assert_all_close(jit_result, Distance.pairwise_squared_euclidean(x, y))
    end
  end

  describe "narrow and unsigned integer inputs" do
    test "pairwise distances match scipy" do
      x = Nx.tensor([[0, 255, 7], [200, 3, 128], [17, 128, 255]], type: :u8)
      y = Nx.tensor([[255, 0, 0], [1, 254, 100]], type: :u8)

      assert_all_close(
        Distance.pairwise_euclidean(x, y),
        Nx.tensor([
          [360.6923897173324, 93.01075206662937],
          [139.34848402476433, 321.5369341148852],
          [371.5548411742202, 200.39211561336438]
        ])
      )

      assert_all_close(
        Distance.pairwise_euclidean(x),
        Nx.tensor([
          [0.0, 343.72227160892555, 279.1451235468748],
          [343.72227160892555, 0.0, 255.42709331627293],
          [279.1451235468748, 255.42709331627293, 0.0]
        ])
      )

      assert_all_close(
        Distance.pairwise_squared_euclidean(x, y),
        Nx.tensor([[130_099, 8651], [19418, 103_386], [138_053, 40157]])
      )

      assert_all_close(
        Distance.pairwise_squared_euclidean(x),
        Nx.tensor([[0, 118_145, 77922], [118_145, 0, 65243], [77922, 65243, 0]])
      )

      assert_all_close(
        Distance.pairwise_minkowski(x, y, p: 1),
        Nx.tensor([[517.0, 95.0], [186.0, 478.0], [621.0, 297.0]])
      )

      assert_all_close(
        Distance.pairwise_minkowski(x, y, p: 3),
        Nx.tensor([
          [321.2809753777619, 93.00007708013804],
          [131.29966555771284, 287.3068222134021],
          [318.00780211069815, 178.9272302855582]
        ])
      )
    end

    test "distances match scipy" do
      x = Nx.tensor([0, 255, 7, 200], type: :u8)
      y = Nx.tensor([255, 0, 1, 3], type: :u8)

      assert_all_close(Distance.euclidean(x, y), Nx.tensor(410.96836861247607))
      assert_all_close(Distance.squared_euclidean(x, y), Nx.tensor(168_895.0))
      assert_all_close(Distance.manhattan(x, y), Nx.tensor(713.0))
      assert_all_close(Distance.chebyshev(x, y), Nx.tensor(255.0))
      assert_all_close(Distance.minkowski(x, y, p: 3), Nx.tensor(344.283576674785))
      assert_all_close(Distance.cosine(x, y), Nx.tensor(0.9926571021594006))

      x = Nx.tensor([-128, 127, 0], type: :s8)
      y = Nx.tensor([127, -128, 5], type: :s8)

      assert_all_close(Distance.euclidean(x, y), Nx.tensor(360.65911883661005))
      assert_all_close(Distance.squared_euclidean(x, y), Nx.tensor(130_075.0))
      assert_all_close(Distance.manhattan(x, y), Nx.tensor(515.0))
      assert_all_close(Distance.chebyshev(x, y), Nx.tensor(255.0))
      assert_all_close(Distance.minkowski(x, y, p: 3), Nx.tensor(321.2802713882787))
      assert_all_close(Distance.cosine(x, y), Nx.tensor(1.9995850148641787))
    end

    test "squared distances do not overflow 32 bits" do
      x = Nx.tensor([[65535, 65535], [0, 0]], type: :u16)

      assert_all_close(
        Distance.pairwise_squared_euclidean(x),
        Nx.tensor([[0, 8_589_672_450], [8_589_672_450, 0]], type: :s64)
      )

      assert_all_close(
        Distance.pairwise_euclidean(x),
        Nx.tensor([[0.0, 92680.48581012078], [92680.48581012078, 0.0]])
      )
    end

    test "works with jit_apply" do
      x = Nx.tensor([[0, 255, 7], [200, 3, 128], [17, 128, 255]], type: :u8)
      y = Nx.tensor([[255, 0, 0], [1, 254, 100]], type: :u8)

      assert_all_close(
        Nx.Defn.jit_apply(&Distance.pairwise_euclidean/2, [x, y]),
        Nx.tensor([
          [360.6923897173324, 93.01075206662937],
          [139.34848402476433, 321.5369341148852],
          [371.5548411742202, 200.39211561336438]
        ])
      )

      assert_all_close(
        Nx.Defn.jit_apply(&Distance.manhattan/3, [x[0], y[0], []]),
        Nx.tensor(517.0)
      )
    end
  end

  describe "pairwise distance shapes" do
    test "raises when inputs do not have the same number of features" do
      x = Nx.tensor([[1.0], [2.0]])
      y = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

      message =
        "expected input tensors to have shapes {n, num_features} and {m, num_features}, " <>
          "got tensors with shapes {2, 1} and {2, 3}"

      for fun <- [
            &Distance.pairwise_squared_euclidean/2,
            &Distance.pairwise_euclidean/2,
            &Distance.pairwise_minkowski/2,
            &Distance.pairwise_minkowski(&1, &2, p: 1),
            &Distance.pairwise_cosine/2
          ] do
        assert_raise ArgumentError, message, fn -> fun.(x, y) end
      end
    end

    test "raises when an input is not rank 2" do
      x = Nx.tensor([1.0, 2.0, 3.0])
      y = Nx.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

      message =
        "expected input tensors to have shapes {n, num_features} and {m, num_features}, " <>
          "got tensors with shapes {3} and {2, 3}"

      assert_raise ArgumentError, message, fn -> Distance.pairwise_euclidean(x, y) end
    end
  end
end
