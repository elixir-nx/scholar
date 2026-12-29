defmodule Scholar.SpecialTest do
  use Scholar.Case, async: true
  alias Scholar.Special

  describe "lgamma" do
    test "matches scipy" do
      x = Nx.tensor([1.0e-5, 0.1, 0.5, 1.5, 3.0, 4.5, 10.0, 100.0, 1.0e6])

      expected =
        Nx.tensor([
          11.512919692895826,
          2.252712651734206,
          0.5723649429247,
          -0.12078223763524526,
          0.6931471805599453,
          2.4537365708424423,
          12.801827480081469,
          359.1342053695754,
          12_815_504.569147611
        ])

      assert_all_close(Special.lgamma(x), expected)
    end

    test "matches scipy with negative values" do
      x = Nx.tensor([-0.5, -2.5, -10.3])
      expected = Nx.tensor([1.2655121234846454, -0.05624371649767401, -14.457515440024208])
      assert_all_close(Special.lgamma(x), expected)
    end

    test "works with f64" do
      x = Nx.tensor([1.0e-5, 0.1, 0.5, 1.5, 3.0, 4.5, 10.0, 100.0, -2.5, -10.3], type: :f64)

      expected =
        Nx.tensor(
          [
            11.512919692895826,
            2.252712651734206,
            0.5723649429247,
            -0.12078223763524526,
            0.6931471805599453,
            2.4537365708424423,
            12.801827480081469,
            359.1342053695754,
            -0.05624371649767401,
            -14.457515440024208
          ],
          type: :f64
        )

      assert_all_close(Special.lgamma(x), expected, atol: 1.0e-13, rtol: 1.0e-13)
    end

    test "is infinity at the poles" do
      x = Nx.tensor([0.0, -1.0, -2.0, -50.0])
      assert Special.lgamma(x) == Nx.tensor([:infinity, :infinity, :infinity, :infinity])
    end

    test "returns infinities and NaN unchanged" do
      x = Nx.tensor([:infinity, :neg_infinity, :nan])
      result = Special.lgamma(x)
      assert result[0..1] == Nx.tensor([:infinity, :neg_infinity])
      assert Nx.is_nan(result) == Nx.tensor([0, 0, 1], type: :u8)
    end

    test "works with integers" do
      assert_all_close(
        Special.lgamma(Nx.tensor([3, 10])),
        Nx.tensor([0.6931471805599453, 12.801827480081469])
      )
    end

    test "works with jit_apply" do
      result = Nx.Defn.jit_apply(&Special.lgamma/1, [Nx.tensor([0.5, 4.5])])
      assert_all_close(result, Nx.tensor([0.5723649429247, 2.4537365708424423]))
    end
  end

  describe "gammaincc" do
    defp gammaincc_a, do: [0.5, 0.5, 1.0, 1.5, 2.5, 5.0, 10.0, 0.1]
    defp gammaincc_x, do: [0.3, 10.0, 1.0, 7.0, 1.0, 12.0, 9.0, 0.9]

    defp gammaincc_expected(type) do
      Nx.tensor(
        [
          0.4385780260809997,
          7.744216431044084e-06,
          0.36787944117144245,
          0.0029051527742674386,
          0.8491450360846096,
          0.007600390681066996,
          0.5874082443319417,
          0.028393095399029084
        ],
        type: type
      )
    end

    test "matches scipy" do
      a = Nx.tensor(gammaincc_a())
      x = Nx.tensor(gammaincc_x())
      assert_all_close(Special.gammaincc(a, x), gammaincc_expected(:f32))
    end

    test "works with f64" do
      a = Nx.tensor(gammaincc_a(), type: :f64)
      x = Nx.tensor(gammaincc_x(), type: :f64)

      assert_all_close(Special.gammaincc(a, x), gammaincc_expected(:f64),
        atol: 1.0e-13,
        rtol: 1.0e-13
      )
    end

    test "matches scipy with large a" do
      a = Nx.tensor([1.0e3, 1.0e6, 1.0e6], type: :f64)
      x = Nx.tensor([1.0e3, 0.999e6, 1.001e6], type: :f64)

      expected =
        Nx.tensor([0.4957947558197845, 0.8413447864256963, 0.15865521363165971], type: :f64)

      assert_all_close(Special.gammaincc(a, x), expected, atol: 1.0e-9, rtol: 1.0e-9)
    end

    test "matches scipy with small a and x" do
      a = Nx.tensor([0.001, 0.01], type: :f64)
      x = Nx.tensor([0.005, 0.05], type: :f64)
      expected = Nx.tensor([0.004715758276660683, 0.02445211600697975], type: :f64)
      assert_all_close(Special.gammaincc(a, x), expected, atol: 1.0e-13, rtol: 1.0e-13)
    end

    test "matches scipy at the edges" do
      a = Nx.tensor([0.0, 2.0, 2.0, :infinity])
      x = Nx.tensor([3.0, 0.0, :infinity, 3.0])
      assert Special.gammaincc(a, x) == Nx.tensor([0.0, 1.0, 0.0, 1.0])
    end

    test "returns NaN outside of the domain" do
      a = Nx.tensor([-1.0, 2.0, 0.0, :infinity, :nan, 2.0])
      x = Nx.tensor([2.0, -1.0, 0.0, :infinity, 1.0, :nan])
      assert Nx.is_nan(Special.gammaincc(a, x)) == Nx.tensor([1, 1, 1, 1, 1, 1], type: :u8)
    end

    test "returns NaN when it does not converge" do
      a = Nx.tensor([1.0e8, 2.0], type: :f64)
      x = Nx.tensor([0.9999e8, 3.0], type: :f64)
      assert Nx.is_nan(Special.gammaincc(a, x)) == Nx.tensor([1, 0], type: :u8)
    end

    test "broadcasts a and x" do
      result = Special.gammaincc(Nx.tensor([[1.0], [2.0]]), Nx.tensor([1.0, 3.0]))

      expected =
        Nx.tensor([
          [0.36787944117144245, 0.04978706836786395],
          [0.7357588823428847, 0.1991482734714558]
        ])

      assert_all_close(result, expected)
    end

    test "works with integers" do
      assert_all_close(
        Special.gammaincc(2, Nx.tensor([1, 3])),
        Nx.tensor([0.7357588823428847, 0.1991482734714558])
      )
    end

    test "works with jit_apply" do
      result = Nx.Defn.jit_apply(&Special.gammaincc/2, [2.5, Nx.tensor([1.0, 3.0])])
      assert_all_close(result, Nx.tensor([0.8491450360846096, 0.30621891841327825]))
    end
  end

  describe "betainc" do
    defp betainc_a, do: [0.5, 2.0, 5.0, 2.0, 10.0, 1.0, 0.1, 30.0, 5.0, 400.0]
    defp betainc_b, do: [0.5, 3.0, 2.0, 3.0, 10.0, 1.0, 4.0, 0.7, 100.0, 350.0]
    defp betainc_x, do: [0.2, 0.1, 0.9, 0.4, 0.6, 0.3, 0.7, 0.95, 0.1, 0.63]

    defp betainc_expected(type) do
      Nx.tensor(
        [
          0.2951672353008665,
          0.05230000000000001,
          0.885735,
          0.5247999999999999,
          0.8139079785845882,
          0.3,
          0.9996895624526323,
          0.1290598446998223,
          0.9820623568927427,
          0.9999999670727922
        ],
        type: type
      )
    end

    test "matches scipy" do
      a = Nx.tensor(betainc_a())
      b = Nx.tensor(betainc_b())
      x = Nx.tensor(betainc_x())
      assert_all_close(Special.betainc(a, b, x), betainc_expected(:f32))
    end

    test "works with f64" do
      a = Nx.tensor(betainc_a(), type: :f64)
      b = Nx.tensor(betainc_b(), type: :f64)
      x = Nx.tensor(betainc_x(), type: :f64)

      assert_all_close(Special.betainc(a, b, x), betainc_expected(:f64),
        atol: 1.0e-13,
        rtol: 1.0e-13
      )
    end

    test "matches scipy with large a" do
      result = Special.betainc(Nx.tensor([40000.0]), 2.5, Nx.tensor([0.9999375]))
      assert_all_close(result, Nx.tensor([0.4156029762816324]))
    end

    test "matches scipy with large a and b" do
      a = Nx.tensor([5726.05810546875, 3033.931640625])
      b = Nx.tensor([5607.0966796875, 5546.0556640625])
      x = Nx.tensor([0.5061280727386475, 0.35480520129203796])
      expected = Nx.tensor([0.5742646008522031, 0.592699857334876])
      assert_all_close(Special.betainc(a, b, x), expected, atol: 1.0e-5, rtol: 1.0e-5)
    end

    test "matches scipy with small a and large b" do
      a = Nx.tensor([0.002, 0.5])
      b = Nx.tensor([9600.0, 10000.0])
      x = Nx.tensor([1.2e-6, 3.0e-5])
      expected = Nx.tensor([0.9922311084273947, 0.5614196789235263])
      assert_all_close(Special.betainc(a, b, x), expected, atol: 1.0e-5, rtol: 1.0e-5)
    end

    test "keeps the precision of small results" do
      a = Nx.tensor([2.0, 0.5, 1000.0], type: :f64)
      b = Nx.tensor([3.0, 2.0, 0.3], type: :f64)
      x = Nx.tensor([1.0e-30, 1.0e-200, 0.9], type: :f64)

      expected =
        Nx.tensor([6.000000000000003e-60, 1.4999999999999995e-100, 2.3113401689041297e-48],
          type: :f64
        )

      assert_all_close(Special.betainc(a, b, x), expected, atol: 0.0, rtol: 1.0e-13)
    end

    test "matches scipy at the edges" do
      assert Special.betainc(2.0, 3.0, Nx.tensor([0.0, 1.0])) == Nx.tensor([0.0, 1.0])
    end

    test "returns NaN outside of the domain" do
      a = Nx.tensor([0.0, 2.0, -1.0, 2.0, 2.0, 2.0, :infinity, 2.0, :nan, 2.0])
      b = Nx.tensor([3.0, 0.0, 3.0, -1.0, 3.0, 3.0, 3.0, :infinity, 3.0, 3.0])
      x = Nx.tensor([0.5, 0.5, 0.5, 0.5, -0.1, 1.1, 0.5, 0.5, 0.5, :nan])

      assert Nx.is_nan(Special.betainc(a, b, x)) ==
               Nx.tensor([1, 1, 1, 1, 1, 1, 1, 1, 1, 1], type: :u8)
    end

    test "returns NaN when it does not converge" do
      a = Nx.tensor([1.0e10, 2.0], type: :f64)
      assert Nx.is_nan(Special.betainc(a, a, 0.5)) == Nx.tensor([1, 0], type: :u8)
    end

    test "broadcasts a, b and x" do
      result = Special.betainc(Nx.tensor([[1.0], [2.0]]), 3.0, Nx.tensor([0.2, 0.5]))
      expected = Nx.tensor([[0.4880000000000001, 0.875], [0.18080000000000004, 0.6875]])
      assert_all_close(result, expected)
    end

    test "works with integers" do
      assert_all_close(
        Special.betainc(2, 3, Nx.tensor([0.25, 0.5])),
        Nx.tensor([0.26171875, 0.6875])
      )
    end

    test "works with jit_apply" do
      result = Nx.Defn.jit_apply(&Special.betainc/3, [2.5, 1.5, Nx.tensor([0.3, 0.8])])
      assert_all_close(result, Nx.tensor([0.08894372317066562, 0.7489717355832856]))
    end
  end

  describe "betaincc" do
    defp betaincc_expected(type) do
      Nx.tensor(
        [
          0.7048327646991335,
          0.9477,
          0.11426499999999995,
          0.4752,
          0.18609202141541176,
          0.7,
          0.00031043754736771473,
          0.8709401553001778,
          0.01793764310725728,
          3.2927207850774925e-8
        ],
        type: type
      )
    end

    test "matches scipy" do
      a = Nx.tensor(betainc_a())
      b = Nx.tensor(betainc_b())
      x = Nx.tensor(betainc_x())
      assert_all_close(Special.betaincc(a, b, x), betaincc_expected(:f32))
    end

    test "works with f64" do
      a = Nx.tensor(betainc_a(), type: :f64)
      b = Nx.tensor(betainc_b(), type: :f64)
      x = Nx.tensor(betainc_x(), type: :f64)

      assert_all_close(Special.betaincc(a, b, x), betaincc_expected(:f64),
        atol: 1.0e-13,
        rtol: 1.0e-13
      )
    end

    test "keeps the precision of small results" do
      a = Nx.tensor([2.0, 5.0, 400.0], type: :f64)
      b = Nx.tensor([3.0, 100.0, 350.0], type: :f64)
      x = Nx.tensor([0.999, 0.5, 0.63], type: :f64)

      expected =
        Nx.tensor([3.997000000000011e-9, 2.3595278339800308e-25, 3.2927207850774925e-8],
          type: :f64
        )

      assert_all_close(Special.betaincc(a, b, x), expected, atol: 0.0, rtol: 1.0e-13)
    end

    test "matches scipy at the edges" do
      assert Special.betaincc(2.0, 3.0, Nx.tensor([0.0, 1.0])) == Nx.tensor([1.0, 0.0])
    end

    test "returns NaN outside of the domain" do
      a = Nx.tensor([0.0, 2.0, 2.0, 2.0, :infinity, 2.0])
      b = Nx.tensor([3.0, -1.0, 3.0, 3.0, 3.0, 3.0])
      x = Nx.tensor([0.5, 0.5, -0.1, 1.1, 0.5, :nan])

      assert Nx.is_nan(Special.betaincc(a, b, x)) == Nx.tensor([1, 1, 1, 1, 1, 1], type: :u8)
    end

    test "broadcasts a, b and x" do
      result = Special.betaincc(Nx.tensor([[1.0], [2.0]]), 3.0, Nx.tensor([0.2, 0.5]))
      expected = Nx.tensor([[0.512, 0.125], [0.8192, 0.3125]])
      assert_all_close(result, expected)
    end

    test "works with integers" do
      assert_all_close(
        Special.betaincc(2, 3, Nx.tensor([0.25, 0.5])),
        Nx.tensor([0.73828125, 0.3125])
      )
    end

    test "works with jit_apply" do
      result = Nx.Defn.jit_apply(&Special.betaincc/3, [2.5, 1.5, Nx.tensor([0.3, 0.8])])
      assert_all_close(result, Nx.tensor([0.9110562768293341, 0.2510282644167143]))
    end
  end
end
