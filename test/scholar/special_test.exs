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
end
