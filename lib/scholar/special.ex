defmodule Scholar.Special do
  @moduledoc false

  # Special functions that Nx does not provide yet.

  import Nx.Defn

  @pi :math.pi()
  @log_pi :math.log(:math.pi())
  @half_log_two_pi 0.5 * :math.log(2 * :math.pi())

  @lanczos_g 7
  @lanczos_coefficients [
    0.99999999999980993,
    676.5203681218851,
    -1259.1392167224028,
    771.32342877765313,
    -176.61502916214059,
    12.507343278686905,
    -0.13857109526572012,
    9.9843695780195716e-6,
    1.5056327351493116e-7
  ]

  @doc """
  Natural logarithm of the absolute value of the gamma function.

  It uses the Lanczos approximation, and the reflection formula for
  `x < 0.5`. Returns infinity at the poles, the non-positive integers.
  """
  defn lgamma(x) do
    # the binary backend of Nx 1.0 raises on Nx.round of infinity and NaN
    finite = not (Nx.is_infinity(x) or Nx.is_nan(x))
    x_finite = Nx.select(finite, x, 1)

    reflect = x_finite < 0.5
    z = Nx.select(reflect, 1 - x_finite, x_finite)
    log_gamma_z = lanczos(z)

    # x - round(x) makes sin exactly zero at the poles, so they give infinity
    sin_pi_x = Nx.abs(Nx.sin(@pi * (x_finite - Nx.round(x_finite))))
    reflected = @log_pi - Nx.log(sin_pi_x) - log_gamma_z

    result = Nx.select(reflect, reflected, log_gamma_z)

    # like scipy.special.gammaln, x is returned at the infinities and NaN
    Nx.select(finite, result, x)
  end

  defnp lanczos(z) do
    z = z - 1
    t = z + @lanczos_g + 0.5
    @half_log_two_pi + (z + 0.5) * Nx.log(t) - t + Nx.log(lanczos_sum(z))
  end

  deftransformp lanczos_sum(z) do
    [first | rest] = @lanczos_coefficients

    rest
    |> Enum.with_index(1)
    |> Enum.reduce(first, fn {c, i}, acc ->
      Nx.add(acc, Nx.divide(c, Nx.add(z, i)))
    end)
  end
end
