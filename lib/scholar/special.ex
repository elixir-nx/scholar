defmodule Scholar.Special do
  @moduledoc false

  # Special functions that Nx does not provide yet.

  import Nx.Defn

  @pi :math.pi()
  @log_pi :math.log(:math.pi())
  @half_log_two_pi 0.5 * :math.log(2 * :math.pi())

  @max_iterations 10_000
  @big 4.503599627370496e15
  @big_inverse 2.220446049250313e-16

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

  @doc """
  Regularized upper incomplete gamma function, `Q(a, x)`.

  It follows the Cephes `igamc`, used by `scipy.special.gammaincc`: a
  power series for `x < 1` or `x < a`, and a continued fraction otherwise.
  Returns NaN when they do not converge, which happens with `a` above
  about `1.0e6` and `x` close to `a`.
  """
  defn gammaincc(a, x) do
    {a, x} = broadcast_floats(a, x)
    eps = Nx.Constants.epsilon(Nx.type(x))

    regular = a > 0 and x > 0 and not (Nx.is_infinity(a) or Nx.is_infinity(x))
    a_regular = Nx.select(regular, a, 1)
    x_regular = Nx.select(regular, x, 1)
    use_series = x_regular < 1 or x_regular < a_regular

    log_factor = a_regular * Nx.log(x_regular) - x_regular - lgamma(a_regular)
    factor = Nx.exp(log_factor)

    {series, series_done} = gammainc_series(a_regular, x_regular, not use_series, eps)
    {fraction, fraction_done} = gammaincc_fraction(a_regular, x_regular, use_series, eps)

    result = Nx.select(use_series, 1 - series * factor / a_regular, fraction * factor)

    nan = Nx.Constants.nan(Nx.type(x))

    Nx.select(
      a < 0 or x < 0 or Nx.is_nan(a) or Nx.is_nan(x) or (a == 0 and x == 0) or
        (Nx.is_infinity(a) and Nx.is_infinity(x)) or
        (regular and not (series_done and fraction_done)),
      nan,
      Nx.select(
        a == 0 or Nx.is_infinity(x),
        0,
        Nx.select(x == 0 or Nx.is_infinity(a), 1, result)
      )
    )
  end

  # Sum of x^n / ((a + 1) ... (a + n)), the series of the lower function
  defnp gammainc_series(a, x, done, eps) do
    {_, _, sum, done, _, _, _} =
      while {r = a, term = Nx.fill(x, 1), sum = Nx.fill(x, 1), done, x, eps, i = Nx.u32(0)},
            i < @max_iterations and not Nx.all(done) do
        new_r = r + 1
        new_term = term * x / new_r
        new_sum = sum + new_term

        {Nx.select(done, r, new_r), Nx.select(done, term, new_term),
         Nx.select(done, sum, new_sum), done or new_term <= new_sum * eps, x, eps, i + 1}
      end

    {sum, done}
  end

  # Continued fraction of the upper function
  defnp gammaincc_fraction(a, x, done, eps) do
    y = 1 - a
    z = x + y + 1
    p_prev = Nx.fill(x, 1)
    q_prev = x
    p = x + 1
    q = z * x

    {_, _, _, _, _, _, _, result, done, _, _} =
      while {y, z, c = Nx.fill(x, 0), p_prev, q_prev, p, q, result = p / q, done, eps,
             i = Nx.u32(0)},
            i < @max_iterations and not Nx.all(done) do
        new_c = c + 1
        new_y = y + 1
        new_z = z + 2
        yc = new_y * new_c
        new_p = p * new_z - p_prev * yc
        new_q = q * new_z - q_prev * yc

        nonzero = new_q != 0
        new_result = Nx.select(nonzero, new_p / new_q, result)
        change = Nx.select(nonzero, Nx.abs((result - new_result) / new_result), 1)

        # rescale to avoid overflow, like Cephes
        scale = Nx.select(Nx.abs(new_p) > @big, @big_inverse, 1)

        {Nx.select(done, y, new_y), Nx.select(done, z, new_z), Nx.select(done, c, new_c),
         Nx.select(done, p_prev, p * scale), Nx.select(done, q_prev, q * scale),
         Nx.select(done, p, new_p * scale), Nx.select(done, q, new_q * scale),
         Nx.select(done, result, new_result), done or change <= eps, eps, i + 1}
      end

    {result, done}
  end

  deftransformp broadcast_floats(a, x) do
    type = Nx.Type.to_floating(Nx.Type.merge(Nx.type(a), Nx.type(x)))

    {shape, _names} =
      Nx.Shape.binary_broadcast(Nx.shape(a), Nx.names(a), Nx.shape(x), Nx.names(x))

    {Nx.broadcast(Nx.as_type(a, type), shape), Nx.broadcast(Nx.as_type(x, type), shape)}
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
