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
    {a, x} = broadcast_floats({a, x})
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

  @doc """
  Regularized incomplete beta function, `I_x(a, b)`.

  It follows the Cephes `incbet`: a power series when `b * x <= 1` and
  `x <= 0.95`, and a continued fraction otherwise, using
  `I_x(a, b) = 1 - I_(1 - x)(b, a)` when `x` is above the mean `a / (a + b)`.
  The power terms follow Boost, used by `scipy.special.betainc`, to keep
  the precision when `a` or `b` is large. Returns NaN when they do not
  converge, which happens with `a` and `b` above about `1.0e10` and `x`
  close to the mean.
  """
  defn betainc(a, b, x), do: incomplete_beta(a, b, x, complement: false)

  @doc """
  Complement of the regularized incomplete beta function, `1 - I_x(a, b)`.

  It is computed like `betainc/3`, without the cancellation of `1 - I_x(a, b)`
  when `I_x(a, b)` is close to 1.
  """
  defn betaincc(a, b, x), do: incomplete_beta(a, b, x, complement: true)

  defnp incomplete_beta(a, b, x, opts) do
    {a, b, x} = broadcast_floats({a, b, x})
    eps = Nx.Constants.epsilon(Nx.type(x))

    regular =
      a > 0 and b > 0 and x > 0 and x < 1 and not (Nx.is_infinity(a) or Nx.is_infinity(b))

    a = Nx.select(regular, a, 1)
    b = Nx.select(regular, b, 1)
    x_regular = Nx.select(regular, x, 0.5)
    y = 1 - x_regular

    direct_series = b * x_regular <= 1 and x_regular <= 0.95
    # close to x = 1 the series of 1 - I_y(b, a) converges faster than the fraction
    complement_series = not direct_series and a * y <= 1 and y <= 0.95
    use_series = direct_series or complement_series

    series_a = Nx.select(direct_series, a, b)
    series_b = Nx.select(direct_series, b, a)
    series_x = Nx.select(direct_series, x_regular, y)
    series_y = Nx.select(direct_series, y, x_regular)
    {series, series_done} = beta_series(series_a, series_b, series_x, not use_series, eps)

    series_value =
      series *
        Nx.exp(
          log_beta_power(series_a, series_b, series_x, series_y) -
            series_b * log_complement(series_y, series_x)
        )

    swap = x_regular > a / (a + b)
    swapped_a = Nx.select(swap, b, a)
    swapped_b = Nx.select(swap, a, b)
    swapped_x = Nx.select(swap, y, x_regular)
    swapped_y = Nx.select(swap, x_regular, y)

    {fraction, fraction_done} =
      beta_fraction(swapped_a, swapped_b, swapped_x / swapped_y, use_series, eps)

    fraction_value =
      Nx.exp(log_beta_power(swapped_a, swapped_b, swapped_x, swapped_y)) * fraction /
        (swapped_a * swapped_y)

    value = Nx.select(use_series, series_value, fraction_value)
    complemented = complement_series or (not use_series and swap)
    complemented = if opts[:complement], do: not complemented, else: complemented
    result = Nx.select(complemented, 1 - value, value)

    Nx.select(
      regular,
      Nx.select(series_done and fraction_done, result, Nx.Constants.nan(Nx.type(x))),
      Nx.select(
        a > 0 and b > 0 and not (Nx.is_infinity(a) or Nx.is_infinity(b)) and
          (x == 0 or x == 1),
        if(opts[:complement], do: 1 - x, else: x),
        Nx.Constants.nan(Nx.type(x))
      )
    )
  end

  # Power series of I_x(a, b) * B(a, b) / x^a
  defnp beta_series(a, b, x, done, eps) do
    term = (1 - b) * x
    threshold = eps / a

    {_, _, sum, done, _, _, _, _, _} =
      while {n = Nx.fill(x, 2), term, sum = 1 / a + term / (a + 1), done, a, b, x, threshold,
             i = Nx.u32(0)},
            i < @max_iterations and not Nx.all(done) do
        new_term = term * (n - b) * x / n
        last = new_term / (a + n)

        {Nx.select(done, n, n + 1), Nx.select(done, term, new_term),
         Nx.select(done, sum, sum + last), done or Nx.abs(last) <= threshold, a, b, x, threshold,
         i + 1}
      end

    {sum, done}
  end

  # Continued fraction incbd of Cephes, in z = x / (1 - x). The other one of
  # Cephes, incbcf, loses precision in f32 when a is large and x close to 1.
  defnp beta_fraction(a, b, z, done, eps) do
    threshold = 3 * eps

    {_, _, _, _, _, result, done, _, _, _, _, _} =
      while {n = Nx.fill(z, 0), p_prev = Nx.fill(z, 0), q_prev = Nx.fill(z, 1), p = Nx.fill(z, 1),
             q = Nx.fill(z, 1), result = Nx.fill(z, 1), done, a, b, z, threshold, i = Nx.u32(0)},
            i < @max_iterations and not Nx.all(done) do
        odd = -(z * (a + n) * (b - 1 - n)) / ((a + 2 * n) * (a + 2 * n + 1))
        p_mid = p + p_prev * odd
        q_mid = q + q_prev * odd

        even = z * (n + 1) * (a + b + n) / ((a + 2 * n + 1) * (a + 2 * n + 2))
        new_p = p_mid + p * even
        new_q = q_mid + q * even

        ratio = Nx.select(new_q != 0, new_p / new_q, result)
        change = Nx.select(ratio != 0, Nx.abs((result - ratio) / ratio), 1)
        new_result = Nx.select(ratio != 0, ratio, result)

        # rescale to avoid overflow and underflow, like Cephes
        scale =
          Nx.select(
            Nx.abs(new_q) + Nx.abs(new_p) > @big,
            @big_inverse,
            Nx.select(Nx.abs(new_q) < @big_inverse or Nx.abs(new_p) < @big_inverse, @big, 1)
          )

        {Nx.select(done, n, n + 1), Nx.select(done, p_prev, p_mid * scale),
         Nx.select(done, q_prev, q_mid * scale), Nx.select(done, p, new_p * scale),
         Nx.select(done, q, new_q * scale), Nx.select(done, result, new_result),
         done or change < threshold, a, b, z, threshold, i + 1}
      end

    {result, done}
  end

  # log(x^a * y^b / B(a, b)) with the Lanczos sums, like ibeta_power_terms of
  # Boost, to avoid the cancellation between lgamma terms when a or b is large
  defnp log_beta_power(a, b, x, y) do
    c = a + b
    ta = a + @lanczos_g - 0.5
    tb = b + @lanczos_g - 0.5
    tc = c + @lanczos_g - 0.5
    log_x = log_complement(x, y)
    log_y = log_complement(y, x)
    # log1p only near the mean, where x * tc / ta is close to 1
    x_ratio = (x * b - y * ta) / ta
    y_ratio = (y * a - x * tb) / tb

    x_power =
      Nx.select(Nx.abs(x_ratio) < 0.5, a * Nx.log1p(x_ratio), a * (log_x + Nx.log1p(b / ta)))

    y_power =
      Nx.select(Nx.abs(y_ratio) < 0.5, b * Nx.log1p(y_ratio), b * (log_y + Nx.log1p(a / tb)))

    lanczos_log =
      x_power + y_power + 0.5 * (Nx.log(ta) + Nx.log(tb) - Nx.log(tc)) - @half_log_two_pi +
        @lanczos_g - 0.5 + Nx.log(lanczos_sum(c - 1)) - Nx.log(lanczos_sum(a - 1)) -
        Nx.log(lanczos_sum(b - 1))

    # lgamma(a + b) minus lgamma of the one above 0.5, without the cancellation
    a_small = a < 0.5
    small = Nx.select(a_small, a, b)
    large = Nx.select(a_small, b, a)
    t_large = large + @lanczos_g - 0.5

    log_gamma_ratio =
      (large - 0.5) * Nx.log1p(small / t_large) + small * Nx.log(t_large + small) - small +
        Nx.log(lanczos_sum(c - 1)) - Nx.log(lanczos_sum(large - 1))

    small_log = a * log_x + b * log_y + log_gamma_ratio - lgamma(small)
    direct_log = a * log_x + b * log_y + lgamma(c) - lgamma(a) - lgamma(b)

    Nx.select(
      a >= 0.5 and b >= 0.5,
      lanczos_log,
      Nx.select(a >= 0.5 or b >= 0.5, small_log, direct_log)
    )
  end

  # log(x) for x = 1 - y, using y when x may have been rounded from 1 - y
  defnp log_complement(x, y) do
    Nx.select(x > 0.5, Nx.log1p(-y), Nx.log(x))
  end

  deftransformp broadcast_floats(tensors) do
    tensors = Tuple.to_list(tensors)

    type =
      tensors
      |> Enum.map(&Nx.type/1)
      |> Enum.reduce(&Nx.Type.merge/2)
      |> Nx.Type.to_floating()

    {shape, _names} =
      tensors
      |> Enum.map(&{Nx.shape(&1), Nx.names(&1)})
      |> Enum.reduce(fn {shape, names}, {acc_shape, acc_names} ->
        Nx.Shape.binary_broadcast(acc_shape, acc_names, shape, names)
      end)

    tensors
    |> Enum.map(&Nx.broadcast(Nx.as_type(&1, type), shape))
    |> List.to_tuple()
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
