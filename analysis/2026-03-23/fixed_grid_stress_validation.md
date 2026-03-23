# Fixed-Grid Stress Validation

- recommendation: `safe_to_activate`
- spot: `658.0`
- maturities_days: `[5, 21, 63]`
- moneyness_factors: `[0.75, 0.9, 1.0, 1.1, 1.25]`
- grid_size: `1024`
- upper_bound: `250.0`

## Heston

- cases: `60`
- reference_seconds: `0.011102`
- fixed_seconds: `0.009225`
- speedup: `1.2035`
- mean_abs_error: `2.466e-05`
- median_abs_error: `1.257e-05`
- p95_abs_error: `8.182e-05`
- max_abs_error: `0.00010234`
- mean_rel_error: `0.10667596`

Worst cases:
- `Heston|C|T=0.057534|K=658.00` ref=`19.10882593` fixed=`19.10892827` abs_err=`0.00010234`
- `Heston|P|T=0.057534|K=658.00` ref=`17.78590678` fixed=`17.78600911` abs_err=`0.00010234`
- `Heston|C|T=0.057534|K=723.80` ref=`0.46756945` fixed=`0.46765126` abs_err=`8.182e-05`
- `Heston|P|T=0.057534|K=723.80` ref=`64.77451173` fixed=`64.77459355` abs_err=`8.182e-05`
- `Heston|C|T=0.013699|K=493.50` ref=`164.71402996` fixed=`164.7139725` abs_err=`5.746e-05`

## Bates

- cases: `60`
- reference_seconds: `0.027267`
- fixed_seconds: `0.012323`
- speedup: `2.2126`
- mean_abs_error: `2.258e-05`
- median_abs_error: `1.565e-05`
- p95_abs_error: `6.536e-05`
- max_abs_error: `8.804e-05`
- mean_rel_error: `0.00035549`

Worst cases:
- `Bates|C|T=0.057534|K=493.50` ref=`167.44899578` fixed=`167.44890774` abs_err=`8.804e-05`
- `Bates|P|T=0.057534|K=493.50` ref=`2.05142303` fixed=`2.05133499` abs_err=`8.804e-05`
- `Bates|C|T=0.057534|K=592.20` ref=`75.0118161` fixed=`75.01175074` abs_err=`6.536e-05`
- `Bates|P|T=0.057534|K=592.20` ref=`8.05903551` fixed=`8.05897015` abs_err=`6.536e-05`
- `Bates|C|T=0.172603|K=493.50` ref=`174.81442623` fixed=`174.81437144` abs_err=`5.479e-05`
