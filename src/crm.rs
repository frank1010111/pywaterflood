use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

pub fn q_primary(
    production: ArrayView1<'_, f64>,
    time: ArrayView1<'_, f64>,
    gain_producer: f64,
    tau_producer: f64,
) -> Array1<f64> {
    let time_decay = (-&time / tau_producer).mapv(f64::exp);
    time_decay * production[[0]] * gain_producer
}

pub fn q_crm_perpair(
    injection: ArrayView2<'_, f64>,
    time: ArrayView1<'_, f64>,
    gains: ArrayView1<'_, f64>,
    taus: ArrayView1<'_, f64>,
) -> Array1<f64> {
    let mut rates = Array1::zeros(time.len());
    for j in 0..gains.len() {
        let tau = taus[j];
        // The first observation uses the first interval but does not seed the history.
        let first_decay = ((time[0] - time[1]) / tau).exp();
        rates[0] += gains[j] * (1.0 - first_decay) * injection[[0, j]];

        let mut response = 0.0;
        for k in 1..time.len() {
            let decay = ((time[k - 1] - time[k]) / tau).exp();
            response = decay * response + (1.0 - decay) * injection[[k, j]];
            rates[k] += gains[j] * response;
        }
    }
    rates
}

/// Unscaled sum of squared errors and gradient for one producer.
/// Parameters are gains, shared or individual taus, optional primary gain and tau,
/// then one coefficient per pressure column.
pub fn crm_loss_gradient(
    params: ArrayView1<'_, f64>,
    production: ArrayView1<'_, f64>,
    injection: ArrayView2<'_, f64>,
    time: ArrayView1<'_, f64>,
    per_pair: bool,
    primary: bool,
    pressure: Option<(ArrayView1<'_, f64>, ArrayView2<'_, f64>)>,
    producer_shutins: bool,
) -> Result<(f64, Array1<f64>), &'static str> {
    const TAU_FLOOR: f64 = 1e-10;
    let n = injection.ncols();
    let primary_idx = n + if per_pair { n } else { 1 };
    let pressure_idx = primary_idx + if primary { 2 } else { 0 };
    let n_pressure = if let Some((local, field)) = &pressure {
        if local.len() != time.len() || field.nrows() != time.len() {
            return Err("Pressure and time dimensions must match");
        }
        field.ncols()
    } else {
        0
    };
    if params.len() != pressure_idx + n_pressure {
        return Err("Unexpected CRM parameter count");
    }
    if time.len() < 2 || production.len() != time.len() || injection.nrows() != time.len() {
        return Err("Expected at least two observations and matching time dimensions");
    }

    let mut response = vec![0.0; n];
    let mut sensitivity = vec![0.0; n];
    let mut gradient = Array1::zeros(params.len());
    let mut pressure_diff = vec![0.0; n_pressure];
    let mut loss = 0.0;
    for k in 0..time.len() {
        // Observation zero stands alone, so restart the history at observation one.
        if k == 1 {
            response.fill(0.0);
            sensitivity.fill(0.0);
        }
        let end = k.max(1);
        let dt = time[end] - time[end - 1];
        let mut predicted = 0.0;
        for j in 0..n {
            let raw_tau = params[if per_pair { n + j } else { n }];
            let tau = raw_tau.max(TAU_FLOOR);
            let decay = (-dt / tau).exp();
            let rate = injection[[k, j]];
            // Differentiate using the previous response. Choose zero at the clamp kink.
            if raw_tau > TAU_FLOOR {
                sensitivity[j] = decay * (sensitivity[j] + (response[j] - rate) * dt / tau.powi(2));
            }
            response[j] = decay * response[j] + (1.0 - decay) * rate;
            predicted += params[j] * response[j];
        }

        let mut primary_response = 0.0;
        let mut primary_sensitivity = 0.0;
        if primary {
            let raw_tau = params[primary_idx + 1];
            let tau = raw_tau.max(TAU_FLOOR);
            primary_response = production[0] * (-time[k] / tau).exp();
            let rate = params[primary_idx] * primary_response;
            predicted += rate;
            if raw_tau > TAU_FLOOR {
                primary_sensitivity = rate * time[k] / tau.powi(2);
            }
        }

        // As in q_bhp, pressure contributes only after the first observation.
        if let Some((local, field)) = &pressure {
            if k > 0 {
                for j in 0..n_pressure {
                    pressure_diff[j] = local[k - 1] - field[[k, j]];
                    predicted += params[pressure_idx + j] * pressure_diff[j];
                }
            }
        }
        // Keep the injection response and its sensitivity evolving through shut-ins.
        if producer_shutins && production[k] == 0.0 {
            continue;
        }
        let error = predicted - production[k];
        loss += error * error;
        for j in 0..n_pressure {
            gradient[pressure_idx + j] += 2.0 * error * pressure_diff[j];
        }
        for j in 0..n {
            gradient[j] += 2.0 * error * response[j];
            let tau_idx = if per_pair { n + j } else { n };
            gradient[tau_idx] += 2.0 * error * params[j] * sensitivity[j];
        }
        if primary {
            gradient[primary_idx] += 2.0 * error * primary_response;
            gradient[primary_idx + 1] += 2.0 * error * primary_sensitivity;
        }
    }
    Ok((loss, gradient))
}

pub fn q_bhp(
    pressure_local: ArrayView1<'_, f64>,
    pressure: ArrayView2<'_, f64>,
    v_matrix: ArrayView1<'_, f64>,
) -> Array1<f64> {
    let n_t: usize = pressure.raw_dim()[0];
    let n_prod: usize = pressure.raw_dim()[1];
    let mut pressure_diff: Array2<f64> = Array2::zeros([n_t, n_prod]);
    for j in 0..n_prod {
        for t in 1..n_t {
            pressure_diff[[t, j]] = pressure_local[t - 1] - pressure[[t, j]]
        }
    }
    pressure_diff.dot(&v_matrix)
}
