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
