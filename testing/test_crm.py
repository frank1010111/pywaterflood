from __future__ import annotations

from itertools import product

import numpy as np
import pytest
from pywaterflood import _core
from pywaterflood.crm import (
    CRM,
    CrmCompensated,
    CrmInjector,
    q_bhp,
    q_CRM_perpair,
    q_CRM_perproducer,
    q_primary,
    random_weights,
)
from scipy import optimize

primary = (True, False)
tau_selection = ("per-pair", "per-producer")
constraints = ("positive", "up-to one", "sum-to-one")
test_args = list(product(primary, tau_selection, constraints))
data_dir = "testing/data/"
MODELS = {"CRM": CRM, "CrmInjector": CrmInjector, "CRMCompensated": CrmCompensated}


@pytest.fixture
def reservoir_simulation_data():
    injection = np.genfromtxt(data_dir + "injection.csv", delimiter=",")
    production = np.genfromtxt(data_dir + "production.csv", delimiter=",")
    time = np.genfromtxt(data_dir + "time.csv", delimiter=",")
    return injection, production, time


@pytest.fixture
def trained_model(reservoir_simulation_data):
    def _trained_model(*args, **kwargs):
        crm = CRM(*args, **kwargs)
        crm.injection, crm.production, crm.time = reservoir_simulation_data
        crm.gains = np.genfromtxt(data_dir + "gains.csv", delimiter=",")
        if crm.tau_selection == "per-pair":
            crm.tau = np.genfromtxt(data_dir + "taus_per-pair.csv", delimiter=",")
        else:
            crm.tau = np.genfromtxt(data_dir + "taus.csv", delimiter=",")
        crm.gains_producer = np.genfromtxt(data_dir + "gain_producer.csv", delimiter=",")
        crm.tau_producer = np.genfromtxt(data_dir + "tau_producer.csv", delimiter=",")
        return crm

    return _trained_model


def trained_injector_model(reservoir_simulation_data):
    def _trained_model(*args, **kwargs):
        crm = CrmInjector(*args, **kwargs)
        crm.injection, crm.production, crm.time = reservoir_simulation_data
        crm.gains = np.genfromtxt(data_dir + "gains.csv", delimiter=",")
        if crm.tau_selection == "per-pair":
            crm.tau = np.genfromtxt(data_dir + "taus_per-pair.csv", delimiter=",")
        else:
            crm.tau = np.genfromtxt(data_dir + "taus.csv", delimiter=",")
        crm.gains_producer = np.genfromtxt(data_dir + "gain_producer.csv", delimiter=",")
        crm.tau_producer = np.genfromtxt(data_dir + "tau_producer.csv", delimiter=",")
        return crm

    return _trained_model


@pytest.fixture
def trained_compensated_model(reservoir_simulation_data):
    def _trained_model(*args, **kwargs):
        crm = CrmCompensated(*args, **kwargs)
        crm.injection, crm.production, crm.time = reservoir_simulation_data
        crm.pressure = np.random.default_rng(42).poisson(100, crm.production.shape).astype(float)
        crm.gains = np.genfromtxt(data_dir + "gains.csv", delimiter=",")
        if crm.tau_selection == "per-pair":
            crm.tau = np.genfromtxt(data_dir + "taus_per-pair.csv", delimiter=",")
        else:
            crm.tau = np.genfromtxt(data_dir + "taus.csv", delimiter=",")
        crm.gains_producer = np.genfromtxt(data_dir + "gain_producer.csv", delimiter=",")
        crm.tau_producer = np.genfromtxt(data_dir + "tau_producer.csv", delimiter=",")
        crm.gain_pressure = np.ones([crm.production.shape[1], crm.production.shape[1]], dtype="f8")
        return crm

    return _trained_model


def test_q_primary(reservoir_simulation_data):
    "primary production."
    _, production, time = reservoir_simulation_data
    _, nprod = production.shape
    rng = np.random.default_rng(14_210)
    gain_producer = rng.uniform(0, 1, nprod)
    tau_producer = rng.uniform(1, 100, nprod)
    q = np.empty_like(production)
    for i in range(nprod):
        q[:, i] = q_primary(production[i], time, gain_producer[i], tau_producer[i])
    assert not np.isnan(q).flatten().any(), "No NaNs"
    pxg = production[0] * gain_producer
    summed_q = q.sum(0)
    assert np.allclose(pxg.argsort(), summed_q.argsort()), "Higher gains -> higher predictions"


@pytest.mark.parametrize("per_pair", [True, False])
@pytest.mark.parametrize("with_primary", [True, False])
@pytest.mark.parametrize("compensated", [True, False])
@pytest.mark.parametrize("shutins", [False, True])
def test_crm_loss_gradient(per_pair, with_primary, compensated, shutins):
    time = np.array([0.0, 2.0, 7.0, 8.5, 30.0])
    production = np.array([3.0, 2.0, 0.0, 9.0, 4.0])
    injection = np.array([[100.0, 40.0], [3, 0], [0, 5], [2, 7], [0, 0]])
    taus = [4.0, 17.0] if per_pair else [4.0]
    params = np.array([0.25, 0.6, *taus, *([0.9, 35.0] if with_primary else [])])

    pressure = None
    if compensated:
        field = np.array([[20.0, 18.0], [17.0, 19.0], [18.0, 15.0], [16.0, 14.0], [15.0, 13.0]])
        pressure = (field[:, 1], field)
        params = np.append(params, [0.3, 0.8])

    def objective(x):
        if per_pair:
            prediction = q_CRM_perpair(injection, time, x[:2], x[2:4])
        else:
            prediction = q_CRM_perproducer(injection, time, x[:2], x[2])
        if with_primary:
            start = 2 + len(taus)
            prediction += q_primary(production, time, *x[start : start + 2])
        if pressure is not None:
            prediction += q_bhp(*pressure, x[-2:])
        error = prediction - production
        if shutins:
            error[production == 0] = 0
        return np.sum(error**2)

    loss, gradient = _core.crm_loss_gradient(
        params, production, injection, time, per_pair, with_primary, pressure, shutins
    )
    eps = 1e-5
    numeric = [
        (objective(params + h) - objective(params - h)) / (2 * eps)
        for h in eps * np.eye(params.size)
    ]
    np.testing.assert_allclose(loss, objective(params), rtol=1e-13)
    np.testing.assert_allclose(gradient, numeric, rtol=1e-6, atol=1e-8)


@pytest.mark.parametrize("tau", [0.0, 1e-10])
def test_crm_loss_gradient_tau_floor(tau):
    time = np.array([0.0, 1e-10])
    production = np.array([2.0, 3.0])
    injection = np.array([[1.0], [4.0]])
    params = np.array([0.5, tau, 0.7, tau])
    original = params.copy()
    loss, gradient = _core.crm_loss_gradient(params, production, injection, time, True, True)
    expected = q_CRM_perpair(injection, time, params[:1], np.array([1e-10]))
    expected += q_primary(production, time, 0.7, 1e-10)
    np.testing.assert_allclose(loss, np.sum((expected - production) ** 2))
    np.testing.assert_array_equal(gradient[[1, 3]], 0.0)
    np.testing.assert_array_equal(params, original)


def test_q_perpair_matches_convolution():
    """Compare the recurrence with the direct injection history on an irregular grid."""
    time = np.array([0.0, 2.0, 7.0, 8.5, 30.0])
    injection = np.array([[100.0, 40.0], [3, 0], [0, 5], [2, 7], [0, 0]])
    gains = np.array([0.25, 0.6])
    taus = np.array([4.0, 17.0])
    weights = 1 - np.exp(-np.diff(time)[:, None] / taus)
    expected = np.empty_like(time)
    expected[0] = (weights[0] * injection[0]) @ gains
    for k in range(1, len(time)):
        decay = np.exp((time[1 : k + 1, None] - time[k]) / taus)
        expected[k] = (weights[:k] * injection[1 : k + 1] * decay).sum(axis=0) @ gains

    actual = q_CRM_perpair(injection, time, gains, taus)
    np.testing.assert_allclose(actual, expected, rtol=1e-13)


def test_q_perpair(reservoir_simulation_data):
    "Secondary production."
    injection, production, time = reservoir_simulation_data
    _, n_prod = production.shape
    _, n_inj = injection.shape
    gains = random_weights(n_prod, n_inj, seed=42)
    rng = np.random.default_rng(42)
    taus = rng.uniform(1, 40, gains.shape)
    q_1 = np.empty_like(production)
    q_2 = np.empty_like(production)
    for i in range(n_prod):
        q_1[:, i] = q_CRM_perpair(injection, time, gains[i], taus[i])
        q_2[:, i] = q_CRM_perpair(injection, time, 0.5 * gains[i], taus[i])
    assert not np.isnan(q_1).flatten().any(), "No NaNs"
    assert not np.isnan(q_1).flatten().any(), "No NaNs"
    assert np.allclose(q_1, 2.0 * q_2), "Double gains -> double prod"


def test_q_perproducer(reservoir_simulation_data):
    "Secondary production."
    injection, production, time = reservoir_simulation_data
    _, n_prod = production.shape
    _, n_inj = injection.shape
    gains = random_weights(n_prod, n_inj, seed=42)
    rng = np.random.default_rng(42)
    taus = rng.uniform(1, 40, n_prod)
    q_1 = np.empty_like(production)
    q_2 = np.empty_like(production)
    for i in range(n_prod):
        q_1[:, i] = q_CRM_perproducer(injection, time, gains[i], taus[i])
        q_2[:, i] = q_CRM_perproducer(injection, time, 0.5 * gains[i], taus[i])
    assert not np.isnan(q_1).flatten().any(), "No NaNs"
    assert not np.isnan(q_1).flatten().any(), "No NaNs"
    assert np.allclose(q_1, 2.0 * q_2), "Double gains -> double prod"


def test_q_bhp_nonan(reservoir_simulation_data):
    "q_BHP functions"
    production = reservoir_simulation_data[1]
    _, nprod = production.shape
    pressure = production.copy()
    rng = np.random.default_rng(42)
    producer_gains = rng.normal(0, 1, nprod)
    q = q_bhp(pressure[:, 0], pressure, producer_gains)
    assert not np.isnan(q).any(), "No NaNs among results"


def test_q_bhp():
    """Test bottomhole pressure influencing production."""
    n_time = 5
    n_prod = 2
    pressure = np.ones((n_time, n_prod))
    rng = np.random.default_rng(14210)
    producer_gains = rng.random(n_prod)
    q = q_bhp(pressure[:, 0], pressure, producer_gains)
    assert np.allclose(q, 0), "no pressure change -> no prod"
    pressure[-1] = 0
    producer_gains = np.ones(n_prod)
    q = q_bhp(pressure[:, 0], pressure, producer_gains)
    assert np.allclose(q[-1], 2), "pressure drop -> increase production"
    pressure[-1] = 2
    producer_gains = np.ones(n_prod)
    q = q_bhp(pressure[:, 0], pressure, producer_gains)
    assert np.allclose(q[-1], -2), "pressure increase -> drop production"


@pytest.mark.parametrize("crm", ["CRM", "CrmInjector", "CRMCompensated"])
@pytest.mark.parametrize(("primary", "tau_selection", "constraints"), test_args)
class TestInstantiate:
    def test_init(self, primary, tau_selection, constraints, crm):
        Model = MODELS[crm]
        Model(primary, tau_selection, constraints)

    def test_init_fails(self, primary, tau_selection, constraints, crm):
        Model = MODELS[crm]
        with pytest.raises(TypeError):
            Model(primary="yes", tau_selection=tau_selection, constraints=constraints)
        with pytest.raises(ValueError, match="Constraint"):
            Model(primary=primary, tau_selection=tau_selection, constraints="negative")
        with pytest.raises(ValueError, match="tau"):
            Model(primary=primary, tau_selection="per-Bob", constraints=constraints)


@pytest.mark.parametrize("tau_selection", tau_selection)
@pytest.mark.parametrize("primary", primary)
class TestPredict:
    def test_predict(self, reservoir_simulation_data, trained_model, primary, tau_selection):
        injection, _production, time = reservoir_simulation_data
        crm = trained_model(primary=primary, tau_selection=tau_selection)

        prediction1 = crm.predict()
        prediction2 = crm.predict(injection, time)
        prediction3 = crm.predict(connections={"gains": crm.gains})
        assert prediction1 == pytest.approx(prediction2, abs=1.0)
        assert prediction2 == pytest.approx(prediction3, abs=1)

        primary_str = "primary" if primary else "noprimary"

        assert prediction1 == pytest.approx(
            np.genfromtxt(
                f"{data_dir}prediction_{primary_str}_{tau_selection}.csv", delimiter=","
            ),
            abs=5.0,
            rel=1e-2,
        )

    def test_predict_untrained(self, reservoir_simulation_data, primary, tau_selection):
        """Test predicting from gains in as a guess with no prior fitting."""
        crm = CRM(primary=primary, tau_selection=tau_selection)
        injection, production, time = reservoir_simulation_data
        n_inj = injection.shape[1]
        n_prod = production.shape[1]
        if tau_selection == "per-producer":
            tau = np.full(n_prod, 21.1)
        else:
            tau = np.full((n_inj, n_prod), 21.1)
        connections = {
            "gains": np.ones((n_inj, n_prod)),
            "tau": tau,
            "gains_producer": np.ones(n_prod),
            "tau_producer": np.full(n_prod, 20.0),
        }
        prediction = crm.predict(injection, time, connections=connections, production=production)
        assert np.all(prediction >= 0)
        if not primary:
            connections = {
                "gains": np.ones((n_inj, n_prod)),
                "tau": tau,
            }
            prediction = crm.predict(
                injection, time, connections=connections, production=production
            )
            assert np.all(prediction >= 0)

    def test_predict_fails(self, reservoir_simulation_data, trained_model, primary, tau_selection):
        injection, _production, time = reservoir_simulation_data
        crm = trained_model(primary, tau_selection)
        with pytest.raises(
            TypeError, match="Either both or neither of injection or time must be specified"
        ):
            crm.predict(injection)
        with pytest.raises(ValueError, match="number of steps"):
            crm.predict(injection, time[:-1])

    def test_set_connections(
        self, reservoir_simulation_data, trained_model, primary, tau_selection
    ):
        injection, production, time = reservoir_simulation_data
        crm = trained_model(primary=primary, tau_selection=tau_selection)
        crm2 = CRM(primary=primary, tau_selection=tau_selection)
        crm2.set_connections(
            gains=crm.gains,
            tau=crm.tau,
            gains_producer=crm.gains_producer,
            tau_producer=crm.tau_producer,
        )
        crm2.set_connections()  # no-op, hopefully
        prediction2 = crm2.predict(injection, time, production=production)
        assert crm.predict(injection, time) == pytest.approx(prediction2)
        assert production.shape == prediction2.shape

    def test_residual(self, reservoir_simulation_data, trained_model, primary, tau_selection):
        injection, production, time = reservoir_simulation_data
        crm = trained_model(primary=primary, tau_selection=tau_selection)
        q_hat = crm.predict(injection, time)
        resid1 = production - q_hat
        resid2 = crm.residual(production, injection, time)
        resid3 = crm.residual()
        assert resid1 == pytest.approx(resid2)
        assert resid1 == pytest.approx(resid3)
        assert resid1.shape == (len(time), production.shape[-1])


@pytest.mark.parametrize(("primary", "tau_selection", "constraints"), test_args)
class TestFit:
    def test_validate_timeseries(
        self, reservoir_simulation_data, primary, tau_selection, constraints
    ):
        injection, production, time = reservoir_simulation_data
        crm = CRM(primary, tau_selection, constraints)
        with pytest.raises(ValueError, match="same number"):
            crm.set_rates(production[:-5], injection, time)
        with pytest.raises(ValueError, match="same number"):
            crm.set_rates(production, injection[:-5], time)
        with pytest.raises(ValueError, match="same number"):
            crm.set_rates(production, injection, time[:-5])
        prod_bad = production.copy()
        prod_bad[4, 0] = -1
        with pytest.raises(ValueError, match="negative"):
            crm.set_rates(prod_bad, injection, time)
        prod_bad[4, 0] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            crm.set_rates(prod_bad, injection, time)
        inj_bad = injection.copy()
        inj_bad[2, 2] = -1
        with pytest.raises(ValueError, match="negative"):
            crm.set_rates(production, inj_bad, time)
        inj_bad[2, 2] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            crm.set_rates(production, inj_bad, time)
        time_bad = time.copy()
        time_bad[0] = -1
        with pytest.raises(ValueError, match="negative"):
            crm.set_rates(time=time_bad)
        time_bad[0] = np.nan
        with pytest.raises(ValueError, match="NaN"):
            crm.set_rates(time=time_bad)

    def test_fit_fails(self, reservoir_simulation_data, primary, tau_selection, constraints):
        crm = CRM(primary, tau_selection, constraints)
        injection, production, time = reservoir_simulation_data

        with pytest.raises(TypeError, match=r"missing .* positional argument"):
            crm.fit(production)
        with pytest.raises(TypeError, match=r"missing .* positional argument"):
            crm.fit(production, injection)
        with pytest.raises(ValueError, match="same number of timesteps"):
            crm.fit(production[:-1], injection, time)
        with pytest.raises(ValueError, match="same number of timesteps"):
            crm.fit(production, injection[:-1], time)
        with pytest.raises(ValueError, match="same number of timesteps"):
            crm.fit(production, injection, time[:-1])
        with pytest.raises(ValueError, match="production"):
            crm.fit(production[:-1], injection, None)
        crm.constraints = "sum-to-one injector"
        with pytest.raises(NotImplementedError):
            crm.fit(production, injection, time)
        crm.constraints = ""
        with pytest.raises(ValueError, match="constrain"):
            crm.fit(production, injection, time)

    @pytest.mark.slow
    @pytest.mark.parametrize("random", [True, False])
    def test_fit_serial(
        self, reservoir_simulation_data, primary, tau_selection, constraints, random
    ):
        injection, production, time = reservoir_simulation_data
        crm = CRM(primary, tau_selection, constraints)
        crm.fit(
            production,
            injection,
            time,
            num_cores=1,
            options={"maxiter": 3},
            random=random,
        )

    @pytest.mark.parametrize("random", [True, False])
    def test_fit_parallel(
        self, reservoir_simulation_data, primary, tau_selection, constraints, random
    ):
        injection, production, time = reservoir_simulation_data
        crm = CRM(primary, tau_selection, constraints)
        crm.fit(
            production,
            injection,
            time,
            num_cores=4,
            options={"maxiter": 3},
            random=random,
        )

    @pytest.mark.slow
    @pytest.mark.parametrize("random", [True, False])
    def test_fit_initial_guess(
        self, reservoir_simulation_data, primary, tau_selection, constraints, random
    ):
        injection, production, time = reservoir_simulation_data
        crm = CRM(primary, tau_selection, constraints)
        crm.set_rates(production, injection, time)
        crm.set_rates()  # no-op
        x0 = crm._get_initial_guess(tau_selection)
        crm.fit(
            production,
            injection,
            time,
            random=random,
            initial_guess=x0,
            options={"maxiter": 3},
        )


@pytest.mark.parametrize("primary", primary)
class TestExport:
    def test_to_excel(self, trained_model, primary, tmpdir):
        crm = trained_model(primary)
        crm.to_excel(tmpdir + "/test.xlsx")

    def test_to_excel_fails(self, trained_model, primary, tmpdir):
        crm = trained_model(primary)
        with pytest.raises(TypeError, match=r"missing .* argument"):
            crm.to_excel()
        crm2 = CRM(primary)
        with pytest.raises(ValueError, match="Model has not been trained"):
            crm2.to_excel(tmpdir + "/test.xlsx")

    def test_to_pickle(self, trained_model, primary, tmpdir):
        crm = trained_model(primary)
        crm.to_pickle(tmpdir + "/test.pkl")

    def test_to_pickle_fails(self, trained_model, primary):
        crm = trained_model(primary)
        with pytest.raises(TypeError, match=r"missing .* argument"):
            crm.to_pickle()


@pytest.mark.parametrize(("primary", "tau_selection", "constraints"), test_args)
class TestCompensated:
    @pytest.mark.parametrize("random", [True, False])
    @pytest.mark.parametrize("num_cores", [1, 4])
    @pytest.mark.parametrize("initial_guess", [True, None])
    def test_fit(
        self,
        reservoir_simulation_data,
        primary,
        tau_selection,
        constraints,
        random,
        num_cores,
        initial_guess,
    ):
        injection, production, time = reservoir_simulation_data
        crm = CrmCompensated(primary, tau_selection, constraints)
        crm.set_rates(production, injection, time)
        pressure = np.ones_like(production)
        if initial_guess:
            initial_guess = crm._get_initial_guess(random=random)
        crm.fit(
            production,
            pressure,
            injection,
            time,
            initial_guess,
            num_cores=num_cores,
            options={"maxiter": 3},
            random=random,
        )
        prediction1 = crm.predict()
        prediction2 = crm.predict(injection, time)
        assert prediction1 == pytest.approx(prediction2)
        prediction3 = crm.predict(injection, time, pressure=pressure)
        assert prediction3 == pytest.approx(prediction1)

    def test_fit_fails(
        self,
        reservoir_simulation_data,
        primary,
        tau_selection,
        constraints,
    ):
        crm = CrmCompensated(primary, tau_selection, constraints)
        injection, production, time = reservoir_simulation_data
        pressure = np.ones_like(production)

        with pytest.raises(ValueError, match="same number of timesteps"):
            crm.fit(production, pressure[:-1], injection, time)
        with pytest.raises(ValueError, match="production and pressure"):
            crm.fit(production, pressure[:-1], injection, None)
        with pytest.raises(ValueError, match="injection and pressure"):
            crm.fit(None, pressure[:-1], injection, None)


@pytest.mark.parametrize("tau_selection", tau_selection)
@pytest.mark.parametrize("primary", primary)
class TestPredictCompensated:
    def test_predict(
        self, reservoir_simulation_data, trained_compensated_model, primary, tau_selection
    ):
        injection, _production, time = reservoir_simulation_data
        crm = trained_compensated_model(primary=primary, tau_selection=tau_selection)

        prediction1 = crm.predict()
        prediction2 = crm.predict(injection, time)
        prediction3 = crm.predict(connections={"gains": crm.gains})
        assert prediction1 == pytest.approx(prediction2, abs=1.0)
        assert prediction2 == pytest.approx(prediction3, abs=1)

        # primary_str = "primary" if primary else "noprimary"
        # assert prediction1 == pytest.approx(
        #     np.genfromtxt(
        #         f"{data_dir}prediction_{primary_str}_{tau_selection}.csv", delimiter=","
        #     ),
        #     abs=5.0,
        #     rel=1e-2,
        # )

    def test_predict_untrained(self, reservoir_simulation_data, primary, tau_selection):
        """Test predicting from gains in as a guess with no prior fitting."""
        crm = CRM(primary=primary, tau_selection=tau_selection)
        injection, production, time = reservoir_simulation_data
        n_inj = injection.shape[1]
        n_prod = production.shape[1]
        if tau_selection == "per-producer":
            tau = np.full(n_prod, 21.1)
        else:
            tau = np.full((n_inj, n_prod), 21.1)
        connections = {
            "gains": np.ones((n_inj, n_prod)),
            "tau": tau,
            "gains_producer": np.ones(n_prod),
            "tau_producer": np.full(n_prod, 20.0),
        }
        prediction = crm.predict(injection, time, connections=connections, production=production)
        assert np.all(prediction >= 0)
        if not primary:
            connections = {
                "gains": np.ones((n_inj, n_prod)),
                "tau": tau,
            }
            prediction = crm.predict(
                injection, time, connections=connections, production=production
            )
            assert np.all(prediction >= 0)

    def test_predict_fails(
        self, reservoir_simulation_data, trained_compensated_model, primary, tau_selection
    ):
        injection, _production, time = reservoir_simulation_data
        crm = trained_compensated_model(primary, tau_selection)
        with pytest.raises(
            TypeError, match="Either both or neither of injection or time must be specified"
        ):
            crm.predict(injection)
        with pytest.raises(ValueError, match="number of steps"):
            crm.predict(injection, time[:-1])

    def test_residual(
        self, reservoir_simulation_data, trained_compensated_model, primary, tau_selection
    ):
        injection, production, time = reservoir_simulation_data
        crm = trained_compensated_model(primary=primary, tau_selection=tau_selection)
        q_hat = crm.predict(injection, time)
        resid1 = production - q_hat
        resid2 = crm.residual(production, injection, time)
        resid3 = crm.residual()
        assert resid1 == pytest.approx(resid2)
        assert resid1 == pytest.approx(resid3)
        assert resid1.shape == (len(time), production.shape[-1])


@pytest.mark.parametrize("tau_selection", tau_selection)
@pytest.mark.parametrize(
    ("constraint", "total"),
    [("sum-to-one", 1.0), ("sum up-to one", 0.7), ("up-to one", 1.2), ("positive", 1.4)],
)
def test_injector_gain_allocation(tau_selection, constraint, total):
    time = np.arange(20.0)
    injection = np.ones((time.size, 1))
    response = q_CRM_perpair(injection, time, np.ones(1), np.ones(1))
    gains = total * np.array([0.25, 0.75])
    production = response[:, None] * gains
    crm = CrmInjector(False, tau_selection, constraint)
    crm.fit(production, injection, time)

    np.testing.assert_allclose(crm.gains.sum(axis=0), total, atol=1e-3)
    np.testing.assert_allclose(crm.gains[:, 0], gains, atol=1e-3)


@pytest.mark.parametrize("constraint", ["sum-to-one", "sum up-to one"])
@pytest.mark.parametrize("num_cores", [1, 2])
def test_injector_gain_limits(constraint, num_cores):
    time = np.arange(20.0)
    injection = np.column_stack((time % 2, time % 3))
    production = np.full((time.size, 3), 2.0)
    crm = CrmInjector(True, "per-pair", constraint)
    crm.fit(production, injection, time, num_cores=num_cores)
    assert np.all(crm.gains >= 0)
    totals = crm.gains.sum(axis=0)
    if constraint == "sum-to-one":
        np.testing.assert_allclose(totals, 1, atol=1e-6)
    else:
        assert np.all(totals <= 1 + 1e-6)


def test_injector_reservoir_limits(reservoir_simulation_data):
    injection, production, time = reservoir_simulation_data
    crm = CrmInjector(constraints="sum up-to one")
    crm.fit(production[:30], injection[:30], time[:30])
    assert np.all(crm.gains.sum(axis=0) <= 1 + 1e-6)


def test_injector_rejects_infeasible_fit():
    crm = CrmInjector(False, "per-pair", "sum-to-one")
    guess = np.ones((2, 2))
    with pytest.raises(RuntimeError, match="Injector gain"):
        crm.fit(
            np.ones((5, 2)),
            np.ones((5, 1)),
            np.arange(5.0),
            initial_guess=guess,
            options={"maxiter": 0},
        )


@pytest.mark.parametrize("constraint", ["sum-to-one", "sum up-to one"])
@pytest.mark.parametrize("with_primary", [True, False])
@pytest.mark.parametrize("selection", tau_selection)
def test_injector_analytic_fit(monkeypatch, constraint, with_primary, selection):
    minimize = optimize.minimize
    results = []

    def record_fit(*args, **kwargs):
        result = minimize(*args, **kwargs)
        assert result.success, result.message
        results.append(result)
        return result

    monkeypatch.setattr(optimize, "minimize", record_fit)
    time = np.arange(20.0)
    injection = np.column_stack((time % 2, time % 3)) * 10
    production = injection @ np.array([[0.4, 0.6], [0.7, 0.3]]) + 1
    width = 2 + (2 if selection == "per-pair" else 1) + 2 * with_primary
    guess = np.full((2, width), 0.5)
    totals = []
    for kwargs in ({}, {"jac": None}):
        crm = CrmInjector(with_primary, selection, constraint)
        crm.fit(
            production,
            injection,
            time,
            initial_guess=guess,
            options={"ftol": 1e-10, "maxiter": 300},
            **kwargs,
        )
        totals.append(crm.gains.sum(axis=0))

    analytic, numeric = results
    assert analytic.nfev < numeric.nfev
    np.testing.assert_allclose(analytic.fun, numeric.fun, atol=1e-6)
    np.testing.assert_allclose(totals[0], totals[1], atol=1e-4)


def test_injector_custom_gradient():
    calls = []

    def jac(x):
        calls.append(x.copy())
        return np.zeros_like(x)

    time = np.arange(5.0)
    rates = np.ones((time.size, 1))
    crm = CrmInjector(True, "per-pair", "sum-to-one")
    crm.fit(rates, rates, time, initial_guess=np.ones((1, 4)), jac=jac)
    assert calls


def test_injector_custom_response_fallback():
    crm = CrmInjector(False, "per-pair", "sum up-to one")

    def custom_response(injection, _time, gains, _taus):
        return 2 * injection @ gains

    crm.q_CRM = custom_response
    rates = np.ones((5, 1))
    crm.fit(rates, rates, np.arange(5.0))
    np.testing.assert_allclose(crm.gains, 0.5, atol=1e-6)


@pytest.mark.parametrize(("constraint", "total"), [("sum-to-one", 1.0), ("sum up-to one", 0.7)])
@pytest.mark.parametrize("selection", tau_selection)
@pytest.mark.parametrize("with_primary", primary)
def test_compensated_injector_balance(constraint, total, selection, with_primary):
    time = np.arange(30.0)
    injection = np.column_stack((time % 4 + 1, time % 5 + 2))
    pressure = np.column_stack((100 - time, 100 - time))
    gains = total * np.array([[0.2, 0.3], [0.8, 0.7]])
    production = np.column_stack(
        [q_CRM_perpair(injection, time, row, np.ones(2)) for row in gains]
    )
    production[1:] += 2.0
    if with_primary:
        production += production[0] * np.exp(-time[:, None] / 2)
    crm = CrmCompensated(with_primary, selection, constraint, constraint_axis="injector")
    crm.fit(production, pressure, injection, time, options={"ftol": 1e-11, "maxiter": 300})
    np.testing.assert_allclose(crm.gains.sum(axis=0), total, atol=1e-4)
    np.testing.assert_allclose(crm.gain_pressure.sum(axis=1), 2.0, atol=1e-4)
    np.testing.assert_allclose(crm.predict(), production, atol=1e-4)


def test_compensated_invalid_constraint_axis():
    with pytest.raises(ValueError, match="constraint_axis"):
        CrmCompensated(constraint_axis="invalid")


@pytest.mark.parametrize("axis", ["producer", "injector"])
def test_compensated_analytic_fit(monkeypatch, axis):
    time = np.arange(20.0)
    injection = np.column_stack((time % 4 + 1, time % 5 + 2))
    pressure = np.column_stack((100 - time, 100 - time + time % 3))
    production = injection + 2
    minimize = optimize.minimize
    results = []

    def record_fit(*args, **kwargs):
        result = minimize(*args, **kwargs)
        assert result.success, result.message
        results.append(result)
        return result

    monkeypatch.setattr(optimize, "minimize", record_fit)
    evaluations = []
    losses = []
    for kwargs in ({}, {"jac": None}):
        results.clear()
        crm = CrmCompensated(False, "per-pair", "sum-to-one", constraint_axis=axis)
        crm.fit(production, pressure, injection, time, options={"ftol": 1e-10}, **kwargs)
        evaluations.append(sum(result.nfev for result in results))
        losses.append(np.sum((crm.predict() - production) ** 2))

    assert evaluations[0] < evaluations[1]
    np.testing.assert_allclose(losses[0], losses[1], atol=1e-6)


@pytest.mark.parametrize("model", [CRM, CrmCompensated])
@pytest.mark.parametrize("axis", ["producer", "injector"])
@pytest.mark.parametrize("constraint", ["up-to one", "sum up-to one"])
def test_gain_caps(model, axis, constraint):
    time = np.arange(20.0)
    injection = np.column_stack((time % 2, time % 3))
    production = np.repeat((2 * injection.sum(axis=1))[:, None], 3, axis=1)
    crm = model(False, constraints=constraint, constraint_axis=axis)
    crm.q_CRM = lambda injection, _time, gains, _taus: injection @ gains
    pressure = [np.ones_like(production)] if model is CrmCompensated else []
    crm.fit(production, *pressure, injection, time)
    if constraint == "up-to one":
        np.testing.assert_allclose(crm.gains, 1, atol=1e-6)
    else:
        np.testing.assert_allclose(
            crm.gains.sum(axis=1 if axis == "producer" else 0), 1, atol=1e-6
        )


@pytest.mark.parametrize("model", [CRM, CrmCompensated, CrmInjector])
def test_producer_shutins_requires_boolean(model):
    assert model().producer_shutins is False
    with pytest.raises(TypeError, match="producer_shutins must be a boolean"):
        model(producer_shutins="False")


@pytest.mark.parametrize("model", [CRM, CrmCompensated, CrmInjector])
@pytest.mark.parametrize("finite_difference", [False, True])
def test_producer_shutins(model, finite_difference):
    time = np.arange(16.0)
    injection = (1 + time % 3)[:, None]
    response = q_CRM_perpair(injection, time, np.ones(1), np.ones(1))
    expected = response[:, None] * [0.4, 0.5]
    production = expected.copy()
    production[3:9, 0] = 0
    production[10:14, 1] = 0
    pressure = [np.ones_like(production)] if model is CrmCompensated else []
    guess = np.array([[0.3, 1.0], [0.6, 1.0]])
    if pressure:
        guess = np.pad(guess, ((0, 0), (0, 2)))
    options = {"jac": None} if finite_difference else {}
    for shutins in (True, False):
        crm = model(primary=False, constraints="sum up-to one", producer_shutins=shutins)
        crm.fit(
            production,
            *pressure,
            injection,
            time,
            initial_guess=guess.copy(),
            options={"ftol": 1e-12},
            **options,
        )
        if shutins:
            np.testing.assert_allclose(crm.predict(), expected, atol=1e-6)
            np.testing.assert_allclose(crm.residual(), production - expected, atol=1e-6)
        else:
            assert not np.allclose(crm.predict(), expected)
