//! The coefficients of the Lorig-Pagliarani-Pascucci expansions of the Heston
//! implied volatility, translated by a script from
//! `ql/pricingengines/vanilla/hestonexpansionengine.cpp` (whose formulas come
//! out of the authors' Mathematica notebook). Repeated terms are shared.

#![expect(clippy::too_many_lines, reason = "generated formulas")]

use rustingale_core::{Real, Time};

/// What the coefficients depend on.
#[derive(Clone, Copy)]
pub(super) struct Inputs {
    pub t: Time,
    pub kappa: Real,
    pub theta: Real,
    pub sigma: Real,
    pub v0: Real,
    pub rho: Real,
}

/// Coefficient of the power 0 of the log-moneyness, order 2.
pub(super) fn lpp2_z0(inputs: &Inputs) -> Real {
    let Inputs {
        t,
        kappa,
        theta,
        sigma,
        v0,
        rho,
    } = *inputs;
    let ekt = (kappa * t).exp();
    let e2kt = ekt * ekt;
    let e3kt = e2kt * ekt;
    let c1 = sigma.powi(2);
    let c2 = 4.0 * ekt;
    let c3 = kappa * t;
    let c4 = theta - v0;
    let c5 = 2.0 * kappa * t;
    let c6 = 2.0 * v0;
    let c7 = ekt - 1.0;
    let c8 = (1.0 + ekt * (c3 - 1.0)) * theta + c7 * v0;
    let c9 = kappa.powi(2);
    let c10 = 2.0 + c3;
    let c11 = (c10 + ekt * (c3 - 2.0)) * theta + (c7 - c3) * v0;
    let c12 = rho.powi(2);
    let c13 = c3 * theta;
    let c14 = c13 - theta + c4 / ekt + v0;
    let c15 = c11.powi(2);
    let c16 = theta - c6
        + e2kt * (-5.0 * theta + c5 * theta + c6 + 8.0 * c12 * ((c3 - 3.0) * theta + v0))
        + c2 * (theta + c13 - c3 * v0
            + c12 * ((6.0 + c3 * (4.0 + c3)) * theta - (2.0 + c3 * c10) * v0));
    (4.0 * c1
        * kappa
        * (-theta - c2 * (theta + c3 * c4) + e2kt * ((5.0 - c5) * theta - c6) + c6)
        * c8
        + 128.0 * ekt * kappa.powi(3) * c8.powi(2)
        + 32.0 * sigma * ekt * c9 * rho * c8 * c11
        + c1 * ekt * c12 * c14 * c15
        + 48.0 * c1 * e2kt * c9 * c12 * c15 / c8
        - c1 * c12 * c8 * c15
        + 2.0 * c1 * kappa * c8 * c16
        - 8.0 * c1 * c9 * c8 * c16 / c14)
        / (128.0 * e3kt * kappa.powi(5) * t.powi(2) * (c14 / c3).powf(1.5))
}

/// Coefficient of the power 1 of the log-moneyness, order 2.
pub(super) fn lpp2_z1(inputs: &Inputs) -> Real {
    let Inputs {
        t,
        kappa,
        theta,
        sigma,
        v0,
        rho,
    } = *inputs;
    let ekt = (kappa * t).exp();
    let e2kt = ekt * ekt;
    let c1 = sigma * rho;
    let c2 = 2.0 * ekt;
    let c3 = c1 * t;
    let c4 = 2.0 + c3;
    let c5 = ekt - 1.0;
    let c6 = kappa.powi(2);
    let c7 = c3 - 4.0;
    let c8 = kappa * t;
    c1 * (c2 * kappa.powi(3) * t.powi(2) * theta * ((2.0 + c2 + c3) * theta - c4 * v0)
        - sigma * c5.powi(2) * rho * (4.0 * theta - v0) * v0
        - 2.0 * c5 * kappa * (2.0 * theta - v0) * (c5 * (c3 - 2.0) * theta + (c2 - 2.0 + c3) * v0)
        + c6 * t
            * (c5 * (c7 + ekt * (c3 - 12.0)) * theta.powi(2)
                + 2.0 * (4.0 * e2kt - 4.0 + c3 + 3.0 * sigma * ekt * rho * t) * theta * v0
                - (c7 + c2 * c4) * v0.powi(2)))
        / (8.0
            * c6
            * t
            * ((c8 * theta - theta + (theta - v0) / ekt + v0) / c8).sqrt()
            * ((1.0 + ekt * (c8 - 1.0)) * theta + c5 * v0).powi(2))
}

/// Coefficient of the power 2 of the log-moneyness, order 2.
pub(super) fn lpp2_z2(inputs: &Inputs) -> Real {
    let Inputs {
        t,
        kappa,
        theta,
        sigma,
        v0,
        rho,
    } = *inputs;
    let ekt = (kappa * t).exp();
    let e2kt = ekt * ekt;
    let c1 = kappa * t;
    let c2 = c1 * theta;
    let c3 = c2 - theta + (theta - v0) / ekt + v0;
    let c4 = rho.powi(2);
    let c5 = 2.0 + c1;
    let c6 = 2.0 * v0;
    sigma.powi(2)
        * (c3 / c1).sqrt()
        * (-12.0 * c4 * ((c5 + ekt * (c1 - 2.0)) * theta + (ekt - 1.0 - c1) * v0).powi(2)
            + c3 * (theta - c6
                + e2kt
                    * (-5.0 * theta
                        + 2.0 * kappa * t * theta
                        + c6
                        + 8.0 * c4 * ((c1 - 3.0) * theta + v0))
                + 4.0
                    * ekt
                    * (theta + c2 - c1 * v0
                        + c4 * ((6.0 + c1 * (4.0 + c1)) * theta - (2.0 + c1 * c5) * v0))))
        / (16.0 * e2kt * c3.powi(4))
}

/// Coefficient of the power 0 of the log-moneyness, order 3.
pub(super) fn lpp3_z0(inputs: &Inputs) -> Real {
    let Inputs {
        t,
        kappa,
        theta,
        sigma,
        v0,
        rho,
    } = *inputs;
    let ekt = (kappa * t).exp();
    let e2kt = ekt * ekt;
    let e3kt = e2kt * ekt;
    let e4kt = e2kt * e2kt;
    let c1 = sigma.powi(2);
    let c2 = kappa.powi(3);
    let c3 = 4.0 * ekt;
    let c4 = kappa * t;
    let c5 = theta - v0;
    let c6 = c4 * c5;
    let c7 = theta + c6;
    let c8 = 2.0 * kappa * t;
    let c9 = 2.0 * v0;
    let c10 = -theta - c3 * c7 + e2kt * ((5.0 - c8) * theta - c9) + c9;
    let c11 = ekt - 1.0;
    let c12 = (1.0 + ekt * (c4 - 1.0)) * theta + c11 * v0;
    let c13 = c12.powi(2);
    let c14 = sigma.powi(3);
    let c15 = kappa.powi(2);
    let c16 = -2.0 * theta;
    let c17 = c4 * theta;
    let c18 = 2.0 * ekt;
    let c19 = 2.0 + c4;
    let c20 = 2.0 * theta;
    let c21 = 3.0 * kappa;
    let c22 = c21 * t;
    let c23 = 3.0 * v0;
    let c24 = kappa.powi(4);
    let c25 = c4 - 2.0;
    let c26 = (c19 + ekt * c25) * theta + (c11 - c4) * v0;
    let c27 = 24.0 * c1;
    let c28 = rho.powi(2);
    let c29 = c17 - theta + c5 / ekt + v0;
    let c30 = c26.powi(2);
    let c31 = rho.powi(3);
    let c32 = c26.powi(3);
    let c33 = 3.0 * c14;
    let c34 = 4.0 * c28;
    let c35 = c4 - 3.0;
    let c36 = 2.0 + c8;
    let c37 = t.powi(2);
    let c38 = c15 * c37;
    let c39 = 2.0 * c28;
    let c40 = 12.0 * ekt * c2 * c28 * c37;
    let c41 = c11.powi(2);
    let c42 = c11 * kappa;
    let c43 = 8.0 * c28;
    let c44 = t * theta;
    let c45 = 2.0 * c15 * t;
    let c46 = c28 * t;
    let c47 = c46 * theta;
    let c48 = 3.0 + c28 * (12.0 + c44);
    let c49 = 6.0 + c44;
    let c50 = v0.powi(2);
    let c51 = theta
        * (c40 + 8.0 * c41 * c28 * theta
            - c42 * (3.0 + c43 * t * theta + ekt * (15.0 + c43 * (9.0 + c44)))
            + c45 * (c47 + c18 * c48 + e2kt * c48))
        - 2.0
            * (6.0 * ekt * c2 * c28 * c37
                + 4.0 * c41 * c28 * theta
                + c45 * (c47 + ekt * (3.0 + c28 * c49))
                - c42 * (3.0 + 6.0 * c28 * t * theta + ekt * (3.0 + c39 * c49)))
            * v0
        + c39 * (1.0 - ekt + c4).powi(2) * c50;
    let c52 = 12.0 * c14;
    let c53 = c4 * v0;
    let c54 = c20 + c17 - v0 - c53 + ekt * (c25 * theta + v0);
    let c55 = theta - c9;
    let c56 = -5.0 * theta + c8 * theta + c9;
    let c57 = c35 * theta + v0;
    let c58 = c28 * ((6.0 + c4 * (4.0 + c4)) * theta - (2.0 + c4 * c19) * v0);
    let c59 = c55 + e2kt * (c56 + c34 * c57) + c18 * (2.0 * c7 + c58);
    let c60 = c55 + e2kt * (c56 + c43 * c57) + c3 * (theta + c17 - c53 + c58);
    let c61 = 3.0 * ekt;
    let c62 = theta.powi(2);
    let c63 = 2.0 * c50;
    let c64 = t * v0;
    let c65 = 64.0 * c28;
    let c66 = 4.0 * t * v0;
    let c67 = 1.0 + c28;
    let c68 = 3.0 * t;
    let c69 = c68 * v0;
    let c70 = 3.0 * c55 * (c19 * theta - (1.0 + c4) * v0)
        + c61
            * (6.0 * c62 + theta * v0 - c63
                + kappa
                    * (13.0 * t * c62 + theta * (8.0 - 18.0 * t * v0) + 4.0 * v0 * (c64 - 3.0))
                + 4.0 * c15 * t * (theta + t * c62 - 2.0 * t * theta * v0 + v0 * (c64 - 2.0)))
        + 3.0
            * e3kt
            * (10.0 * c62 + c45 * theta * (6.0 + c43 + c44) - 9.0 * theta * v0
                + c63
                + kappa * (-9.0 * t * c62 + 4.0 * (3.0 + c34) * v0 + theta * (-40.0 - c65 + c66)))
        + e2kt
            * (-54.0 * c62 + 8.0 * c24 * c28 * t.powi(3) * c5 + 39.0 * theta * v0 - 6.0 * c50
                + 24.0 * c2 * c37 * (theta + c39 * theta - c67 * v0)
                + 6.0 * c15 * t * (c68 * c62 - 8.0 * c67 * v0 + theta * (16.0 + 24.0 * c28 - c69))
                - c21 * (5.0 * t * c62 + c9 * (c43 + c69) - theta * (32.0 + c65 + 17.0 * t * v0)));
    (96.0 * c1 * ekt * c2 * c10 * c12
        + 3072.0 * e2kt * kappa.powi(5) * c13
        + 96.0
            * c14
            * ekt
            * c15
            * rho
            * c12
            * (c16 - c17 - c18 * c19 * (c20 + c6)
                + e2kt * ((10.0 - c22) * theta - c23)
                + c23
                + c8 * v0)
        + 768.0 * sigma * e2kt * c24 * rho * c12 * c26
        + 6.0 * c14 * kappa * rho * c10 * c12 * c26
        + c27 * e2kt * c15 * c28 * c29 * c30
        + 1152.0 * c1 * e3kt * c24 * c28 * c30 / c12
        - c27 * ekt * c15 * c28 * c12 * c30
        + 80.0 * c14 * ekt * kappa * c31 * c32
        + c14 * ekt * c31 * c29 * c32
        - 1440.0 * c14 * e3kt * c2 * c31 * c32 / c13
        - 528.0 * c14 * e2kt * c15 * c31 * c32 / c12
        - c33 * c31 * c12 * c32
        + 384.0
            * c14
            * e2kt
            * c2
            * rho
            * ((c19 + c18 * c19.powi(2) + e2kt * (c22 - 10.0)) * theta
                + (3.0 * e2kt - 3.0 - c8 - c18 * kappa * t * c19) * v0)
        - 576.0
            * c14
            * e2kt
            * c2
            * rho
            * c26
            * ((1.0
                + e2kt * (c8 - 5.0 + c34 * c35)
                + c18 * (c36 + c28 * (6.0 + 4.0 * kappa * t + c38)))
                * theta
                + 2.0 * (e2kt * (1.0 + c39) - 1.0 - ekt * (c8 + c28 * (c36 + c38))) * v0)
            / c12
        + c14 * rho * c12 * c26 * c51
        - 40.0 * c14 * kappa * rho * c12 * c26 * c51 / c29
        - c52 * kappa * rho * c12 * c54 * c59
        + 288.0 * c14 * c15 * rho * c12 * c54 * c59 / c29
        + 48.0 * c1 * ekt * c2 * c12 * c60
        - 192.0 * c1 * ekt * c24 * c12 * c60 / c29
        + c33 * kappa * rho * c12 * c26 * c60
        - c52 * c15 * rho * c12 * c26 * c60 / c29
        + 4.0 * c14 * kappa * rho * c12 * c70
        - 48.0 * c14 * c15 * rho * c12 * c70 / c29
        + 240.0
            * c14
            * e2kt
            * c15
            * rho
            * c26
            * (c40 * c5 + 2.0 * c41 * c28 * (c16 + v0).powi(2)
                - c42
                    * (8.0 * (1.0 + ekt) * c28 * t * c62
                        + c9 * (-3.0 - c61 * (1.0 + c34) + c39 * t * v0)
                        + theta * (3.0 - 12.0 * c28 * t * v0 + ekt * (15.0 + c28 * (72.0 - c66))))
                + c45
                    * (e2kt * theta * c48
                        + c46 * c5.powi(2)
                        + c18
                            * (c46 * c62 - 3.0 * (v0 + c39 * v0)
                                + theta * (3.0 + c28 * (12.0 - c64)))))
            / c12)
        / (3072.0 * e4kt * kappa.powi(7) * c37 * (c29 / c4).powf(1.5))
}

/// Coefficient of the power 1 of the log-moneyness, order 3.
pub(super) fn lpp3_z1(inputs: &Inputs) -> Real {
    let Inputs {
        t,
        kappa,
        theta,
        sigma,
        v0,
        rho,
    } = *inputs;
    let ekt = (kappa * t).exp();
    let e2kt = ekt * ekt;
    let e3kt = e2kt * ekt;
    let c1 = kappa.powi(4);
    let c2 = kappa * t;
    let c3 = 2.0 + c2;
    let c4 = c2 - 2.0;
    let c5 = ekt - 1.0;
    let c6 = (c3 + ekt * c4) * theta + (c5 - c2) * v0;
    let c7 = kappa.powi(3);
    let c8 = rho.powi(2);
    let c9 = (1.0 + ekt * (c2 - 1.0)) * theta + c5 * v0;
    let c10 = sigma.powi(2);
    let c11 = rho.powi(3);
    let c12 = c6.powi(3);
    let c13 = c2 * theta;
    let c14 = theta - v0;
    let c15 = c13 - theta + c14 / ekt + v0;
    let c16 = kappa.powi(2);
    let c17 = c9.powi(2);
    let c18 = 96.0 * sigma;
    let c19 = 4.0 * ekt;
    let c20 = 1.0 + c2;
    let c21 = 2.0 * kappa * t;
    let c22 = c21 - 5.0;
    let c23 = 2.0 * ekt;
    let c24 = c23 * kappa * t;
    let c25 = (1.0 + c19 * c20 + e2kt * c22) * theta + 2.0 * (e2kt - 1.0 - c24) * v0;
    let c26 = 12.0 * c10;
    let c27 = c26 * kappa * rho;
    let c28 = 3.0 * kappa;
    let c29 = 8.0 * c8;
    let c30 = c2 - 3.0;
    let c31 = t.powi(2);
    let c32 = c16 * c31;
    let c33 = c8 * (6.0 + 4.0 * kappa * t + c32);
    let c34 = 4.0 * c8;
    let c35 = 1.0 + c34;
    let c36 = 2.0 + c21;
    let c37 = c8 * (c36 + c32);
    let c38 = 2.0 * c8;
    let c39 = 12.0 * ekt * c7 * c8 * c31;
    let c40 = c5.powi(2);
    let c41 = c5 * kappa;
    let c42 = t * theta;
    let c43 = 2.0 * c16 * t;
    let c44 = c8 * t;
    let c45 = c44 * theta;
    let c46 = 3.0 + c8 * (12.0 + c42);
    let c47 = 6.0 + c42;
    let c48 = v0.powi(2);
    let c49 = ekt * c15;
    let c50 = 48.0 * c10;
    let c51 = c2 * v0;
    let c52 = 2.0 * v0;
    let c53 = theta - c52;
    let c54 = -5.0 * theta + c21 * theta + c52;
    let c55 = c30 * theta + v0;
    let c56 = c8 * ((6.0 + c2 * (4.0 + c2)) * theta - (2.0 + c2 * c3) * v0);
    let c57 = c53 + e2kt * (c54 + c29 * c55) + c19 * (theta + c13 - c51 + c56);
    let c58 = 3.0 * ekt;
    let c59 = theta.powi(2);
    let c60 = 2.0 * c48;
    let c61 = t * v0;
    let c62 = 64.0 * c8;
    let c63 = 4.0 * t * v0;
    let c64 = 1.0 + c8;
    let c65 = 3.0 * t;
    let c66 = c65 * v0;
    let c67 = 3.0 * c53 * (c3 * theta - c20 * v0)
        + c58
            * (6.0 * c59 + theta * v0 - c60
                + kappa
                    * (13.0 * t * c59 + theta * (8.0 - 18.0 * t * v0) + 4.0 * v0 * (c61 - 3.0))
                + 4.0 * c16 * t * (theta + t * c59 - 2.0 * t * theta * v0 + v0 * (c61 - 2.0)))
        + 3.0
            * e3kt
            * (10.0 * c59 + c43 * theta * (6.0 + c29 + c42) - 9.0 * theta * v0
                + c60
                + kappa * (-9.0 * t * c59 + 4.0 * (3.0 + c34) * v0 + theta * (-40.0 - c62 + c63)))
        + e2kt
            * (-54.0 * c59 + 8.0 * c1 * c8 * t.powi(3) * c14 + 39.0 * theta * v0 - 6.0 * c48
                + 24.0 * c7 * c31 * (theta + c38 * theta - c64 * v0)
                + 6.0 * c16 * t * (c65 * c59 - 8.0 * c64 * v0 + theta * (16.0 + 24.0 * c8 - c66))
                - c28 * (5.0 * t * c59 + c52 * (c29 + c66) - theta * (32.0 + c62 + 17.0 * t * v0)));
    let c68 = c39 * c14 + 2.0 * c40 * c8 * (-2.0 * theta + v0).powi(2)
        - c41
            * (8.0 * (1.0 + ekt) * c8 * t * c59
                + c52 * (-3.0 - c58 * c35 + c38 * t * v0)
                + theta * (3.0 - 12.0 * c8 * t * v0 + ekt * (15.0 + c8 * (72.0 - c63))))
        + c43
            * (e2kt * theta * c46
                + c44 * c14.powi(2)
                + c23 * (c44 * c59 - 3.0 * (v0 + c38 * v0) + theta * (3.0 + c8 * (12.0 - c61))));
    sigma
        * (768.0 * e2kt * c1 * rho * c6
            - 576.0 * sigma * e2kt * c7 * c8 * c6.powi(2) / c9
            - 10.0 * c10 * c11 * c12
            + 6.0 * c10 * kappa * c11 * c12 / c15
            - 3360.0 * c10 * e3kt * c7 * c11 * c12 / c9.powi(3)
            - 288.0 * c10 * e2kt * c16 * c11 * c12 / c17
            + 234.0 * c10 * ekt * kappa * c11 * c12 / c9
            - c18 * ekt * c7 * c25
            - c27 * c6 * c25
            - 192.0
                * c10
                * ekt
                * c16
                * rho
                * ((c3 + c23 * c3.powi(2) + e2kt * (c28 * t - 10.0)) * theta
                    + (3.0 * e2kt - 3.0 - c21 - c24 * c3) * v0)
            - c26
                * ekt
                * c16
                * rho
                * c6
                * ((1.0 + e2kt * (c22 + c29 * c30) + c19 * (c20 + c33)) * theta
                    + 2.0 * (e2kt * c35 - 1.0 - c23 * (c2 + c37)) * v0)
                / c9
            + 576.0
                * c10
                * ekt
                * c16
                * rho
                * c6
                * ((1.0 + e2kt * (c22 + c34 * c30) + c23 * (c36 + c33)) * theta
                    + 2.0 * (e2kt * (1.0 + c38) - 1.0 - ekt * (c21 + c37)) * v0)
                / c9
            + 5.0
                * c10
                * rho
                * c9
                * c6
                * (theta
                    * (c39 + 8.0 * c40 * c8 * theta
                        - c41 * (3.0 + c29 * t * theta + ekt * (15.0 + c29 * (9.0 + c42)))
                        + c43 * (c45 + c23 * c46 + e2kt * c46))
                    - 2.0
                        * (6.0 * ekt * c7 * c8 * c31
                            + 4.0 * c40 * c8 * theta
                            + c43 * (c45 + ekt * (3.0 + c8 * c47))
                            - c41 * (3.0 + 6.0 * c8 * t * theta + ekt * (3.0 + c38 * c47)))
                        * v0
                    + c38 * (1.0 - ekt + c2).powi(2) * c48)
                / c49
            - c50
                * kappa
                * rho
                * c9
                * (2.0 * theta + c13 - v0 - c51 + ekt * (c4 * theta + v0))
                * (c53 + e2kt * (c54 + c34 * c55) + c23 * (2.0 * (theta + c2 * c14) + c56))
                / c49
            + c18 * c7 * c9 * c57 / c15
            + 9.0 * c10 * kappa * rho * c9 * c6 * c57 / c49
            - c50 * ekt * c16 * rho * c67 / c9
            + c27 * c9 * c67 / c49
            + 240.0 * c10 * e2kt * c16 * rho * c6 * c68 / c17
            - 120.0 * c10 * ekt * kappa * rho * c6 * c68 / c9)
        / (1536.0 * e3kt * kappa.powi(6) * c31 * (c15 / c2).powf(1.5))
}

/// Coefficient of the power 2 of the log-moneyness, order 3.
pub(super) fn lpp3_z2(inputs: &Inputs) -> Real {
    let Inputs {
        t,
        kappa,
        theta,
        sigma,
        v0,
        rho,
    } = *inputs;
    let ekt = (kappa * t).exp();
    let e2kt = ekt * ekt;
    let e3kt = e2kt * ekt;
    let c1 = rho.powi(2);
    let c2 = sigma * rho * t;
    let c3 = 2.0 + c2;
    let c4 = theta.powi(2);
    let c5 = theta - v0;
    let c6 = ekt - 1.0;
    let c7 = theta.powi(3);
    let c8 = 8.0 * c1;
    let c9 = v0.powi(2);
    let c10 = 2.0 * c1 - 1.0;
    let c11 = v0.powi(3);
    let c12 = c2 - 4.0;
    let c13 = 4.0 * sigma;
    let c14 = rho.powi(3);
    let c15 = 3.0 * sigma * rho * t;
    let c16 = 2.0 * sigma;
    let c17 = c16 * rho * t;
    let c18 = 80.0 * c1;
    let c19 = 9.0 * sigma;
    let c20 = c19 * rho * t;
    let c21 = 24.0 * sigma * c14 * t;
    let c22 = 4.0 * ekt;
    let c23 = 20.0 * c1;
    let c24 = 2.0 * e2kt;
    let c25 = 18.0 - 40.0 * c1;
    let c26 = 6.0 * sigma * c14 * t;
    let c27 = ekt * rho;
    let c28 = 7.0 * sigma;
    let c29 = kappa.powi(2);
    let c30 = 128.0 * c1;
    let c31 = 144.0 * sigma * c14 * t;
    let c32 = 2.0 * ekt;
    let c33 = 13.0 * sigma * rho * t;
    let c34 = 16.0 * c1;
    let c35 = c34 - 4.0 - c17;
    let c36 = c1 * (4.0 + c33);
    let c37 = 19.0 * sigma * c14 * t;
    let c38 = kappa * t;
    sigma.powi(2)
        * (8.0 * e3kt * kappa.powi(5) * c1 * t.powi(4) * c3 * c4 * c5
            - sigma
                * c6.powi(3)
                * rho
                * (2.0 * (ekt * (24.0 * c1 - 5.0) - 1.0) * c7
                    + (7.0 + ekt * (3.0 + 56.0 * c1)) * c4 * v0
                    - 3.0 * (1.0 + ekt * (c8 - 3.0)) * theta * c9
                    + 2.0 * (ekt * c10 - 1.0) * c11)
            - c6.powi(2)
                * kappa
                * ((c12 - 8.0 * ekt * (2.0 - 12.0 * c1 - c13 * rho * t + 25.0 * sigma * c14 * t)
                    + e2kt * (20.0 - 96.0 * c1 + c15 + 56.0 * sigma * c14 * t))
                    * c7
                    - 2.0
                        * (c17 - 8.0 + e2kt * (24.0 - c18 - c20 + c21)
                            - c22 * (4.0 - c23 - 10.0 * sigma * rho * t + 39.0 * sigma * c14 * t))
                        * c4
                        * v0
                    + (5.0 * c12
                        + ekt * (c18 - 16.0 + 57.0 * sigma * rho * t - 140.0 * sigma * c14 * t)
                        + c24 * (c25 - c15 + c26))
                        * theta
                        * c9
                    + 2.0
                        * (4.0 + e2kt * (c8 - 4.0) - c2
                            + c27 * (-8.0 * rho - c28 * t + 14.0 * sigma * c1 * t))
                        * c11)
            + ekt
                * c6
                * c29
                * t
                * ((c30 - 24.0 + c20 - c31 - c22 * (6.0 - c8 - c20 + c26)
                    + e2kt * (48.0 - 160.0 * c1 - c20 + c21))
                    * c7
                    - (320.0 * c1 - 72.0 + 27.0 * sigma * rho * t
                        - 360.0 * sigma * c14 * t
                        - c27 * (160.0 * rho - 81.0 * sigma * t + 348.0 * sigma * c1 * t)
                        + c24 * (36.0 - c18 - c15 + c26))
                        * c4
                        * v0
                    - 2.0
                        * (32.0 - c30 + 12.0 * e2kt * c10 - 15.0 * sigma * rho * t
                            + c31
                            + c32 * (52.0 * c1 - 10.0 - c33 + 58.0 * sigma * c14 * t))
                        * theta
                        * c9
                    + 4.0
                        * (4.0 - c34 - c15
                            + 18.0 * sigma * c14 * t
                            + ekt * (c35 + 11.0 * sigma * c14 * t))
                        * c11)
            - 4.0
                * e2kt
                * kappa.powi(4)
                * t.powi(3)
                * theta
                * (c24 * c10 * c4
                    + c36 * c5.powi(2)
                    + ekt
                        * ((c35 + c19 * c14 * t) * c4
                            + (4.0 - 32.0 * c1 + c17 - c37) * theta * v0
                            + 4.0 * c1 * c3 * c9))
            - c32
                * kappa.powi(3)
                * t.powi(2)
                * (-4.0 * c1 * (c15 - 4.0) * c5.powi(3)
                    + e3kt * c4 * ((c25 - c2 + c16 * c14 * t) * theta + 12.0 * c10 * v0)
                    + c32
                        * ((36.0 * c1 - 9.0 + c37) * c7
                            + 2.0 * (9.0 - 30.0 * c1 + c28 * c14 * t) * c4 * v0
                            + (c23 - 8.0 + c2 - 46.0 * sigma * c14 * t) * theta * c9
                            + c36 * c11)
                    + e2kt
                        * (8.0 * theta * v0 * (-3.0 * theta + 2.0 * v0)
                            + c2 * theta * (7.0 * c4 - 23.0 * theta * v0 + 8.0 * c9)
                            - c8 * (6.0 * c7 - 18.0 * c4 * v0 + 11.0 * theta * c9 - c11)
                            + c13
                                * c14
                                * t
                                * (-13.0 * c7 + 31.0 * c4 * v0 - 14.0 * theta * c9 + c11))))
        / (64.0
            * c29
            * t
            * ((c38 * theta - theta + c5 / ekt + v0) / c38).sqrt()
            * ((1.0 + ekt * (c38 - 1.0)) * theta + c6 * v0).powi(4))
}

/// Coefficient of the power 3 of the log-moneyness, order 3.
pub(super) fn lpp3_z3(inputs: &Inputs) -> Real {
    let Inputs {
        t,
        kappa,
        theta,
        sigma,
        v0,
        rho,
    } = *inputs;
    let ekt = (kappa * t).exp();
    let e2kt = ekt * ekt;
    let e3kt = e2kt * ekt;
    let e4kt = e2kt * e2kt;
    let c1 = kappa * t;
    let c2 = 3.0 * e4kt;
    let c3 = kappa.powi(2);
    let c4 = t.powi(2);
    let c5 = kappa.powi(3);
    let c6 = t.powi(3);
    let c7 = rho.powi(2);
    let c8 = 15.0 * kappa * t;
    let c9 = 48.0 * c5 * c6;
    let c10 = 4.0 * c7;
    let c11 = 12.0 * c3 * c4;
    let c12 = 2.0 * c5 * c6;
    let c13 = kappa.powi(4);
    let c14 = t.powi(4);
    let c15 = 23.0 * c13 * c14;
    let c16 = 2.0 * kappa.powi(5) * t.powi(5);
    let c17 = 4.0 * kappa * t;
    let c18 = 24.0 * c7;
    let c19 = 3.0 * ekt;
    let c20 = 23.0 * c5 * c6;
    let c21 = 16.0 * c5 * c6;
    let c22 = 96.0 * c3 * c4;
    let c23 = 2.0 * c7;
    let c24 = 48.0 * kappa * t;
    sigma.powi(3)
        * ekt
        * rho
        * ((-15.0 * (2.0 + c1)
            + c2 * (50.0 - 79.0 * kappa * t + 35.0 * c3 * c4 - 6.0 * c5 * c6
                + 8.0 * c7 * (c8 - 18.0 - 6.0 * c3 * c4 + c5 * c6))
            + ekt
                * (-3.0 * (20.0 + 86.0 * kappa * t + 29.0 * c3 * c4)
                    + c7 * (432.0 + 936.0 * kappa * t + 552.0 * c3 * c4 + 92.0 * c5 * c6))
            + e2kt
                * (360.0 + 324.0 * kappa * t
                    - 261.0 * c3 * c4
                    - c9
                    - c10 * (324.0 + 378.0 * kappa * t - c11 - c12 + c15))
            + e3kt
                * (3.0
                    * (62.0 * kappa * t - 140.0 + 81.0 * c3 * c4 - 38.0 * c5 * c6
                        + 8.0 * c13 * c14)
                    + c10
                        * (324.0 + 54.0 * kappa * t - 114.0 * c3 * c4 + 77.0 * c5 * c6
                            - 19.0 * c13 * c14
                            + c16)))
            * theta.powi(3)
            + (15.0 * (7.0 + c17)
                + c2 * (70.0 * kappa * t - 79.0 - 18.0 * c3 * c4 + c18 * (5.0 - c17 + c3 * c4))
                - c19
                    * (26.0 - 200.0 * kappa * t - 87.0 * c3 * c4
                        + c10 * (30.0 + 142.0 * kappa * t + 115.0 * c3 * c4 + c20))
                + 2.0
                    * e2kt
                    * (3.0 * (-66.0 - 195.0 * kappa * t + 63.0 * c3 * c4 + c21)
                        + c10 * (135.0 + 390.0 * kappa * t - 9.0 * c3 * c4 - c9 + c15))
                + e3kt
                    * (606.0 + 300.0 * kappa * t - 585.0 * c3 * c4 + 210.0 * c5 * c6
                        - 24.0 * c13 * c14
                        - c10
                            * (270.0 + 282.0 * kappa * t - 345.0 * c3 * c4 + 153.0 * c5 * c6
                                - 29.0 * c13 * c14
                                + c16)))
                * theta.powi(2)
                * v0
            + (-93.0 - 75.0 * kappa * t
                + c2 * (35.0 - 18.0 * kappa * t + c18 * (c1 - 2.0))
                + c19
                    * (58.0 - 123.0 * kappa * t - 86.0 * c3 * c4
                        + c10 * (12.0 + 80.0 * kappa * t + 92.0 * c3 * c4 + c20))
                + e3kt
                    * (-3.0 * (74.0 + 137.0 * kappa * t - 100.0 * c3 * c4 + c21)
                        - 16.0
                            * c7
                            * (-27.0 - 51.0 * kappa * t + 45.0 * c3 * c4 - 12.0 * c5 * c6
                                + c13 * c14))
                + e2kt
                    * (36.0 + 909.0 * kappa * t
                        - 42.0 * c3 * c4
                        - 60.0 * c5 * c6
                        - c10 * (108.0 + 462.0 * kappa * t + c22 - 117.0 * c5 * c6 + c15)))
                * theta
                * v0.powi(2)
            + 2.0
                * (9.0
                    + c2 * (c10 - 3.0)
                    + c8
                    + e2kt
                        * (-3.0 * kappa * t * (33.0 + 10.0 * kappa * t)
                            + c7 * (36.0 + 192.0 * kappa * t + c22 - 46.0 * c5 * c6))
                    + e3kt
                        * (18.0 + 57.0 * kappa * t
                            - c11
                            - c23 * (18.0 + c24 - 21.0 * c3 * c4 + c12))
                    + ekt
                        * (3.0 * (9.0 * kappa * t - 6.0 + 14.0 * c3 * c4)
                            - c23 * (6.0 + c24 + 69.0 * c3 * c4 + c20)))
                * v0.powi(3))
        / (96.0
            * kappa
            * t
            * ((c1 * theta - theta + (theta - v0) / ekt + v0) / c1).sqrt()
            * ((1.0 + ekt * (c1 - 1.0)) * theta + (ekt - 1.0) * v0).powi(5))
}
