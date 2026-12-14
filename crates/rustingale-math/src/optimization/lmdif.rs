//! MINPACK `lmdif` Levenberg-Marquardt solver matching `ql/math/optimization/lmdif.{hpp,cpp}`
//! and using the same pivoted QR factorization as [`crate::matrix_utilities::qr_decomposition`].

use crate::matrix_utilities::qr::{form_q, qrfac};
use rustingale_core::{Real, Result, Size};

const MACHEP: Real = 1.2e-16;
const DWARF: Real = 1.0e-38;

/// Overflow/underflow-safe Euclidean norm matching MINPACK `enorm`.
pub(crate) fn enorm(x: &[Real]) -> Real {
    const RDWARF: Real = 3.834e-20;
    const RGIANT: Real = 1.304e19;

    let mut s1 = 0.0;
    let mut s2 = 0.0;
    let mut s3 = 0.0;
    let mut x1max = 0.0;
    let mut x3max = 0.0;
    let floatn = x.len() as Real;
    let agiant = RGIANT / floatn;

    for &xi in x {
        let xabs = xi.abs();
        if xabs > RDWARF && xabs < agiant {
            s2 += xabs * xabs;
        } else if xabs > RDWARF {
            if xabs > x1max {
                let temp = x1max / xabs;
                s1 = 1.0 + s1 * temp * temp;
                x1max = xabs;
            } else {
                let temp = xabs / x1max;
                s1 += temp * temp;
            }
        } else if xabs > x3max {
            let temp = x3max / xabs;
            s3 = 1.0 + s3 * temp * temp;
            x3max = xabs;
        } else if xabs != 0.0 {
            let temp = xabs / x3max;
            s3 += temp * temp;
        }
    }

    if s1 != 0.0 {
        x1max * (s1 + (s2 / x1max) / x1max).sqrt()
    } else if s2 != 0.0 {
        let temp = if s2 >= x3max {
            s2 * (1.0 + (x3max / s2) * (x3max * s3))
        } else {
            x3max * ((s2 / x3max) + (x3max * s3))
        };
        temp.sqrt()
    } else {
        x3max * s3.sqrt()
    }
}

#[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
fn fdjac2<F>(
    m: Size,
    n: Size,
    x: &mut [Real],
    fvec: &[Real],
    fjac: &mut [Real],
    epsfcn: Real,
    wa: &mut [Real],
    fcn: &mut F,
) -> Result<()>
where
    F: FnMut(&[Real], &mut [Real]) -> Result<()>,
{
    let eps = epsfcn.max(MACHEP).sqrt();
    for j in 0..n {
        let temp = x[j];
        let mut h = eps * temp.abs();
        if h == 0.0 {
            h = eps;
        }
        x[j] = temp + h;
        fcn(x, wa)?;
        x[j] = temp;
        for i in 0..m {
            fjac[i + m * j] = (wa[i] - fvec[i]) / h;
        }
    }
    Ok(())
}

#[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
fn qrsolv(
    n: Size,
    r: &mut [Real],
    ldr: Size,
    ipvt: &[Size],
    diag: &[Real],
    qtb: &[Real],
    x: &mut [Real],
    sdiag: &mut [Real],
    wa: &mut [Real],
) {
    const P25: Real = 0.25;
    const P5: Real = 0.5;

    for j in 0..n {
        for i in j..n {
            r[i + ldr * j] = r[j + ldr * i];
        }
        x[j] = r[j + ldr * j];
        wa[j] = qtb[j];
    }

    for j in 0..n {
        let l = ipvt[j];
        if diag[l] != 0.0 {
            sdiag[j..n].fill(0.0);
            sdiag[j] = diag[l];

            let mut qtbpj = 0.0;
            for k in j..n {
                if sdiag[k] == 0.0 {
                    continue;
                }
                let kk = k + ldr * k;
                let (cos, sin) = if r[kk].abs() < sdiag[k].abs() {
                    let cotan = r[kk] / sdiag[k];
                    let sin = P5 / (P25 + P25 * cotan * cotan).sqrt();
                    (sin * cotan, sin)
                } else {
                    let tan = sdiag[k] / r[kk];
                    let cos = P5 / (P25 + P25 * tan * tan).sqrt();
                    (cos, cos * tan)
                };

                r[kk] = cos * r[kk] + sin * sdiag[k];
                let temp = cos * wa[k] + sin * qtbpj;
                qtbpj = -sin * wa[k] + cos * qtbpj;
                wa[k] = temp;

                for (i, sdiag_i) in sdiag.iter_mut().enumerate().skip(k + 1) {
                    let ik = i + ldr * k;
                    let temp = cos * r[ik] + sin * *sdiag_i;
                    *sdiag_i = -sin * r[ik] + cos * *sdiag_i;
                    r[ik] = temp;
                }
            }
        }

        let kk = j + ldr * j;
        sdiag[j] = r[kk];
        r[kk] = x[j];
    }

    let mut nsing = n;
    for j in 0..n {
        if sdiag[j] == 0.0 && nsing == n {
            nsing = j;
        }
        if nsing < n {
            wa[j] = 0.0;
        }
    }

    for k in 0..nsing {
        let j = nsing - k - 1;
        let mut sum = 0.0;
        for i in (j + 1)..nsing {
            sum += r[i + ldr * j] * wa[i];
        }
        wa[j] = (wa[j] - sum) / sdiag[j];
    }

    for j in 0..n {
        x[ipvt[j]] = wa[j];
    }
}

#[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
#[expect(
    clippy::too_many_lines,
    reason = "direct port of QuantLib C++ algorithm"
)]
fn lmpar(
    n: Size,
    r: &mut [Real],
    ldr: Size,
    ipvt: &[Size],
    diag: &[Real],
    qtb: &[Real],
    delta: Real,
    par: &mut Real,
    x: &mut [Real],
    sdiag: &mut [Real],
    wa1: &mut [Real],
    wa2: &mut [Real],
) {
    const P1: Real = 0.1;
    const P001: Real = 0.001;

    let mut nsing = n;
    for j in 0..n {
        wa1[j] = qtb[j];
        if r[j + ldr * j] == 0.0 && nsing == n {
            nsing = j;
        }
        if nsing < n {
            wa1[j] = 0.0;
        }
    }

    for k in 0..nsing {
        let j = nsing - k - 1;
        wa1[j] /= r[j + ldr * j];
        let temp = wa1[j];
        for i in 0..j {
            wa1[i] -= r[i + ldr * j] * temp;
        }
    }

    for j in 0..n {
        x[ipvt[j]] = wa1[j];
    }

    let mut iter = 0;
    for j in 0..n {
        wa2[j] = diag[j] * x[j];
    }
    let mut dxnorm = enorm(&wa2[..n]);
    let mut fp = dxnorm - delta;
    if fp <= P1 * delta {
        *par = 0.0;
        return;
    }

    let mut parl = 0.0;
    if nsing >= n {
        for j in 0..n {
            let l = ipvt[j];
            wa1[j] = diag[l] * (wa2[l] / dxnorm);
        }
        for j in 0..n {
            let mut sum = 0.0;
            for i in 0..j {
                sum += r[i + ldr * j] * wa1[i];
            }
            wa1[j] = (wa1[j] - sum) / r[j + ldr * j];
        }
        let temp = enorm(&wa1[..n]);
        parl = ((fp / delta) / temp) / temp;
    }

    for j in 0..n {
        let mut sum = 0.0;
        for i in 0..=j {
            sum += r[i + ldr * j] * qtb[i];
        }
        let l = ipvt[j];
        wa1[j] = sum / diag[l];
    }
    let gnorm = enorm(&wa1[..n]);
    let mut paru = gnorm / delta;
    if paru == 0.0 {
        paru = DWARF / delta.min(P1);
    }

    *par = par.max(parl).min(paru);
    if *par == 0.0 {
        *par = gnorm / dxnorm;
    }

    loop {
        iter += 1;
        if *par == 0.0 {
            *par = DWARF.max(P001 * paru);
        }
        let temp = par.sqrt();
        for j in 0..n {
            wa1[j] = temp * diag[j];
        }
        qrsolv(n, r, ldr, ipvt, wa1, qtb, x, sdiag, wa2);
        for j in 0..n {
            wa2[j] = diag[j] * x[j];
        }
        dxnorm = enorm(&wa2[..n]);
        let temp = fp;
        fp = dxnorm - delta;

        if fp.abs() <= P1 * delta || (parl == 0.0 && fp <= temp && temp < 0.0) || iter == 10 {
            break;
        }

        for j in 0..n {
            let l = ipvt[j];
            wa1[j] = diag[l] * (wa2[l] / dxnorm);
        }
        for j in 0..n {
            wa1[j] /= sdiag[j];
            let temp = wa1[j];
            for i in (j + 1)..n {
                wa1[i] -= r[i + ldr * j] * temp;
            }
        }
        let temp = enorm(&wa1[..n]);
        let parc = ((fp / delta) / temp) / temp;

        if fp > 0.0 {
            parl = parl.max(*par);
        }
        if fp < 0.0 {
            paru = paru.min(*par);
        }

        *par = parl.max(*par + parc);
    }
}

/// MINPACK `lmdif` output summary.
pub(crate) struct LmdifResult {
    pub info: i32,
    #[expect(dead_code, reason = "retained for completeness with QuantLib C++")]
    pub nfev: Size,
}

/// MINPACK `lmdif` routine minimizing the sum of squares of `m` nonlinear functions in `n` variables.
///
/// Factors the Jacobian with the same pivoted QR algorithm as
/// [`crate::matrix_utilities::qr_decomposition`], but in place and into work buffers that are
/// allocated once per call, so the iteration loop does not allocate.
#[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
#[expect(
    clippy::too_many_lines,
    reason = "direct port of QuantLib C++ algorithm"
)]
pub(crate) fn lmdif<F, J>(
    m: Size,
    n: Size,
    x: &mut [Real],
    fvec: &mut [Real],
    ftol: Real,
    xtol: Real,
    gtol: Real,
    maxfev: Size,
    epsfcn: Real,
    diag: &mut [Real],
    mode: i32,
    factor: Real,
    mut fcn: F,
    mut jac_fcn: Option<J>,
) -> Result<LmdifResult>
where
    F: FnMut(&[Real], &mut [Real]) -> Result<()>,
    J: FnMut(&[Real], &mut [Real]) -> Result<()>,
{
    const P1: Real = 0.1;
    const P5: Real = 0.5;
    const P25: Real = 0.25;
    const P75: Real = 0.75;
    const P0001: Real = 1.0e-4;

    let mut info = 0;
    let ldfjac = m;

    if n == 0 || m < n || ftol < 0.0 || xtol < 0.0 || gtol < 0.0 || maxfev == 0 || factor <= 0.0 {
        return Ok(LmdifResult { info: 0, nfev: 0 });
    }
    if mode == 2 {
        for &d in &diag[..n] {
            if d <= 0.0 {
                return Ok(LmdifResult { info: 0, nfev: 0 });
            }
        }
    }

    fcn(x, fvec)?;
    let mut nfev = 1;
    let mut fnorm = enorm(fvec);

    let mut par = 0.0;
    let mut iter: Size = 1;
    let mut delta = 0.0;
    let mut xnorm = 0.0;

    let mut fjac = vec![0.0; m * n];
    let mut qtf = vec![0.0; n];
    let mut wa1 = vec![0.0; n];
    let mut wa2 = vec![0.0; n];
    let mut wa3 = vec![0.0; n];
    let mut wa4 = vec![0.0; m];

    // QR workspace, reused across iterations.
    let mut ipvt = vec![0usize; n];
    let mut rdiag = vec![0.0; n];
    let mut qr_wa = vec![0.0; n];
    let mut q = vec![0.0; m * n];
    let mut qr_v = vec![0.0; m];
    let mut qr_w = vec![0.0; m.max(n)];

    'outer: loop {
        if let Some(ref mut jac) = jac_fcn {
            jac(x, &mut fjac)?;
        } else {
            fdjac2(m, n, x, fvec, &mut fjac, epsfcn, &mut wa4, &mut fcn)?;
        }
        nfev += n;

        // Column norms of the Jacobian prior to QR factorization.
        for j in 0..n {
            wa2[j] = enorm(&fjac[m * j..m * (j + 1)]);
        }

        // Pivoted QR decomposition, in place. Afterwards the strict upper triangle of fjac
        // holds the off-diagonal part of R; the diagonal holds the Householder pivots that
        // form_q needs, so R's diagonal (rdiag) is stored only after Q is formed.
        qrfac(m, n, &mut fjac, true, &mut ipvt, &mut rdiag, &mut qr_wa);
        form_q(m, n, &fjac, &mut q, &mut qr_v, &mut qr_w);
        for j in 0..n {
            fjac[j + ldfjac * j] = rdiag[j];
        }

        if iter == 1 {
            if mode != 2 {
                for j in 0..n {
                    diag[j] = if wa2[j] == 0.0 { 1.0 } else { wa2[j] };
                }
            }
            for j in 0..n {
                wa3[j] = diag[j] * x[j];
            }
            xnorm = enorm(&wa3);
            delta = factor * xnorm;
            if delta == 0.0 {
                delta = factor;
            }
        }

        // Form (Q^T) * fvec into qtf[0..n].
        for j in 0..n {
            let mut sum = 0.0;
            for i in 0..m {
                sum += q[i + m * j] * fvec[i];
            }
            qtf[j] = sum;
        }

        // Compute the norm of the scaled gradient.
        let mut gnorm: Real = 0.0;
        if fnorm != 0.0 {
            for j in 0..n {
                let l = ipvt[j];
                if wa2[l] != 0.0 {
                    let mut sum = 0.0;
                    for i in 0..=j {
                        sum += fjac[i + ldfjac * j] * (qtf[i] / fnorm);
                    }
                    gnorm = gnorm.max((sum / wa2[l]).abs());
                }
            }
        }

        if gnorm <= gtol {
            info = 4;
        }
        if info != 0 {
            break 'outer;
        }

        if mode != 2 {
            for j in 0..n {
                diag[j] = diag[j].max(wa2[j]);
            }
        }

        loop {
            lmpar(
                n, &mut fjac, ldfjac, &ipvt, diag, &qtf, delta, &mut par, &mut wa1, &mut wa2,
                &mut wa3, &mut wa4,
            );

            for j in 0..n {
                wa1[j] = -wa1[j];
                wa2[j] = x[j] + wa1[j];
                wa3[j] = diag[j] * wa1[j];
            }
            let pnorm = enorm(&wa3);

            if iter == 1 {
                delta = delta.min(pnorm);
            }

            fcn(&wa2, &mut wa4)?;
            nfev += 1;
            let fnorm1 = enorm(&wa4);

            let mut actred = -1.0;
            if P1 * fnorm1 < fnorm {
                let temp = fnorm1 / fnorm;
                actred = 1.0 - temp * temp;
            }

            for j in 0..n {
                wa3[j] = 0.0;
                let l = ipvt[j];
                let temp = wa1[l];
                for i in 0..=j {
                    wa3[i] += fjac[i + ldfjac * j] * temp;
                }
            }
            let temp1 = enorm(&wa3) / fnorm;
            let temp2 = (par.sqrt() * pnorm) / fnorm;
            let prered = temp1 * temp1 + (temp2 * temp2) / P5;
            let dirder = -(temp1 * temp1 + temp2 * temp2);

            let ratio = if prered == 0.0 { 0.0 } else { actred / prered };

            if ratio <= P25 {
                let mut temp = if actred >= 0.0 {
                    P5
                } else {
                    P5 * dirder / (dirder + P5 * actred)
                };
                if P1 * fnorm1 >= fnorm || temp < P1 {
                    temp = P1;
                }
                delta = temp * delta.min(pnorm / P1);
                par /= temp;
            } else if par == 0.0 || ratio >= P75 {
                delta = pnorm / P5;
                par *= P5;
            }

            if ratio >= P0001 {
                for j in 0..n {
                    x[j] = wa2[j];
                    wa2[j] = diag[j] * x[j];
                }
                fvec[..m].copy_from_slice(&wa4[..m]);
                xnorm = enorm(&wa2);
                fnorm = fnorm1;
                iter += 1;
            }

            if actred.abs() <= ftol && prered <= ftol && P5 * ratio <= 1.0 {
                info = 1;
            }
            if delta <= xtol * xnorm {
                info = 2;
            }
            if actred.abs() <= ftol && prered <= ftol && P5 * ratio <= 1.0 && info == 2 {
                info = 3;
            }
            if info != 0 {
                break 'outer;
            }

            if nfev >= maxfev {
                info = 5;
            }
            if actred.abs() <= MACHEP && prered <= MACHEP && P5 * ratio <= 1.0 {
                info = 6;
            }
            if delta <= MACHEP * xnorm {
                info = 7;
            }
            if gnorm <= MACHEP {
                info = 8;
            }
            if info != 0 {
                break 'outer;
            }

            if ratio >= P0001 {
                break;
            }
        }
    }

    Ok(LmdifResult { info, nfev })
}
