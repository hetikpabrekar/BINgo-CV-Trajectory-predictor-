# Tracking and prediction algorithms

This document describes the algorithms implemented in `bingo_tracking.py` and the stereo association used by `live_tracker_split.py`. The equations use the project's floor-aligned coordinates $(X,Y,H)$, where $H$ is height above the floor and positive upward.

## 1. Stereo candidate association

The detector returns a short list of candidate bounding-box centres in each camera image. The live tracker forms all left/right candidate combinations, triangulates each pair, and selects the pair with the smallest worst-view reprojection error.

For a reconstructed point $\hat{\mathbf{P}}$, the reprojection error is

$$
e_{\mathrm{reproj}} =
\max\left(
\left\|\mathbf{u}_0-\hat{\mathbf{u}}_0\right\|_2,
\left\|\mathbf{u}_1-\hat{\mathbf{u}}_1\right\|_2
\right).
$$

This is a geometric association heuristic, not a learned stereo correspondence network. The tracker applies additional checks after association, including positive camera depth, valid height/workspace, a maximum reprojection error, and a temporal Mahalanobis gate.

## 2. Measurement uncertainty and temporal gating

A triangulated point is treated as a 3D position measurement

$$
\mathbf{z}_k = [X_k,Y_k,H_k]^T.
$$

The measurement standard deviation begins with the configured metric noise $\sigma_m$. The implementation increases it using the reprojection error and estimated depth, and accounts for residual camera timing uncertainty approximately in proportion to estimated speed. The tracker estimates an offset and assigns the composite frame the midpoint time of the two views; it does not warp or motion-compensate the two image detections to a common capture instant before triangulation. The timing term is therefore an uncertainty allowance, not a correction for the full geometric bias caused by asynchronous observations:

$$
\sigma_{\mathrm{eff}}^2
\approx \sigma_m^2
+ \left(\frac{e_{\mathrm{reproj}}Z}{f_x}\right)^2
+ \left(\|\mathbf{v}\|\sigma_{\Delta t}\right)^2.
$$

The innovation is $\mathbf{y}=\mathbf{z}-H\hat{\mathbf{x}}^-$, with covariance $S=HP^-H^T+R$. The normalized innovation squared is

$$
d^2=\mathbf{y}^TS^{-1}\mathbf{y}.
$$

A measurement is accepted only when $d^2$ is below the configured gate threshold. This rejects measurements that are inconsistent with the current track, even if their image-space detection confidence is high.

## 3. Six-state Kalman filter

The state is

$$
\mathbf{x} =
[X,Y,H,v_X,v_Y,v_H]^T.
$$

Between measurements, the filter uses a constant-velocity transition with known gravitational acceleration:

$$
F(\Delta t)=
\begin{bmatrix}
I_3 & \Delta t I_3\\
0 & I_3
\end{bmatrix},
\qquad
\mathbf{g}=[0,0,-g]^T,
$$

$$
\hat{\mathbf{x}}^-_k =
F\hat{\mathbf{x}}_{k-1}
+
\begin{bmatrix}
\frac{1}{2}\mathbf{g}\Delta t^2\\
\mathbf{g}\Delta t
\end{bmatrix}.
$$

The process-noise covariance uses a continuous white-acceleration approximation parameterized by $\sigma_a$:

$$
Q=\sigma_a^2
\begin{bmatrix}
\frac{\Delta t^4}{4}I_3 & \frac{\Delta t^3}{2}I_3\\
\frac{\Delta t^3}{2}I_3 & \Delta t^2 I_3
\end{bmatrix}.
$$

Only position is directly measured, so

$$
H_m=[I_3\quad 0], \qquad R=\sigma_{\mathrm{eff}}^2I_3.
$$

The covariance update uses the Joseph form,

$$
P^+=(I-KH_m)P^-(I-KH_m)^T+KRK^T,
$$

which is more numerically robust than the simplified covariance expression in finite-precision arithmetic.

Before a throw is confirmed, the filter coasts without applying gravity. Once the measured trajectory satisfies the throw-confirmation checks, gravity is enabled for prediction.

## 4. Throw confirmation and track lifecycle

A new detection first creates a tentative track. A second consistent measurement initializes position and velocity. The track is then confirmed as a throw only when the recent accepted raw measurements satisfy configurable criteria:

- a minimum number of accepted updates;
- sufficient time span between samples;
- a minimum measured travel distance;
- a minimum fitted speed;
- a height above the floor.

The default values are parameters in `Tracker.__init__`, not universal physical thresholds. The code uses measured points for this decision so that the filter's own gravity model cannot make a stationary object appear to be falling.

A confirmed track ends when the filtered ball reaches the floor region or when accepted measurements have been absent longer than the configured coast interval.

## 5. Forward trajectory model

The predictor propagates the estimated state using gravity and optional quadratic drag:

$$
\dot{\mathbf{p}}=\mathbf{v},
\qquad
\dot{\mathbf{v}}=
[0,0,-g]^T-k\|\mathbf{v}\|\mathbf{v}.
$$

Here $k\geq0$ is the drag parameter in inverse metres. Setting $k=0$ gives a ballistic model. The implementation uses a midpoint (second-order Runge–Kutta) integration step.

The predicted landing point is the horizontal position when the descending ball centre reaches the ball-radius height:

$$
H=r_{\mathrm{ball}}.
$$

An optional catch point is computed at a separate configured height. Both are predictions from the current estimated state; they are not measurements of the actual landing/catch point.

## 6. Independent raw-point cross-check

The tracker also fits recent accepted raw 3D positions to a ballistic model:

$$
\mathbf{p}(t)=\mathbf{p}_0+\mathbf{v}_0\tau
+\frac{1}{2}[0,0,-g]^T\tau^2,
\qquad \tau=t-t_{\mathrm{ref}}.
$$

The least-squares solution estimates position and velocity at $t_{\mathrm{ref}}$. A separate free-gravity fit to the height samples provides a diagnostic estimate of $g$.

This fit is a cross-check, not an independent sensor. It uses the same stereo measurements and is affected by the same calibration and synchronization errors.

## 7. Drag-parameter estimation

The offline evaluator can fit a shared drag parameter across multiple throws. Each throw receives its own initial position and velocity, while the candidate $k$ is shared. The objective is the sum of squared 3D residuals between simulated and accepted measured positions.

The drag sweep based on logged Kalman states is a secondary diagnostic because those states already depend on the filter model. The raw-point fit is preferable for selecting a candidate drag parameter, and final validation should use separate throws and independently measured landing coordinates.

## 8. Interpretation

These algorithms form a practical real-time estimation pipeline, not a full aerodynamic or probabilistic treatment of the physical system. In particular:

- quadratic drag is a simplified lumped model;
- the drag coefficient is treated as constant over a throw;
- stereo association is based on geometric consistency;
- measurement uncertainty is approximated from reprojection, depth, and timing;
- the Kalman model does not explicitly include drag in its state transition;
- landing predictions are only as reliable as calibration, timing, detections, and state estimates.

For the experimental protocol and required reporting fields, see [EXPERIMENTAL_VALIDATION.md](EXPERIMENTAL_VALIDATION.md).
