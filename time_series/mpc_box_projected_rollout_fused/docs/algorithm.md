# Algorithm (Lab PoC)

For each batch item, repeat `num_iters` times:

1. **Forward rollout** over horizon `H`:
   `x_{t+1} = A x_t + B u_t`, with `x_0` given.
2. **Terminal costate** at `t=H`:
   `λ_H = qDiag ⊙ (x_H - xRef_{H-1})` (kernel uses last reference slot for terminal).
3. **Backward adjoint** for `t = H-1 … 0`:
   - control gradient `∇u_t = rDiag ⊙ u_t + B^T λ_{t+1}`
   - costate `λ_t = qDiag ⊙ (x_t - xRef_t) + A^T λ_{t+1}`
4. **Projected gradient step**:
   `u_t ← clip(u_t - step_size * ∇u_t, uMin, uMax)`

Outputs: full `uOpt [B,H,Nu]` and first-step command `u0Cmd [B,Nu]`.

This is a **fixed-iteration** projected-gradient prototype, **not** a hard-real-time or certifying MPC.
