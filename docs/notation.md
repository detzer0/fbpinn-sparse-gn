# Notation: paper &harr; code

A one-page map between the symbols of the preprint and the names in
`src/fbpinn_sparse_gn/`. Use it when reading either one against the other.

## Geometry and discretisation

| Paper | Code | Where | Meaning |
|---|---|---|---|
| `Ω = (0,1)^d` | — | — | computational domain |
| `K` | `m`, `prod(n_dom)` | `decomposition.py` | number of subdomains |
| `K_0` | `n_dom` | everywhere | subdomains per coordinate direction |
| `a_α` | multi-index of block `α` | `coloring.py`, `preconditioners.py` | grid index of subdomain `α` |
| `Ω_α` | `ps[0][α]`, `ps[1][α]` | `decomposition.py` | support of subdomain `α` (`xmin`, `xmax`) |
| `δ` | `overlap_ratio` | `build_decomposition` | overlap ratio, `δ > 1` |
| `r_δ = ⌈δ⌉ − 1` | — | `coloring.py` | Chebyshev interaction radius of the block graph |
| `p_δ = ⌈δ⌉` | `period` | `color_sp_column` | periodic colouring period |
| `σ` | `subdomain_half_width(...)` | `decomposition.py` | half-width of one window |
| `w_α` | `window_fn` | `decomposition.py` | squared-cosine window |
| `l(x)` | `dist_fct`, `hard_constraint_factor` | `problems/` | hard-constraint factor, zero on `∂Ω` |
| `N_Ω` | `N_pts` | everywhere | number of collocation points |
| `N_loc` | `collocation_points_per_subdomain` | notebooks | sampling density per subdomain |
| `T_q` | row `q` of `takes` | `decomposition.py` | active set of residual row `q`, `-1` padded |
| `N_eq` | `residual_components_per_point` | `problems/mixed_elliptic.py` | scalar equations per collocation point |

## Parameters and model

| Paper | Code | Where | Meaning |
|---|---|---|---|
| `θ` | `theta`, `flat_params` | `gn_utils.py` | packed parameter vector |
| `θ_α` | slice `[α·n, (α+1)·n)` | `pack_params_by_subdomain` | parameter block of subdomain `α` |
| `n` | `block_size` | everywhere | parameters per subdomain |
| `P = K·n` | `n_total` | everywhere | total parameter count |
| `u_θ` | `model`, `field_model` | `problems/` | FBPINN ansatz |
| `φ_θ` | `flux_model` | `problems/mixed_elliptic.py` | flux network (mixed form) |
| `Φ_α` | membership blocks of `J_data` | `compressed_ad.py` | Jacobian column block of subdomain `α` |

## Residual, Jacobian and Gramian

| Paper | Code | Where | Meaning |
|---|---|---|---|
| `R(θ)` | `residual` | `sparse_ad.py` | quadrature-weighted discrete residual |
| `M^{-1/2}` | `residual_scale` | `problems/` | `1/sqrt(N_Ω)`, makes the loss a mean |
| `L(θ) = ½‖R‖²` | `loss`, `loss_tree` | `problems/` | least-squares loss |
| `J_R(θ)` | never formed; `J_data` | `sparse_ad.py` | residual Jacobian, membership-major |
| `∇L = J_Rᵀ R` | `jt_r` | `rhs_stage` | gradient |
| `G = J_Rᵀ J_R` | `G_data`, `blocks` | `gramian.py` | Gauss&ndash;Newton Gramian |
| `G_μ = G + μI_P` | damped `G_data` / `blocks_mu` | `make_damped_block_jtj_assembler` | damped Gramian |
| `μ` | `mu` | notebooks | damping |
| `Sp⁺_blk(G)` | `(block_rows, block_cols)` | `gramian.py` | stored upper block pairs |
| `E⁺` | `offdiag` indices | `make_block_gramian_matvec` | off-diagonal stored pairs |
| `δθ`, `s_k` | `step`, `step_vector` | notebooks | Gauss&ndash;Newton direction |
| `η_k` | `accepted_step` | `gn_utils.py` | line-search step size |

## Colourings and sparse AD

| Paper | Code | Where | Meaning |
|---|---|---|---|
| block colouring `c(a_α)` | `block_colors` | `color_sp_column` | periodic colour of block `α` |
| `C_blk = p_δ^d` | `num_block_colors` | `compute_colorings` | number of block colours |
| `C_col = n · C_blk` | `num_fwd_colors` | `compute_colorings` | forward seeds = JVPs |
| row colouring | `row_colors` | `color_sp_row` | colour of residual row `q` |
| `C_row` | `num_rev_colors` | `compute_colorings` | reverse cotangents = VJPs |
| `B_fwd` | `fwd_jvp_batch_size` | `sparse_ad.py` | block colours per forward pass |
| — | `rev_color_chunk_size` | `sparse_ad.py` | colour classes per reverse pass |
| compressed `C` | argument of `gather` | `compressed_ad.py` | compressed Jacobian |

**Membership.** The code's unit of sparsity is a *membership*: one incidence
`(q, α)` with `α ∈ T_q`. `J_data` lists memberships in row-major order, each
followed by its `n` local parameter columns. The same ordering is produced by
both AD modes and consumed by `Jᵀr` and by the Gramian, which is why no scalar
COO pattern is ever built.

## Solvers and preconditioners

| Paper | Code | Where | Meaning |
|---|---|---|---|
| `P_ch G_μ P_chᵀ = F_μ F_μᵀ` | cuDSS | `make_direct_solve_stage` | sparse Cholesky with fill-reducing permutation |
| `mtype_id = 3`, `mview_id = 1` | same | notebooks | SPD matrix, upper-triangular view |
| `P_α^block` | `"block_jacobi"` | `preconditioners.py` | `{α}` |
| `P_α^cross` | `"cross"` | `preconditioners.py` | `‖a_β − a_α‖₁ ≤ 1` |
| `P_α^king` | `"king"` | `preconditioners.py` | `‖a_β − a_α‖_∞ ≤ 1` |
| — | `"block_schwarz"` | `preconditioners.py` | disjoint tiles (not in the paper's table) |
| `E_α` | `patch_ids` gather | `apply_additive_schwarz_preconditioner` | restriction to a patch |
| `A_α = E_α G_μ E_αᵀ` | `A_loc` | `build_schwarz_cholesky_factors_*` | local patch matrix |
| `M_AS⁻¹` | the preconditioner closure | `solvers.py` | additive Schwarz application |
| `ε_CG` | `cg_tol` | `make_iterative_solve_stage` | PCG relative tolerance |
| `m_max` | `cg_maxiter` | `make_iterative_solve_stage` | PCG iteration cap |

## Mixed elliptic benchmark

| Paper | Code | Where | Meaning |
|---|---|---|---|
| `K^ε` | `coefficient_scalar` | `make_coefficient` | oscillatory coefficient |
| `K_per^ε` | `kind="periodic"` | `make_coefficient` | `3 + cos·cos` |
| `K_diag^ε` | `kind="diagonal"` | `make_coefficient` | `1/(2 + P·sin)` |
| `ε` | `epsilon` | notebooks | oscillation period |
| `P` | `coefficient_amplitude` | `make_coefficient` | diagonal-coefficient amplitude |
| `λ_flux = ε⁻²` | `flux_weight` | notebooks | FOSLS constitutive weight |
| `e_1` | `drift_vector` | `build_context` | cell-problem drift |
| `E_L2`, `E_H1` | `quadrature_errors` | `problems/mixed_elliptic.py` | relative errors on the quadrature grid |
| six-point Dunavant | `fem_quadrature.npz` | `references.py` | quadrature rule on FEM triangles |
