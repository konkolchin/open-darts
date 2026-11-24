// Host-versus-device check for the HIP block-CSR product and the multicolor
// symmetric Gauss-Seidel sweep. A diagonal block system makes both answers
// exact, so the comparison is the device implementation against arithmetic.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuda_runtime.h>

#include "csr_matrix.hpp"
#include "linsolv_mcsgs.hpp"
#include "timer_node.h"

namespace
{
  constexpr int kN = 2;
  constexpr int kRows = 2;
  constexpr double kTol = 1e-12;

  double max_rel(const double *got, const double *ref, int n)
  {
    double worst = 0.0;
    for (int i = 0; i < n; ++i)
    {
      const double scale = std::fabs(ref[i]) >= 1.0 ? std::fabs(ref[i]) : 1.0;
      const double err = std::fabs(got[i] - ref[i]) / scale;
      if (!(err <= worst))
        worst = err;
    }
    return worst;
  }
}

int main()
{
  using index_t = opendarts::config::index_t;
  using mat_float = opendarts::config::mat_float;
  opendarts::linear_solvers::csr_matrix<kN> A;

  // Two diagonal 2x2 blocks. A diagonal block is the same in row-major and
  // column-major storage, which is the layout the BSR product uses.
  const std::vector<mat_float> values = {2.0, 0.0, 0.0, 3.0, 4.0, 0.0, 0.0, 5.0};
  const std::vector<index_t> rows_ptr = {0, 1, 2};
  const std::vector<index_t> cols_ind = {0, 1};
  if (A.init(kRows, kRows, 2, values, rows_ptr, cols_ind) != 0)
    return 1;
  A.get_diag_ind()[0] = 0;
  A.get_diag_ind()[1] = 1;

  if (A.init_device(kRows, 2) != 0 || A.copy_struct_to_device() != 0 || A.copy_values_to_device() != 0)
    return 1;

  const double x_h[4] = {1.0, 1.0, 1.0, 1.0};
  const double spmv_ref[4] = {2.0, 3.0, 4.0, 5.0};
  double *x_d = nullptr;
  double *y_d = nullptr;
  if (cudaMalloc(&x_d, 4 * sizeof(double)) != cudaSuccess || cudaMalloc(&y_d, 4 * sizeof(double)) != cudaSuccess)
    return 1;
  cudaMemcpy(x_d, x_h, 4 * sizeof(double), cudaMemcpyHostToDevice);
  cudaMemset(y_d, 0, 4 * sizeof(double));
  if (A.matrix_vector_product_d0(x_d, y_d) != 0)
    return 1;
  cudaDeviceSynchronize();
  double y_h[4] = {};
  cudaMemcpy(y_h, y_d, 4 * sizeof(double), cudaMemcpyDeviceToHost);
  const double spmv_err = max_rel(y_h, spmv_ref, 4);

  opendarts::linear_solvers::linsolv_mcsgs<kN> smoother;
  timer_node setup_timer;
  timer_node solve_timer;
  smoother.init_timer_nodes(&setup_timer, &solve_timer);
  if (smoother.init(&A, 1, 0.0) != 0 || smoother.setup(&A) != 0)
    return 1;

  const double b_h[4] = {2.0, 3.0, 4.0, 5.0};
  const double sgs_ref[4] = {1.0, 1.0, 1.0, 1.0};
  double *b_d = nullptr;
  double *sol_d = nullptr;
  if (cudaMalloc(&b_d, 4 * sizeof(double)) != cudaSuccess || cudaMalloc(&sol_d, 4 * sizeof(double)) != cudaSuccess)
    return 1;
  cudaMemcpy(b_d, b_h, 4 * sizeof(double), cudaMemcpyHostToDevice);
  if (smoother.solve(b_d, sol_d) != 0)
    return 1;
  cudaDeviceSynchronize();
  double sol_h[4] = {};
  cudaMemcpy(sol_h, sol_d, 4 * sizeof(double), cudaMemcpyDeviceToHost);
  const double sgs_err = max_rel(sol_h, sgs_ref, 4);

  std::printf("SPMV_MAX_ERR %.6e\n", spmv_err);
  std::printf("MCSGS_MAX_ERR %.6e\n", sgs_err);
  const bool ok = spmv_err <= kTol && sgs_err <= kTol && std::isfinite(spmv_err) && std::isfinite(sgs_err);
  std::printf("%s\n", ok ? "CHECK_OK" : "CHECK_FAIL");

  cudaFree(x_d);
  cudaFree(y_d);
  cudaFree(b_d);
  cudaFree(sol_d);
  return ok ? 0 : 1;
}
